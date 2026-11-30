"""Linear projection to 2034 and 2044 (paper Methods, Projection to 2044, and Results, Projected change by 2044; Figures 13 to 15).

f_2044 = baseline + slope * dt for pixels with a significant frequency trend
(main analysis: Yue-Wang corrected p < 0.05), others held at baseline; baseline = mean 2015-2024 (midpoint 2019.5,
dt = 24.5 yr to 2044, 14.5 yr to 2034); snapshot Gi* (7x7, |z| >= 1.96) on baseline and projected maps; change
classes; STRICT newly hot = Newly Hot in 2044 and never in any hot category in the observed classification;
dynamic expected daily inundated area (pixels with baseline <= 80 %); facilities newly exposed (not exposed today,
>= 1 strict newly-hot pixel within 1.5 km); residents within 1 km of strict newly-hot pixels (nearest-pixel rule).

Outputs (<root>/outputs_v2/exposure/<classification>/projection/):
  <County>_<ST>_proj.zarr (baseline, projected_2034/2044, change_2034/2044, strict_newly_hot_2044, sig)
  newly_hot_by_state.csv, newly_hot_by_county.csv, dynamic_area_by_state.csv, dynamic_area_by_county.csv,
  facilities_newly_exposed_2044.csv, population_newly_hot_2044_by_state.csv, population_newly_hot_2044_by_county.csv
Usage: python projection_v2.py [--classification classification] [--workers 12]
"""
import argparse, os, glob, os, time
import numpy as np, pandas as pd, zarr, rasterio, geopandas as gpd
from rasterio.windows import from_bounds
from scipy.ndimage import distance_transform_edt
from concurrent.futures import ProcessPoolExecutor, as_completed
from eha_v2 import gi_star_year, HOT
from pixel_area import area_grid   # per-pixel geodesic area
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))

ROOT = GULF_ROOT; R = ROOT
EHA = os.environ.get("EHA_OUT", f"{R}/outputs_v2/EHA"); PT = os.environ.get("PT_OUT", f"{R}/outputs_v2/pixel_trends"); WP = f"{ROOT}/worldpop_2024_gulf54_100m.tif"
HORIZONS = {2034: 14.5, 2044: 24.5}; Z = 1.96; PERM = 80.0; POP_BUFFER = 1000.0; FAC_BUFFER = 1500.0
CHANGING = [c for c in HOT if c != "Persistent Hot Spot"]   # current changing hotspots, for the 'additional' residents


def change_class(z0, z1, mask):
    h0, c0, h1, c1 = z0 >= Z, z0 <= -Z, z1 >= Z, z1 <= -Z
    cls = np.full(z0.shape, "Stable Neutral", dtype="<U20")
    cls[h0 & h1] = "Persistent Hot"; cls[~h0 & h1] = "Newly Hot"; cls[h0 & ~h1] = "Cooling"
    cls[c0 & c1] = "Persistent Cold"; cls[~c0 & c1] = "Newly Cold"; cls[c0 & ~c1] = "Warming"; cls[~mask] = ""
    return cls


def one(cid, clsname, out):
    t0 = time.time(); st = cid.rsplit("_", 1)[1]
    gt = zarr.open(f"{PT}/{cid}_trend.zarr", "r"); base = gt["baseline_2015_2024"][:].astype(np.float64); slope = gt["slope"][:].astype(np.float64)
    sig = gt["sig_yw"][:].astype(bool) & np.isfinite(slope); mask = gt["mask"][:].astype(bool); lat, lon = gt["lat"][:], gt["lon"][:]
    ge = zarr.open(f"{EHA}/{cid}_eha.zarr", "r"); cls = ge[clsname][:].astype(str); any_hot = np.isin(cls, HOT) & mask
    A = area_grid(lat, mask.shape[1])                    # km2 of every pixel of this county
    changing_now = np.isin(cls, CHANGING) & mask
    mid = float(gt.attrs.get("baseline_midpoint", 2019.5)); hz = {h: h - mid for h in HORIZONS}
    proj = {h: np.where(sig, base + slope * dt, base) for h, dt in hz.items()}
    z0 = gi_star_year(base, mask); zz = {h: gi_star_year(proj[h], mask) for h in HORIZONS}
    ch = {h: change_class(z0, zz[h], mask) for h in HORIZONS}
    strict = {h: (ch[h] == "Newly Hot") & mask & ~any_hot for h in HORIZONS}
    g = zarr.open_group(zarr.DirectoryStore(f"{out}/{cid}_proj.zarr"), mode="w"); comp = zarr.Blosc(cname="zstd", clevel=3)
    g.create_dataset("baseline_2015_2024", data=base.astype(np.float32), compressor=comp); g.create_dataset("sig", data=sig)
    for h in HORIZONS:
        g.create_dataset(f"projected_{h}", data=proj[h].astype(np.float32), compressor=comp); g.create_dataset(f"change_{h}", data=ch[h].astype("U20"))
        g.create_dataset(f"strict_newly_hot_{h}", data=strict[h])
    g.create_dataset("lat", data=lat); g.create_dataset("lon", data=lon); g.create_dataset("mask", data=mask)
    g.attrs.update(dict(county_id=cid, horizons_years_ahead=hz, baseline=f"mean of {gt.attrs.get('baseline_years')}, midpoint {mid}", permanent_cutoff_pct=PERM, classification=clsname))
    # dynamic area
    dyn = mask & np.isfinite(base) & (base <= PERM)
    def exp_area(f): return float(np.sum(np.where(dyn, np.clip(f, 0, 100), 0.0) * A) / 100.0)   # weighted by pixel area
    area = dict(county=cid, state=st, dynamic_territory_km2=float(A[dyn].sum()), area_2024=exp_area(base), area_2034=exp_area(proj[2034]), area_2044=exp_area(proj[2044]))
    area["delta_2034"] = area["area_2034"] - area["area_2024"]; area["delta_2044"] = area["area_2044"] - area["area_2024"]
    nh = dict(county=cid, state=st, **{f"strict_newly_hot_{h}_km2": float(A[strict[h]].sum()) for h in HORIZONS},   # per-pixel areas
              **{f"newly_hot_any_{h}_km2": float(A[(ch[h] == "Newly Hot") & mask].sum()) for h in HORIZONS},
              **{f"newly_cold_{h}_km2": float(A[(ch[h] == "Newly Cold") & mask].sum()) for h in HORIZONS}, n_sig_px=int(sig[mask].sum()),
              **{f"strict_newly_hot_{h}_n_px": int(strict[h].sum()) for h in HORIZONS})
    # population within 1 km of strict newly-hot 2044 pixels
    res = abs(lat[1] - lat[0]); top = lat[0] + res / 2; left = lon[0] - res / 2; ny, nx = mask.shape
    py = res * 111000.0; px = res * 111000.0 * np.cos(np.deg2rad(lat.mean()))
    pop_rows = []
    if strict[2044].any():
        d = distance_transform_edt(~strict[2044], sampling=(py, px)); inside = d <= POP_BUFFER
        with rasterio.open(WP) as src:
            win = from_bounds(left, lat[-1] - res / 2, lon[-1] + res / 2, top, src.transform); pop = src.read(1, window=win).astype(np.float64); tr = src.window_transform(win); nd = src.nodata
        pop[(pop == nd) | ~np.isfinite(pop) | (pop < 0)] = 0.0
        h_, w_ = pop.shape; cx = tr.c + (np.arange(w_) + 0.5) * tr.a; cy = tr.f + (np.arange(h_) + 0.5) * tr.e
        col = np.floor((cx - left) / res).astype(int); row = np.floor((top - cy) / res).astype(int); okc = (col >= 0) & (col < nx); okr = (row >= 0) & (row < ny)
        rr, cc = np.meshgrid(row[okr], col[okc], indexing="ij"); pp = pop[np.ix_(okr, okc)]
        pop_new = float(pp[inside[rr, cc]].sum())
        # 'additional' = residents within 1 km of a projected new pixel who are NOT within 1 km of any current changing hotspot pixel
        if changing_now.any():
            near_now = distance_transform_edt(~changing_now, sampling=(py, px)) <= POP_BUFFER
        else:
            near_now = np.zeros(mask.shape, bool)
        pop_add = float(pp[(inside & ~near_now)[rr, cc]].sum())
    else:
        pop_new = 0.0; pop_add = 0.0
    print(f"{cid:22s} {time.time()-t0:.0f}s  strict newly hot 2044 {nh['strict_newly_hot_2044_km2']:.1f} km2  residents {pop_new:,.0f}", flush=True)
    return area, nh, dict(county=cid, state=st, population_newly_hot_2044=pop_new, near=pop_new, additional=pop_add)   # near / additional


def facilities(clsname, out):
    fac = pd.read_csv(f"{R}/outputs_v2/exposure{os.environ.get('EXPOSURE_TAG', '')}/{clsname}/energy/facility_exposure_all.csv")
    rows = []
    for cid, fc in fac.groupby("county_id"):
        g = zarr.open(f"{out}/{cid}_proj.zarr", "r"); nh = g["strict_newly_hot_2044"][:]; lat, lon = g["lat"][:], g["lon"][:]
        ii, jj = np.where(nh)
        if not ii.size: continue
        zone = int((fc.lon.mean() + 180) / 6) + 1; utm = f"EPSG:326{zone:02d}"
        pts = gpd.GeoDataFrame({"k": np.arange(ii.size)}, geometry=gpd.points_from_xy(lon[jj], lat[ii]), crs="EPSG:4326").to_crs(utm)
        fg = gpd.GeoDataFrame(fc, geometry=gpd.points_from_xy(fc.lon, fc.lat), crs="EPSG:4326").to_crs(utm); fg["geometry"] = fg.geometry.buffer(FAC_BUFFER)
        j = gpd.sjoin(pts, fg[["geometry"]].reset_index(), how="inner", predicate="within")
        cnt = j.groupby("index").size()
        for idx, n in cnt.items():
            f = fc.loc[idx]
            rows.append(dict(layer=f.layer, fac_name=f.fac_name, county_id=cid, state=f.state, cap=f.cap, cap_unit=f.cap_unit, fuel_group=f.get("fuel_group"),
                             exposed_today=bool(f.exposed_any), n_strict_newly_hot_px_1500m=int(n), newly_exposed_2044=(not bool(f.exposed_any))))
    df = pd.DataFrame(rows); df.to_csv(f"{out}/facilities_newly_exposed_2044.csv", index=False)
    return df


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--classification", default="classification"); ap.add_argument("--workers", type=int, default=12); a = ap.parse_args()
    out = f"{R}/outputs_v2/exposure{os.environ.get('EXPOSURE_TAG', '')}/{a.classification}/projection"; os.makedirs(out, exist_ok=True)
    cids = sorted(os.path.basename(p).replace("_eha.zarr", "") for p in glob.glob(f"{EHA}/*_eha.zarr")); A, N, P = [], [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(one, c, a.classification, out) for c in cids]):
            a1, n1, p1 = f.result(); A.append(a1); N.append(n1); P.append(p1)
    A = pd.DataFrame(A); N = pd.DataFrame(N); P = pd.DataFrame(P)
    A.to_csv(f"{out}/dynamic_area_by_county.csv", index=False); N.to_csv(f"{out}/newly_hot_by_county.csv", index=False); P.to_csv(f"{out}/population_newly_hot_2044_by_county.csv", index=False)
    for df, name in [(A, "dynamic_area_by_state.csv"), (N, "newly_hot_by_state.csv"), (P, "population_newly_hot_2044_by_state.csv")]:
        s = df.groupby("state").sum(numeric_only=True); s.loc["Gulf"] = s.sum(); s.round(1).to_csv(f"{out}/{name}"); print(f"\n{name}"); print(s.round(1).to_string())
    # residents near projected new hotspots (near) and those not already within 1 km of a current changing hotspot (additional)
    ad = P[["county", "state", "near", "additional"]]; ad.to_csv(f"{out}/population_newly_hot_2044_additional_by_county.csv", index=False)
    ads = ad.groupby("state")[["near", "additional"]].sum(); ads.loc["Gulf"] = ads.sum(); ads.round(0).to_csv(f"{out}/population_newly_hot_2044_additional_by_state.csv")
    print("\npopulation_newly_hot_2044_additional_by_state.csv"); print(ads.round(0).to_string())
    print("\ntop counties strict newly hot 2044 (km2):"); print(N.sort_values("strict_newly_hot_2044_km2", ascending=False).head(10)[["county", "strict_newly_hot_2044_km2"]].round(1).to_string(index=False))
    print("\ntop counties residents near newly hot 2044:"); print(P.sort_values("population_newly_hot_2044", ascending=False).head(10).round(0).to_string(index=False))
    df = facilities(a.classification, out)
    if len(df):
        ne = df[df.newly_exposed_2044]; print(f"\nfacilities newly exposed by 2044: {len(ne)} ({ne.groupby('layer').size().to_dict()})"); print(ne[["layer", "fac_name", "county_id", "cap", "cap_unit", "n_strict_newly_hot_px_1500m"]].to_string(index=False))
    print("done ->", out)


if __name__ == "__main__":
    main()

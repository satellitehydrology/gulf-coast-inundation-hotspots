"""Developed-cover sensitivity (paper Section 5.2): residents within 1 km and energy facilities within 1.5 km of a
changing hotspot when the hotspot pixels with at least 50% developed cover are removed.

Rule tested: a changing-hotspot pixel (all hot categories except Persistent, main classification, 2023 excluded) is
removed when at least 50 % of the C-CAP cells inside the 250 m pixel are developed classes (C-CAP codes 2 to 5),
the same developed-share definition as the strata of the image validation (imagery_validation.py).

Baseline counts are recomputed with the same code path (they reproduce the exposure totals of population_v2.py and
energy_v2.py) before the reduced counts are computed.

Population: exactly the method of population_v2.py (WorldPop 2024 constrained 100 m cells mapped to the 250 m grid
cell containing their centre; Euclidean distance transform on the grid with metric sampling; residents within 1 km).
Facilities: exactly the method of energy_v2.py (facility points per county, UTM buffer of 1.5 km, hotspot pixel
centres of the same county store joined with predicate within).

Reads existing outputs and inputs only. Writes to <root>/outputs_v2/sensitivity/developed_cover_50pct/.
Run: python developed_cover_check.py [--workers 12]
"""
import argparse, os, sys, glob, time
import numpy as np, pandas as pd, zarr, rasterio, geopandas as gpd
from rasterio.windows import from_bounds
from scipy.ndimage import distance_transform_edt
from concurrent.futures import ProcessPoolExecutor, as_completed
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis")   # energy_v2.py and pixel_area.py live in ../analysis
sys.path.insert(0, CODE)
import energy_v2 as E            # paths, CHANGING, NI, load_counties, load_layer
import pixel_area as PA

ROOT = E.ROOT; R = E.R; EHA = E.EHA
WP = f"{ROOT}/worldpop_2024_gulf54_100m.tif"
CCAP = f"{ROOT}/ccap_coastal_county/ccap_coastal_county.tif"
DEV_CODES = {2, 3, 4, 5}; BG = {0}; RES = 0.0020833333333333333
CHANGING = E.CHANGING; NI = E.NI
THRESH = 0.5; BUF_POP = 1000.0; BUF_FAC = 1500.0
OUT = f"{R}/outputs_v2/sensitivity/developed_cover_50pct"; os.makedirs(OUT, exist_ok=True)


def dev_share_grid(lat, lon, ny, nx):
    """Share of developed C-CAP cells per 250 m pixel (as energy_landcover_check.py)."""
    top = lat[0] + RES / 2; left = lon[0] - RES / 2
    with rasterio.open(CCAP) as s:
        win = from_bounds(left, lat[-1] - RES / 2, lon[-1] + RES / 2, top, s.transform)
        arr = np.nan_to_num(s.read(1, window=win), nan=0).astype(np.int16); tr = s.window_transform(win)
    h, w = arr.shape; cx = tr.c + (np.arange(w) + 0.5) * tr.a; cy = tr.f + (np.arange(h) + 0.5) * tr.e
    col = np.floor((cx - left) / RES).astype(int); row = np.floor((top - cy) / RES).astype(int)
    okc = (col >= 0) & (col < nx); okr = (row >= 0) & (row < ny)
    rr, cc = np.meshgrid(row[okr], col[okc], indexing="ij"); v = arr[np.ix_(okr, okc)]
    pix = (rr * nx + cc).ravel(); vv = v.ravel()
    dev = np.bincount(pix, weights=np.isin(vv, list(DEV_CODES)), minlength=ny * nx)
    tot = np.bincount(pix, weights=~np.isin(vv, list(BG)), minlength=ny * nx)
    return np.where(tot > 0, dev / np.maximum(tot, 1), 0.0).reshape(ny, nx)


def pop_within(pp, rr, cc, target, py, px, buf):
    """Residents (WorldPop cells mapped to grid cells) within buf metres of any True cell of target."""
    if not target.any(): return 0.0
    d = distance_transform_edt(~target, sampling=(py, px))
    return float(pp[(d <= buf)[rr, cc]].sum())


def one(cid, fc):
    t0 = time.time(); st = cid.rsplit("_", 1)[1]
    g = zarr.open(f"{EHA}/{cid}_eha.zarr", "r"); cls = g["classification"][:].astype(str); mask = g["mask"][:].astype(bool)
    lat, lon = g["lat"][:], g["lon"][:]; ny, nx = cls.shape
    dev = dev_share_grid(lat, lon, ny, nx)
    hs = np.isin(cls, CHANGING) & mask                      # changing hotspots, as in population_v2 / energy_v2
    isdev = dev >= THRESH
    kept = hs & ~isdev; removed = hs & isdev
    area = PA.area_grid(lat, nx)
    # ---- pixel bookkeeping by category
    pix_rows = []
    for c in CHANGING:
        m = (cls == c) & mask
        pix_rows.append(dict(county=cid, state=st, category=c, n_px=int(m.sum()), area_km2=float(area[m].sum()),
                             n_px_removed=int((m & isdev).sum()), area_km2_removed=float(area[m & isdev].sum())))
    # ---- population (population_v2.one logic)
    res = RES; top = lat[0] + res / 2; left = lon[0] - res / 2
    py = res * 111000.0; px = res * 111000.0 * np.cos(np.deg2rad(lat.mean()))
    with rasterio.open(WP) as src:
        win = from_bounds(left, lat[-1] - res / 2, lon[-1] + res / 2, top, src.transform)
        pop = src.read(1, window=win).astype(np.float64); tr = src.window_transform(win); nd = src.nodata
    pop[(pop == nd) | ~np.isfinite(pop) | (pop < 0)] = 0.0
    h, w = pop.shape; cx = tr.c + (np.arange(w) + 0.5) * tr.a; cy = tr.f + (np.arange(h) + 0.5) * tr.e
    col = np.floor((cx - left) / res).astype(int); row = np.floor((top - cy) / res).astype(int)
    okc = (col >= 0) & (col < nx); okr = (row >= 0) & (row < ny)
    rr, cc = np.meshgrid(row[okr], col[okc], indexing="ij"); pp = pop[np.ix_(okr, okc)]
    ni_all = np.isin(cls, NI) & mask; ni_kept = ni_all & ~isdev
    pop_row = dict(county=cid, state=st, county_pop=float(pp[mask[rr, cc]].sum()),
                   any_changing_base=pop_within(pp, rr, cc, hs, py, px, BUF_POP),
                   any_changing_reduced=pop_within(pp, rr, cc, kept, py, px, BUF_POP),
                   union_ni_base=pop_within(pp, rr, cc, ni_all, py, px, BUF_POP),
                   union_ni_reduced=pop_within(pp, rr, cc, ni_kept, py, px, BUF_POP),
                   n_changing_px=int(hs.sum()), n_changing_px_removed=int(removed.sum()))
    # ---- facilities (energy_v2 logic, pixels of this county store only)
    fac_rows = []
    if fc is not None and len(fc):
        ii, jj = np.where(hs)
        zone = int((fc.geometry.x.mean() + 180) / 6) + 1; utm = f"EPSG:326{zone:02d}"
        fcu = fc.to_crs(utm); buf = fcu.copy(); buf["geometry"] = fcu.geometry.buffer(BUF_FAC)
        if ii.size:
            pix = gpd.GeoDataFrame({"category": cls[ii, jj], "dev": dev[ii, jj]},
                                   geometry=gpd.points_from_xy(lon[jj], lat[ii]), crs="EPSG:4326").to_crs(utm)
            j = gpd.sjoin(pix, buf[["fid", "geometry"]], how="inner", predicate="within")
        else:
            j = pd.DataFrame(columns=["fid", "category", "dev"])
        for _, f in fc.iterrows():
            inb = j[j.fid == f.fid] if len(j) else j
            n_hot = int(len(inb)); dv = (inb.dev >= THRESH) if n_hot else pd.Series(dtype=bool)
            ni = inb.category.isin(NI) if n_hot else pd.Series(dtype=bool)
            fac_rows.append(dict(layer=f.layer, fac_name=f.fac_name, county_id=cid, state=f.state, cap=f.cap, cap_unit=f.cap_unit,
                                 fuel_group=f.get("fuel_group"), n_hot=n_hot, n_hot_kept=int((~dv).sum()) if n_hot else 0,
                                 n_ni=int(ni.sum()) if n_hot else 0, n_ni_kept=int((ni & ~dv).sum()) if n_hot else 0))
    print(f"{cid:22s} {time.time()-t0:4.0f}s  changing px {int(hs.sum()):7d} removed {int(removed.sum()):6d}  "
          f"pop 1 km {pop_row['any_changing_base']:11,.0f} -> {pop_row['any_changing_reduced']:11,.0f}  facilities {len(fac_rows)}", flush=True)
    return pix_rows, pop_row, fac_rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=12); a = ap.parse_args(); t0 = time.time()
    counties = E.load_counties(); study = counties.unary_union
    facs = pd.concat([E.load_layer(k, study) for k in E.LAYERS], ignore_index=True)
    facs = gpd.GeoDataFrame(facs, geometry="geometry", crs="EPSG:4326")
    facs = gpd.sjoin(facs, counties[["county_id", "state", "geometry"]], how="left", predicate="within").drop(columns="index_right")
    facs = facs[facs.county_id.notna()].copy(); facs["fid"] = np.arange(len(facs))
    print("facilities in study counties:", facs.groupby("layer").size().to_dict(), "total", len(facs), flush=True)
    cids = sorted(os.path.basename(p).replace("_eha.zarr", "") for p in glob.glob(f"{EHA}/*_eha.zarr"))
    fac_by = {cid: fc for cid, fc in facs.groupby("county_id")}
    pix_rows, pop_rows, fac_rows = [], [], []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(one, cid, fac_by.get(cid)) for cid in cids]
        for f in as_completed(futs):
            p, q, r = f.result(); pix_rows += p; pop_rows.append(q); fac_rows += r
    pix = pd.DataFrame(pix_rows); pop = pd.DataFrame(pop_rows); fac = pd.DataFrame(fac_rows)
    pix.to_csv(f"{OUT}/pixels_by_county_category.csv", index=False)
    pop.to_csv(f"{OUT}/population_by_county.csv", index=False)
    fac["exposed_any_base"] = fac.n_hot > 0; fac["exposed_any_reduced"] = fac.n_hot_kept > 0
    fac["exposed_ni_base"] = fac.n_ni > 0; fac["exposed_ni_reduced"] = fac.n_ni_kept > 0
    fac.to_csv(f"{OUT}/facilities_detail.csv", index=False)
    # ---- summaries
    ps = pix.groupby(["state", "category"])[["n_px", "area_km2", "n_px_removed", "area_km2_removed"]].sum()
    ps.to_csv(f"{OUT}/pixels_removed_by_state_category.csv")
    pst = pix.groupby("state")[["n_px", "area_km2", "n_px_removed", "area_km2_removed"]].sum(); pst.loc["Gulf"] = pst.sum()
    pst["share_px_removed_%"] = 100 * pst.n_px_removed / pst.n_px; pst["share_area_removed_%"] = 100 * pst.area_km2_removed / pst.area_km2
    pst.round(2).to_csv(f"{OUT}/pixels_removed_by_state.csv")
    pops = pop.groupby("state")[["county_pop", "any_changing_base", "any_changing_reduced", "union_ni_base", "union_ni_reduced"]].sum(); pops.loc["Gulf"] = pops.sum()
    pops["change_any_%"] = 100 * (pops.any_changing_reduced / pops.any_changing_base - 1)
    pops.round(1).to_csv(f"{OUT}/population_by_state.csv")
    cols = ["exposed_any_base", "exposed_any_reduced", "exposed_ni_base", "exposed_ni_reduced"]
    fl = fac.groupby("layer")[cols].sum().astype(int); fl.loc["all layers"] = fl.sum(); fl["n_facilities"] = fac.groupby("layer").size().reindex(fl.index).fillna(len(fac)).astype(int)
    fl.to_csv(f"{OUT}/facilities_by_layer.csv")
    fs = fac.groupby("state")[cols].sum().astype(int); fs.loc["Gulf"] = fs.sum(); fs.to_csv(f"{OUT}/facilities_by_state.csv")
    lines = ["# Developed-cover check, rule: changing-hotspot pixels with >= 50 % developed C-CAP cells removed", "",
             f"Run {time.strftime('%Y-%m-%d %H:%M')} on outputs_v2/EHA (main classification, 2023 excluded). {time.time()-t0:.0f} s.", "",
             "## Pixels removed", pst.round(2).to_string(), "",
             "## Residents within 1 km (WorldPop 2024)", pops.round(0).to_string(), "",
             "## Facilities within 1.5 km", fl.to_string(), "", fs.to_string(), ""]
    g = pops.loc["Gulf"]; f_all = fl.loc["all layers"]
    lines += ["## Headline",
              f"Residents within 1 km of any changing hotspot: {g.any_changing_base:,.0f} -> {g.any_changing_reduced:,.0f} ({100*(g.any_changing_reduced/g.any_changing_base-1):+.1f} %).",
              f"Residents within 1 km of any New or Intensifying hotspot (union): {g.union_ni_base:,.0f} -> {g.union_ni_reduced:,.0f}.",
              f"Facilities within 1.5 km of any changing hotspot: {int(f_all.exposed_any_base)} -> {int(f_all.exposed_any_reduced)}; "
              f"of a New or Intensifying hotspot: {int(f_all.exposed_ni_base)} -> {int(f_all.exposed_ni_reduced)}.",
              f"Changing-hotspot pixels removed: {int(pst.loc['Gulf','n_px_removed']):,} of {int(pst.loc['Gulf','n_px']):,} "
              f"({pst.loc['Gulf','share_px_removed_%']:.1f} % of pixels, {pst.loc['Gulf','area_km2_removed']:.0f} of {pst.loc['Gulf','area_km2']:.0f} km²)."]
    open(f"{OUT}/SUMMARY.md", "w").write("\n".join(lines)); print("\n".join(lines))


if __name__ == "__main__":
    main()

"""Population exposure (paper Methods, Exposure analysis, and Results, Community exposure and social vulnerability; Figure 6).

WorldPop 2024 constrained (100 m) residents within a buffer (1 km primary;
250, 500, 2000 m sensitivity) of hotspot pixels of the changing categories (all hot categories except Persistent),
each resident counted once and assigned to the NEAREST hotspot category (so category totals add up to the total).
Implementation: on the 250 m grid, Euclidean distance transform to the nearest pixel of each category (metric
sampling), nearest category per grid cell within the buffer; WorldPop cells mapped to the grid cell containing
their centre and summed by category. County population = WorldPop sum inside the county mask (for shares).

Outputs (<root>/outputs_v2/exposure/<classification>/population/):
  population_by_county_category_<buffer>m.csv, population_by_state_category_<buffer>m.csv, buffer_sensitivity.csv
Usage: python population_v2.py [--classification classification] [--workers 12]
"""
import argparse, os, glob, os, time
import numpy as np, pandas as pd, zarr, rasterio
from rasterio.windows import from_bounds
from scipy.ndimage import distance_transform_edt
from concurrent.futures import ProcessPoolExecutor, as_completed
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))

ROOT = GULF_ROOT; R = ROOT; EHA = os.environ.get("EHA_OUT", f"{R}/outputs_v2/EHA")
WP = f"{ROOT}/worldpop_2024_gulf54_100m.tif"
CHANGING = ["New Hot Spot", "Consecutive Hot Spot", "Intensifying Hot Spot", "Diminishing Hot Spot", "Sporadic Hot Spot", "Oscillating Hot Spot", "Historical Hot Spot"]
BUFFERS = [250.0, 500.0, 1000.0, 2000.0]
if os.environ.get("EXTRA_CATEGORIES"): CHANGING = CHANGING + [c for c in os.environ["EXTRA_CATEGORIES"].split(";") if c]  # e.g. a split Sporadic class


def one(cid, clsname):
    t0 = time.time(); st = cid.rsplit("_", 1)[1]
    g = zarr.open(f"{EHA}/{cid}_eha.zarr", "r"); cls = g[clsname][:].astype(str); mask = g["mask"][:].astype(bool); lat, lon = g["lat"][:], g["lon"][:]
    ny, nx = cls.shape; res = abs(lat[1] - lat[0]); top = lat[0] + res / 2; left = lon[0] - res / 2
    py = res * 111000.0; px = res * 111000.0 * np.cos(np.deg2rad(lat.mean()))
    with rasterio.open(WP) as src:
        win = from_bounds(left, lat[-1] - res / 2, lon[-1] + res / 2, top, src.transform)
        pop = src.read(1, window=win).astype(np.float64); tr = src.window_transform(win); nd = src.nodata
    pop[(pop == nd) | ~np.isfinite(pop) | (pop < 0)] = 0.0
    h, w = pop.shape; cx = tr.c + (np.arange(w) + 0.5) * tr.a; cy = tr.f + (np.arange(h) + 0.5) * tr.e
    col = np.floor((cx - left) / res).astype(int); row = np.floor((top - cy) / res).astype(int)
    okc = (col >= 0) & (col < nx); okr = (row >= 0) & (row < ny)
    rr, cc = np.meshgrid(row[okr], col[okc], indexing="ij"); pp = pop[np.ix_(okr, okc)]
    county_pop = float(pp[mask[rr, cc]].sum())
    # distance (m) to nearest pixel of each category
    dist = {}
    for c in CHANGING:
        t = (cls == c) & mask
        dist[c] = distance_transform_edt(~t, sampling=(py, px)) if t.any() else np.full(cls.shape, np.inf)
    D = np.stack([dist[c] for c in CHANGING]); dmin = D.min(0); nearest = D.argmin(0)
    # union count = residents within 1 km of ANY New or Intensifying pixel (not the nearest-category assignment)
    ni_mask = np.isin(cls, ["New Hot Spot", "Intensifying Hot Spot"]) & mask
    d_ni = distance_transform_edt(~ni_mask, sampling=(py, px)) if ni_mask.any() else np.full(cls.shape, np.inf)
    union_ni = float(pp[(d_ni <= 1000.0)[rr, cc]].sum())
    rows = []
    for b in BUFFERS:
        inside = dmin <= b
        cat_of_cell = np.where(inside[rr, cc], nearest[rr, cc], -1)
        tot = 0.0
        for k, c in enumerate(CHANGING):
            p = float(pp[cat_of_cell == k].sum()); tot += p
            rows.append(dict(county=cid, state=st, buffer_m=b, category=c, population=p, n_px=int(((cls == c) & mask).sum())))
        rows.append(dict(county=cid, state=st, buffer_m=b, category="All changing", population=tot, n_px=int((np.isin(cls, CHANGING) & mask).sum())))
        rows.append(dict(county=cid, state=st, buffer_m=b, category="County total", population=county_pop, n_px=int(mask.sum())))
    rows.append(dict(county=cid, state=st, buffer_m=1000.0, category="Union New + Intensifying (any pixel within 1 km)", population=union_ni, n_px=int(ni_mask.sum())))
    print(f"{cid:22s} {time.time()-t0:.0f}s  county pop {county_pop:,.0f}  within 1 km of changing hotspots {[r['population'] for r in rows if r['buffer_m']==1000 and r['category']=='All changing'][0]:,.0f}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--classification", default="classification"); ap.add_argument("--workers", type=int, default=12); a = ap.parse_args()
    out = f"{R}/outputs_v2/exposure{os.environ.get('EXPOSURE_TAG', '')}/{a.classification}/population"; os.makedirs(out, exist_ok=True)
    cids = sorted(os.path.basename(p).replace("_eha.zarr", "") for p in glob.glob(f"{EHA}/*_eha.zarr")); rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(one, c, a.classification) for c in cids]): rows += f.result()
    df = pd.DataFrame(rows)
    # union output written separately from the nearest-category outputs below
    UN = "Union New + Intensifying (any pixel within 1 km)"; un = df[df.category == UN]; df = df[df.category != UN]
    near_ni = df[(df.buffer_m == 1000.0) & df.category.isin(["New Hot Spot", "Intensifying Hot Spot"])].groupby(["county", "state"]).population.sum().rename("nearest_category_new_intensifying")
    uc = un.set_index(["county", "state"]).population.rename("union_new_intensifying").to_frame().join(near_ni).reset_index()
    uc.round(0).to_csv(f"{out}/population_union_new_intensifying_by_county.csv", index=False)
    us = uc.groupby("state")[["union_new_intensifying", "nearest_category_new_intensifying"]].sum(); us.loc["Gulf"] = us.sum()
    us.round(0).to_csv(f"{out}/population_union_new_intensifying_by_state.csv"); print("\nresidents within 1 km of ANY New or Intensifying pixel (union) vs nearest-category assignment:"); print(us.round(0).to_string())
    for b in BUFFERS:
        d = df[df.buffer_m == b]
        d.pivot(index=["county", "state"], columns="category", values="population").round(0).to_csv(f"{out}/population_by_county_category_{int(b)}m.csv")
        s = d.groupby(["state", "category"]).population.sum().unstack("category"); s.loc["Gulf"] = s.sum(); s.round(0).to_csv(f"{out}/population_by_state_category_{int(b)}m.csv")
    sens = df[df.category.isin(["All changing", "New Hot Spot", "Intensifying Hot Spot"])].groupby(["buffer_m", "category"]).population.sum().unstack("category").round(0)
    sens["New + Intensifying"] = sens["New Hot Spot"] + sens["Intensifying Hot Spot"]; sens.to_csv(f"{out}/buffer_sensitivity.csv")
    d = df[df.buffer_m == 1000]; s = d.groupby(["state", "category"]).population.sum().unstack("category"); s.loc["Gulf"] = s.sum()
    s["New + Intensifying"] = s["New Hot Spot"] + s["Intensifying Hot Spot"]
    print("\nresidents within 1 km (main classification):"); print(s[["All changing", "New + Intensifying", "Sporadic Hot Spot", "Diminishing Hot Spot", "County total"]].round(0).to_string())
    print("\nbuffer sensitivity:"); print(sens.to_string())
    top = d[d.category == "All changing"].sort_values("population", ascending=False).head(10)[["county", "population"]]; print("\ntop counties, all changing, 1 km:"); print(top.round(0).to_string(index=False))
    topni = d[d.category.isin(["New Hot Spot", "Intensifying Hot Spot"])].groupby("county").population.sum().sort_values(ascending=False).head(10); print("\ntop counties, New + Intensifying, 1 km:"); print(topni.round(0).to_string())
    print("done ->", out)


if __name__ == "__main__":
    main()

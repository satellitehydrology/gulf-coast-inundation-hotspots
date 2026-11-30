"""Land-cover (NOAA C-CAP 2021) and social-vulnerability (CDC/ATSDR SVI 2022) overlays of the hotspot classification.

  * each C-CAP cell is assigned to the one 250 m pixel that contains its centre; class areas are reported as the
    class's share of the 250 m pixel area, because the C-CAP mosaic cells are 0.000325 degrees (about 36 by 32 m),
    not 30 by 30 m;
  * each hotspot pixel takes the SVI 2022 percentile of the census tract containing its centre;
  * vectorised (bincount / spatial join).
Everything is computed for the classification named by --classification (default "classification" = main protocol).

Outputs (<root>/outputs_v2/exposure/<classification>/):
  landcover_by_county_category.csv   county, state, category, group, detailed class, ccap_cells, area_km2, percent
  landcover_by_state_category.csv    aggregated to state and Gulf, grouped classes, with unclassified share
  svi_by_county_category.csv         county, state, category, n_px, area, mean/median/std SVI, area by SVI class
  svi_by_state_category.csv
  <County>_<ST>_landcover.json, <County>_<ST>_svi.json  (per-county summaries)
Usage: python exposure_landcover_svi_v2.py [--classification classification] [--workers 12]
"""
import argparse, os, glob, json, os, time
import numpy as np, pandas as pd, zarr, rasterio, geopandas as gpd
from rasterio.windows import from_bounds
from concurrent.futures import ProcessPoolExecutor, as_completed
from pixel_area import area_grid   # per-pixel geodesic area
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))

ROOT = GULF_ROOT; R = ROOT
EHA = os.environ.get("EHA_OUT", f"{R}/outputs_v2/EHA"); CCAP = f"{ROOT}/ccap_coastal_county/ccap_coastal_county.tif"
SVI = f"{ROOT}/coastal_county_svi/SVI2022_coastal_tracts.gpkg"
CCAP_KM2 = 0.0009   # pixel areas come from pixel_area.area_grid
CCAP_CLASSES = {0: "Background", 2: "High Intensity Developed", 3: "Medium Intensity Developed", 4: "Low Intensity Developed", 5: "Developed Open Space",
                6: "Cultivated Crops", 7: "Pasture/Hay", 8: "Grassland/Herbaceous", 9: "Deciduous Forest", 10: "Evergreen Forest", 11: "Mixed Forest",
                12: "Scrub/Shrub", 13: "Palustrine Forested Wetland", 14: "Palustrine Scrub/Shrub Wetland", 15: "Palustrine Emergent Wetland",
                16: "Estuarine Forested Wetland", 17: "Estuarine Scrub/Shrub Wetland", 18: "Estuarine Emergent Wetland", 19: "Unconsolidated Shore",
                20: "Bare Land", 21: "Open Water", 22: "Palustrine Aquatic Bed", 23: "Estuarine Aquatic Bed"}
CCAP_GROUP = {0: "Background", 2: "Developed", 3: "Developed", 4: "Developed", 5: "Developed", 6: "Agriculture", 7: "Agriculture", 8: "Grassland",
              9: "Forest", 10: "Forest", 11: "Forest", 12: "Scrub/Shrub", 13: "Palustrine Wetland", 14: "Palustrine Wetland", 15: "Palustrine Wetland",
              16: "Estuarine Wetland", 17: "Estuarine Wetland", 18: "Estuarine Wetland", 19: "Shore/Barren", 20: "Shore/Barren", 21: "Open Water",
              22: "Aquatic Bed", 23: "Aquatic Bed"}
HOT = ["New Hot Spot", "Consecutive Hot Spot", "Intensifying Hot Spot", "Persistent Hot Spot", "Diminishing Hot Spot", "Sporadic Hot Spot", "Oscillating Hot Spot", "Historical Hot Spot"]
COLD = [c.replace("Hot", "Cold") for c in HOT]; CATS = HOT + COLD
SVI_CLASS = [("Low", 0.0, 0.25), ("Low-Medium", 0.25, 0.50), ("Medium-High", 0.50, 0.75), ("High", 0.75, 1.0)]


def svi_class(v):
    out = np.full(v.shape, "No Data", dtype="<U12")
    ok = np.isfinite(v) & (v >= 0)
    out[ok & (v <= 0.25)] = "Low"; out[ok & (v > 0.25) & (v <= 0.5)] = "Low-Medium"; out[ok & (v > 0.5) & (v <= 0.75)] = "Medium-High"; out[ok & (v > 0.75)] = "High"
    return out


def one(cid, clsname, outdir):
    t0 = time.time(); st = cid.rsplit("_", 1)[1]
    g = zarr.open(f"{EHA}/{cid}_eha.zarr", "r"); cls = g[clsname][:].astype(str); lat, lon = g["lat"][:], g["lon"][:]
    ny, nx = cls.shape; res = abs(lat[1] - lat[0]); top = lat[0] + res / 2; left = lon[0] - res / 2
    cat_idx = np.full(cls.shape, -1, np.int32)
    for k, c in enumerate(CATS): cat_idx[cls == c] = k
    A = area_grid(lat, nx)                                 # km2 of every pixel of this county
    area_cat = np.bincount(cat_idx[cat_idx >= 0], weights=A[cat_idx >= 0], minlength=len(CATS))   # km2 per category
    # ---- land cover: C-CAP cells inside the EHA grid extent, assigned by cell centre
    with rasterio.open(CCAP) as src:
        win = from_bounds(left, lat[-1] - res / 2, lon[-1] + res / 2, top, src.transform)
        arr = src.read(1, window=win); tr = src.window_transform(win)
    arr = np.nan_to_num(arr, nan=0).astype(np.int16)
    h, w = arr.shape
    cx = tr.c + (np.arange(w) + 0.5) * tr.a; cy = tr.f + (np.arange(h) + 0.5) * tr.e
    col = np.floor((cx - left) / res).astype(np.int64); row = np.floor((top - cy) / res).astype(np.int64)
    okc = (col >= 0) & (col < nx); okr = (row >= 0) & (row < ny)
    rr, cc = np.meshgrid(row[okr], col[okc], indexing="ij"); vals = arr[np.ix_(okr, okc)]
    k = cat_idx[rr, cc]; sel = k >= 0
    key = k[sel] * 24 + vals[sel]                                   # category x C-CAP class
    cnt = np.bincount(key, minlength=len(CATS) * 24).reshape(len(CATS), 24)
    n_px = np.bincount(cat_idx[cat_idx >= 0], minlength=len(CATS))
    lc_rows = []; lc_json = {"county_id": cid, "classification": clsname, "grouped": {}, "detailed": {}}
    for ki, c in enumerate(CATS):
        if n_px[ki] == 0: continue
        tot = int(cnt[ki].sum()); classified = int(cnt[ki, 1:].sum()); eha_area = float(area_cat[ki])   # sum of pixel areas
        cell_km2 = eha_area / tot if tot else 0.0            # area per C-CAP cell = share of the 250 m pixel area (cells are 0.000325 deg, not 30 m)
        grouped = {}
        for code in range(24):
            n = int(cnt[ki, code])
            if n == 0: continue
            grp = CCAP_GROUP.get(code, "Unknown"); det = CCAP_CLASSES.get(code, f"Unknown_{code}")
            lc_rows.append(dict(county=cid, state=st, category=c, group=grp, detailed=det, ccap_cells=n, area_km2=n * cell_km2,
                                percent_of_all_cells=100 * n / tot, percent_of_classified=(100 * n / classified) if (classified and code != 0) else np.nan))
            grouped[grp] = grouped.get(grp, 0) + n
            lc_json["detailed"].setdefault(c, {"eha_pixels": int(n_px[ki]), "eha_area_km2": eha_area, "ccap_pixels": tot, "land_cover": {}})
            lc_json["detailed"][c]["land_cover"][det] = {"ccap_pixels": n, "percent": 100 * n / tot, "area_km2": n * cell_km2}
        lc_json["grouped"][c] = {"eha_pixels": int(n_px[ki]), "eha_area_km2": eha_area, "ccap_pixels": tot,
                                 "land_cover": {gname: {"ccap_pixels": n, "percent": 100 * n / tot, "area_km2": n * cell_km2} for gname, n in grouped.items()}}
    json.dump(lc_json, open(f"{outdir}/{cid}_landcover.json", "w"), indent=1)
    # ---- SVI 2022 at pixel centres
    tracts = gpd.read_file(SVI); tracts = tracts.to_crs("EPSG:4326") if tracts.crs and tracts.crs.to_string() != "EPSG:4326" else tracts
    ii, jj = np.where(cat_idx >= 0)
    pts = gpd.GeoDataFrame({"i": ii, "j": jj}, geometry=gpd.points_from_xy(lon[jj], lat[ii]), crs="EPSG:4326")
    j = gpd.sjoin(pts, tracts[["RPL_THEMES", "FIPS", "geometry"]], how="left", predicate="within")
    j = j[~j.index.duplicated(keep="first")]
    v = pd.to_numeric(j["RPL_THEMES"], errors="coerce").to_numpy(float); v[(v < 0) | (v > 1)] = np.nan
    sc = svi_class(v); cats_here = cat_idx[ii, jj]; a_here = A[ii, jj]   # pixel areas at the joined points
    svi_rows = []; svi_json = {"county_id": cid, "classification": clsname, "hotspots": {}, "coldspots": {}}
    for ki, c in enumerate(CATS):
        m = cats_here == ki
        if not m.any(): continue
        vv = v[m]; ok = np.isfinite(vv)
        r = dict(county=cid, state=st, category=c, n_px=int(m.sum()), area_km2=float(a_here[m].sum()), n_with_svi=int(ok.sum()),   # per-pixel areas
                 mean_svi=float(vv[ok].mean()) if ok.any() else np.nan, median_svi=float(np.median(vv[ok])) if ok.any() else np.nan, std_svi=float(vv[ok].std()) if ok.any() else np.nan)
        by = {}
        for name, _, _ in SVI_CLASS + [("No Data", None, None)]:
            sel_c = sc[m] == name; n = int(sel_c.sum()); ak = float(a_here[m][sel_c].sum()); r[f"n_{name}_px"] = n; r[f"area_{name}_km2"] = ak; by[name] = {"pixels": n, "area_km2": ak, "percent": 100 * n / m.sum()}   # per-pixel areas
        r["area_vulnerable_km2"] = r["area_Medium-High_km2"] + r["area_High_km2"]
        svi_rows.append(r)
        svi_json["hotspots" if c in HOT else "coldspots"][c] = dict(mean_svi=r["mean_svi"], median_svi=r["median_svi"], std_svi=r["std_svi"], total_pixels=int(m.sum()),
                                                                    total_area_km2=float(a_here[m].sum()), by_svi_category=by)
    json.dump(svi_json, open(f"{outdir}/{cid}_svi.json", "w"), indent=1)
    print(f"{cid:22s} {time.time()-t0:.0f}s  ccap cells assigned {int(sel.sum()):,}  pixels with SVI {int(np.isfinite(v).sum()):,}/{len(v):,}", flush=True)
    return lc_rows, svi_rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--classification", default="classification"); ap.add_argument("--workers", type=int, default=12); a = ap.parse_args()
    outdir = f"{R}/outputs_v2/exposure{os.environ.get('EXPOSURE_TAG', '')}/{a.classification}"; os.makedirs(outdir, exist_ok=True)
    cids = sorted(os.path.basename(p).replace("_eha.zarr", "") for p in glob.glob(f"{EHA}/*_eha.zarr")); lc, sv = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(one, c, a.classification, outdir) for c in cids]):
            a1, b1 = f.result(); lc += a1; sv += b1
    lc = pd.DataFrame(lc); sv = pd.DataFrame(sv)
    lc.to_csv(f"{outdir}/landcover_by_county_category.csv", index=False); sv.to_csv(f"{outdir}/svi_by_county_category.csv", index=False)
    # state / Gulf aggregation of grouped land cover
    rows = []
    for (cat, stt), d in list(lc.groupby(["category", "state"])) + [((cat, "Gulf"), d) for cat, d in lc.groupby("category")]:
        tot = d.ccap_cells.sum(); bg = d.loc[d.group == "Background", "ccap_cells"].sum(); cl = tot - bg
        for grp, dd in d[d.group != "Background"].groupby("group"):
            rows.append(dict(category=cat, state=stt, group=grp, area_km2=dd.area_km2.sum(), percent_of_classified=100 * dd.ccap_cells.sum() / cl if cl else np.nan,
                             unclassified_share_pct=100 * bg / tot if tot else np.nan, eha_area_km2=d.drop_duplicates(["county", "category"]).assign(a=lambda x: 0).shape[0]))
    lcs = pd.DataFrame(rows).drop(columns="eha_area_km2"); lcs.to_csv(f"{outdir}/landcover_by_state_category.csv", index=False)
    svs = sv.groupby(["category", "state"]).agg(n_px=("n_px", "sum"), area_km2=("area_km2", "sum"), area_Low=("area_Low_km2", "sum"), area_LowMedium=("area_Low-Medium_km2", "sum"),
                                                 area_MediumHigh=("area_Medium-High_km2", "sum"), area_High=("area_High_km2", "sum"), area_NoData=("area_No Data_km2", "sum"), area_vulnerable=("area_vulnerable_km2", "sum"))
    svs["mean_svi_px_weighted"] = sv.groupby(["category", "state"]).apply(lambda d: np.average(d.mean_svi.fillna(0), weights=d.n_with_svi) if d.n_with_svi.sum() else np.nan)
    gulf = sv.groupby("category").agg(n_px=("n_px", "sum"), area_km2=("area_km2", "sum"), area_Low=("area_Low_km2", "sum"), area_LowMedium=("area_Low-Medium_km2", "sum"),
                                      area_MediumHigh=("area_Medium-High_km2", "sum"), area_High=("area_High_km2", "sum"), area_NoData=("area_No Data_km2", "sum"), area_vulnerable=("area_vulnerable_km2", "sum"))
    gulf["mean_svi_px_weighted"] = sv.groupby("category").apply(lambda d: np.average(d.mean_svi.fillna(0), weights=d.n_with_svi) if d.n_with_svi.sum() else np.nan); gulf["state"] = "Gulf"
    svs = pd.concat([svs.reset_index(), gulf.reset_index()]).round(3); svs.to_csv(f"{outdir}/svi_by_state_category.csv", index=False)
    ni = svs[svs.category.isin(["New Hot Spot", "Intensifying Hot Spot"])].groupby("state")[["area_km2", "area_vulnerable", "area_MediumHigh", "area_High"]].sum().round(1)
    print("\nNew + Intensifying area in medium-high or high SVI tracts (km2):"); print(ni.to_string())
    chg = lcs[lcs.category.isin([c for c in HOT if c != "Persistent Hot Spot"])]
    wet = chg[chg.group.isin(["Estuarine Wetland", "Palustrine Wetland"]) & (chg.state == "Gulf")]
    print("\nchanging hotspots, Gulf, grouped land cover (km2, % of classified):"); print(chg[chg.state == "Gulf"].groupby("group")[["area_km2"]].sum().assign(pct=lambda x: 100 * x.area_km2 / x.area_km2.sum()).round(1).to_string())
    print("done ->", outdir)


if __name__ == "__main__":
    main()

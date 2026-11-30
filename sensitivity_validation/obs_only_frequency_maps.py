"""Annual inundation frequency from actually OBSERVED days only (Supplementary Table 2).

f_obs(pixel, year) = 100 * N(water and obs == 1) / N(obs == 1), using DLR's daily observation layer
(<root>/obs_layers/daily_obs.zarr: 0 no clear observation, 1 observation, 101 land never water, 102 ocean).
Pixels coded 101 (never water in GWP's global record) or 102 (ocean in the obs layer, although the water mask classifies
them daily) have no observation information; they are kept at the gap-filled value. Pixel-years with fewer than MIN_OBS observed days are set to NaN.
Also writes per pixel-year the observed-day count (n_obs) for the low-observation-year sensitivity.

Output layout mirrors annual_frequency_maps.py so eha_v2.py and pixel_trends_v2.py run with EHA_AF pointed here:
  <root>/outputs_v2/annual_frequency_obsonly/<County>_<ST>_annual_freq.zarr   (freq, n_obs, years, lat, lon, mask, land)
  <root>/outputs_v2/annual_frequency_obsonly/coverage_summary.csv
Usage: python obs_only_frequency_maps.py [--workers 12] [--min-obs 30]
"""
import argparse, glob, os, time
import numpy as np, pandas as pd, zarr
from concurrent.futures import ProcessPoolExecutor, as_completed
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))

ROOT = GULF_ROOT
NEW = f"{ROOT}/data/by_county_v2"; OBS = f"{ROOT}/obs_layers/daily_obs.zarr"; AF = f"{ROOT}/outputs_v2/annual_frequency"
OUT = f"{ROOT}/outputs_v2/annual_frequency_obsonly"; os.makedirs(OUT, exist_ok=True)


def one(cid, min_obs):
    t0 = time.time()
    g = zarr.open(f"{NEW}/{cid}.zarr", "r"); times = pd.to_datetime(g["time"][:]); years = np.array(sorted(set(times.year)))
    mask = g["mask"][:].astype(bool); lat, lon = g["lat"][:], g["lon"][:]; ny, nx = mask.shape
    ob = zarr.open(OBS, "r"); olat, olon = ob["lat"][:], ob["lon"][:]
    r0 = int(np.argmin(np.abs(olat - lat[0]))); c0 = int(np.argmin(np.abs(olon - lon[0])))
    assert abs(olat[r0] - lat[0]) < 1e-9 and abs(olon[c0] - lon[0]) < 1e-9
    gf = zarr.open(f"{AF}/{cid}_annual_freq.zarr", "r"); freq_filled = gf["freq"][:]; land = gf["land"][:].astype(bool)
    fo = np.full((len(years), ny, nx), np.nan, np.float32); nobs = np.zeros((len(years), ny, nx), np.int16)
    never_water = None
    for k, yr in enumerate(years):
        sel = np.where(times.year == yr)[0]
        w = g["water"][sel[0]:sel[-1] + 1]
        o = ob["obs"][sel[0]:sel[-1] + 1, r0:r0 + ny, c0:c0 + nx]
        if never_water is None: never_water = (o[0] == 101) | (o[0] == 102)   # no observation information (never-water land, or ocean-coded in the obs layer)
        observed = (o == 1) & (w != 255)
        n = observed.sum(0); nw = (observed & (w == 1)).sum(0)
        nobs[k] = n
        with np.errstate(invalid="ignore", divide="ignore"):
            fo[k] = np.where(n >= min_obs, 100.0 * nw / n, np.nan)
        fo[k][never_water & land] = freq_filled[k][never_water & land]      # no obs layer for never-water pixels: keep gap-filled (dry) value
    fo[:, ~land] = np.nan
    z = zarr.open_group(zarr.DirectoryStore(f"{OUT}/{cid}_annual_freq.zarr"), mode="w")
    for name, arr, dims in [("freq", fo, ["year", "y", "x"]), ("n_obs", nobs, ["year", "y", "x"]), ("years", years, ["year"]), ("lat", lat, ["y"]), ("lon", lon, ["x"]),
                            ("mask", mask, ["y", "x"]), ("land", land, ["y", "x"]), ("never_water", never_water, ["y", "x"])]:
        d = z.create_dataset(name, data=arr, chunks=arr.shape if arr.ndim <= 2 else (1, ny, nx), compressor=zarr.Blosc(cname="zstd", clevel=3)); d.attrs["_ARRAY_DIMENSIONS"] = dims
    z.attrs.update(dict(county_id=cid, min_obs=min_obs, units="percent of observed days classified water"))
    ever = land & ~never_water
    complete = land & np.all(np.isfinite(fo), axis=0)
    rows = [dict(county=cid, state=cid.rsplit("_", 1)[1], n_land=int(land.sum()), n_everwater=int(ever.sum()), n_complete_obs_series=int(complete.sum()),
                 mean_obs_days_per_year=float(nobs[:, ever].mean()) if ever.any() else np.nan, p10_obs_days=float(np.percentile(nobs[:, ever], 10)) if ever.any() else np.nan,
                 share_pixelyears_below_min=float((nobs[:, ever] < min_obs).mean()) if ever.any() else np.nan)]
    print(f"{cid:22s} {time.time()-t0:.0f}s  ever-water {ever.sum():7d}  mean obs days/yr {rows[0]['mean_obs_days_per_year']:.0f}", flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=12); ap.add_argument("--min-obs", type=int, default=30); a = ap.parse_args()
    cids = sorted(os.path.basename(p).replace(".zarr", "") for p in glob.glob(f"{NEW}/*.zarr")); rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(one, c, a.min_obs) for c in cids]): rows += f.result()
    df = pd.DataFrame(rows).sort_values("county"); df.to_csv(f"{OUT}/coverage_summary.csv", index=False)
    print(df.groupby("state")[["mean_obs_days_per_year", "p10_obs_days", "share_pixelyears_below_min"]].mean().round(2).to_string()); print("DONE")

"""Seasonal annual inundation-frequency maps (sensitivity to seasons, Supplementary Table 4).

For each county and calendar year, frequency computed from two seasons only:
  hurricane     = June to November  (storm and cloud season)
  nonhurricane  = December to May   (fewer storms, fewer clouds)
Written in the same layout as annual_frequency_maps.py so eha_v2.py / pixel_trends_v2.py run on them with EHA_AF set:
  <root>/outputs_v2/annual_frequency_season/<season>/<County>_<ST>_annual_freq.zarr
Usage: python seasonal_frequency_maps.py [--workers 12]
"""
import argparse, glob, os, time
import numpy as np, pandas as pd, zarr
from concurrent.futures import ProcessPoolExecutor, as_completed
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))

ROOT = GULF_ROOT
NEW = f"{ROOT}/data/by_county_v2"; OUT = f"{ROOT}/outputs_v2/annual_frequency_season"
SEASONS = {"hurricane": [6, 7, 8, 9, 10, 11], "nonhurricane": [12, 1, 2, 3, 4, 5]}


def one(cid):
    t0 = time.time()
    g = zarr.open(f"{NEW}/{cid}.zarr", "r"); times = pd.to_datetime(g["time"][:]); years = np.array(sorted(set(times.year)))
    mask = g["mask"][:].astype(bool); lat, lon = g["lat"][:], g["lon"][:]; ny, nx = mask.shape
    out = {s: np.full((len(years), ny, nx), np.nan, np.float32) for s in SEASONS}
    fixed255 = None
    for k, yr in enumerate(years):
        sel = np.where(times.year == yr)[0]; w = g["water"][sel[0]:sel[-1] + 1]; months = times.month[sel]
        if fixed255 is None: fixed255 = w[0] == 255
        for s, mlist in SEASONS.items():
            m = np.isin(months, mlist); ws = w[m]
            valid = (ws != 255).sum(0)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[s][k] = np.where(valid > 0, 100.0 * (ws == 1).sum(0) / valid, np.nan)
    land = mask & ~fixed255
    for s in SEASONS:
        out[s][:, ~land] = np.nan
        d = f"{OUT}/{s}"; os.makedirs(d, exist_ok=True)
        z = zarr.open_group(zarr.DirectoryStore(f"{d}/{cid}_annual_freq.zarr"), mode="w")
        for name, arr, dims in [("freq", out[s], ["year", "y", "x"]), ("years", years, ["year"]), ("lat", lat, ["y"]), ("lon", lon, ["x"]), ("mask", mask, ["y", "x"]), ("land", land, ["y", "x"])]:
            dd = z.create_dataset(name, data=arr, chunks=arr.shape if arr.ndim <= 2 else (1, ny, nx), compressor=zarr.Blosc(cname="zstd", clevel=3)); dd.attrs["_ARRAY_DIMENSIONS"] = dims
        z.attrs.update(dict(county_id=cid, season=s, months=SEASONS[s], units="percent of valid season days classified water"))
    print(f"{cid:22s} {time.time()-t0:.0f}s", flush=True); return cid


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=12); a = ap.parse_args()
    cids = sorted(os.path.basename(p).replace(".zarr", "") for p in glob.glob(f"{NEW}/*.zarr"))
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(one, c) for c in cids]): f.result()
    print("DONE")

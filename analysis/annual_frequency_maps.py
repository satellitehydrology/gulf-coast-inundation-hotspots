"""Annual inundation-frequency maps from the rebuilt county cubes, plus the initial-cube version for comparison.

For each county and calendar year:
  freq_new = 100 * (days classified water) / (days not 255 in year)    [rebuilt cube; 255 only on 2021-06-02 anomaly]
  freq_old = 100 * (days water) / (days not 255)                       [initial cube, for comparison]
Pixels outside the county mask or in the fixed 255 (ocean/outside) set are NaN.

Writes <root>/outputs_v2/annual_frequency/<County>_<ST>_annual_freq.zarr with
  freq (year, y, x) float32, freq_oldcube (year, y, x) float32, years, lat, lon, mask, land (bool)
and a summary CSV (per county and year: mean over land of freq_new, freq_old, mean/max |diff|, share |diff|>5 pp).

Usage: python annual_frequency_maps.py [--counties ...] [--workers 12]
"""
import argparse, glob, os, time
import numpy as np, pandas as pd, zarr
from concurrent.futures import ProcessPoolExecutor, as_completed
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))

ROOT = GULF_ROOT
OLD = f"{ROOT}/GWP_data/by_county"; NEW = f"{ROOT}/data/by_county_v2"
OUT = f"{ROOT}/outputs_v2/annual_frequency"; os.makedirs(OUT, exist_ok=True)


def one(cid):
    t0 = time.time()
    gn = zarr.open(f"{NEW}/{cid}.zarr", "r"); go = zarr.open(f"{OLD}/{cid}.zarr", "r")
    times = pd.to_datetime(gn["time"][:]); years = np.array(sorted(set(times.year)))
    mask = gn["mask"][:].astype(bool); lat, lon = gn["lat"][:], gn["lon"][:]
    ny, nx = mask.shape
    fn = np.full((len(years), ny, nx), np.nan, np.float32); fo = fn.copy()
    fixed255 = None
    for k, yr in enumerate(years):
        sel = np.where(times.year == yr)[0]
        wn = gn["water"][sel[0]:sel[-1] + 1]
        if fixed255 is None:
            fixed255 = wn[0] == 255   # the fixed ocean/outside set (identical on every day except the 2021-06-02 anomaly)
        valid_n = (wn != 255).sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            fn[k] = np.where(valid_n > 0, 100.0 * (wn == 1).sum(0) / valid_n, np.nan)
        wo = go["water"][sel[0]:sel[-1] + 1]
        valid = (wo != 255).sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            fo[k] = np.where(valid > 0, 100.0 * (wo == 1).sum(0) / valid, np.nan)
    land = mask & ~fixed255
    fn[:, ~land] = np.nan; fo[:, ~land] = np.nan
    g = zarr.open_group(zarr.DirectoryStore(f"{OUT}/{cid}_annual_freq.zarr"), mode="w")
    for name, arr, dims in [("freq", fn, ["year", "y", "x"]), ("freq_oldcube", fo, ["year", "y", "x"]),
                            ("years", years, ["year"]), ("lat", lat, ["y"]), ("lon", lon, ["x"]),
                            ("mask", mask, ["y", "x"]), ("land", land, ["y", "x"])]:
        d = g.create_dataset(name, data=arr, chunks=arr.shape if arr.ndim <= 2 else (1, ny, nx),
                             compressor=zarr.Blosc(cname="zstd", clevel=3))
        d.attrs["_ARRAY_DIMENSIONS"] = dims
    g.attrs.update(dict(county_id=cid, units="percent of days classified water", source_new=NEW, source_old=OLD))
    rows = []
    for k, yr in enumerate(years):
        d = fn[k][land] - fo[k][land]; d = d[np.isfinite(d)]
        rows.append(dict(county=cid, year=int(yr), mean_freq_new=float(np.nanmean(fn[k][land])),
                         mean_freq_old=float(np.nanmean(fo[k][land])), mean_abs_diff=float(np.abs(d).mean()) if d.size else np.nan,
                         max_abs_diff=float(np.abs(d).max()) if d.size else np.nan,
                         share_absdiff_gt5=float((np.abs(d) > 5).mean()) if d.size else np.nan, n_land=int(land.sum())))
    print(f"{cid:22s} done {time.time()-t0:.0f}s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--counties", nargs="*"); ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    cids = a.counties or sorted(os.path.basename(p).replace(".zarr", "") for p in glob.glob(f"{NEW}/*.zarr"))
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(one, c) for c in cids]):
            rows += f.result()
    df = pd.DataFrame(rows).sort_values(["county", "year"])
    df.to_csv(f"{OUT}/annual_frequency_summary.csv", index=False)
    print(df.groupby("county")[["mean_freq_new", "mean_freq_old", "mean_abs_diff", "share_absdiff_gt5"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()

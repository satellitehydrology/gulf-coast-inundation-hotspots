"""Rebuild the 54 county GWP cubes directly from the daily GeoTIFFs.

Why: the initial county cubes in GWP_data/by_county/ (one zarr store per county with the daily `water` array and the
county grid: lat, lon, mask, time) carry chunk-aligned spurious 255 (no-data) blocks on land pixels. The daily
GeoTIFFs are intact.

What: for every county, keep the grid of the initial cube (lat, lon, mask, time, attrs are copied unchanged, only
`water` is rebuilt), locate the county window in the daily-TIF grid, read that window from each of the
8,036 daily files, and write <root>/data/by_county_v2/<County>_<ST>.zarr with chunks (366, Y, X).

Verification (per county, written to the zarr attrs and to a CSV):
  * the set of 255 pixels is identical on every day (it must equal the fixed ocean/outside set);
  * that fixed set equals the pixels that were 255 on *every* day in the initial cube;
  * lat/lon of the window match the TIF transform within 1e-9 degrees.

Usage:
  python rebuild_county_cubes.py [--counties Pinellas_FL Harris_TX] [--years 2003 2004] [--workers 12]
Nothing in GWP_data/by_county/ (initial cubes) is modified.
"""
import argparse, glob, os, sys, time, json
import numpy as np, pandas as pd, zarr, rasterio
from rasterio.windows import Window
from concurrent.futures import ProcessPoolExecutor, as_completed
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))

ROOT = GULF_ROOT
OLD = f"{ROOT}/GWP_data/by_county"
NEW = f"{ROOT}/data/by_county_v2"
DAILY = f"{ROOT}/GWP_data/gulf_coast_daily"
REPORT_DIR = f"{ROOT}/outputs_v2"
os.makedirs(NEW, exist_ok=True); os.makedirs(REPORT_DIR, exist_ok=True)


def tif_path(ts):
    return f"{DAILY}/{ts.year:04d}/{ts.month:02d}/{ts.day:02d}/GWP.OSWF.DAILY.{ts.strftime('%Y%m%d')}.v1.tif"


def county_window(lat, lon, transform):
    """Row/col offsets of the county grid inside the daily-TIF grid (pixel centres -> indices)."""
    inv = ~transform
    c0, r0 = inv * (lon[0], lat[0])
    r0, c0 = int(np.floor(r0)), int(np.floor(c0))
    # check alignment: TIF pixel-centre coordinates of the window corner must equal lat[0]/lon[0]
    xc, yc = transform * (c0 + 0.5, r0 + 0.5)
    assert abs(xc - lon[0]) < 1e-9 and abs(yc - lat[0]) < 1e-9, (xc, lon[0], yc, lat[0])
    return r0, c0


def rebuild_one(cid, years=None):
    t0 = time.time()
    g_old = zarr.open(f"{OLD}/{cid}.zarr", "r")
    lat, lon = g_old["lat"][:], g_old["lon"][:]
    mask = g_old["mask"][:]
    times = pd.to_datetime(g_old["time"][:])
    ny, nx = len(lat), len(lon)
    if years is not None:
        keep = times.year.isin(years)
        times_sel = times[keep]
    else:
        times_sel = times
    nt = len(times_sel)

    with rasterio.open(tif_path(times_sel[0])) as src:
        r0, c0 = county_window(lat, lon, src.transform)
        win = Window(c0, r0, nx, ny)
        assert r0 + ny <= src.height and c0 + nx <= src.width

    out = f"{NEW}/{cid}.zarr"
    if os.path.exists(out):
        import shutil; shutil.rmtree(out)
    g = zarr.open_group(zarr.DirectoryStore(out), mode="w")
    water = g.create_dataset("water", shape=(nt, ny, nx), chunks=(366, ny, nx), dtype=np.uint8,
                             fill_value=255, compressor=zarr.Blosc(cname="zstd", clevel=3))
    water.attrs["_ARRAY_DIMENSIONS"] = ["time", "y", "x"]
    for name, arr, dims in [("lat", lat, ["y"]), ("lon", lon, ["x"]), ("mask", mask, ["y", "x"]),
                            ("time", times_sel.values.astype("datetime64[ns]"), ["time"])]:
        d = g.create_dataset(name, data=arr, chunks=arr.shape if arr.ndim else None)
        d.attrs["_ARRAY_DIMENSIONS"] = dims
        if name == "mask":
            d.attrs["method"] = "point-in-polygon"
    for k, v in g_old.attrs.items():
        g.attrs[k] = v
    g.attrs["rebuilt_from"] = "GWP_data/gulf_coast_daily daily GeoTIFFs"
    g.attrs["rebuilt_on"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    g.attrs["window_row_col_in_daily_tif"] = [int(r0), int(c0)]

    # read year by year, write one chunk per year
    fixed255 = None
    violations = []
    yr_list = sorted(set(times_sel.year))
    idx0 = 0
    for yr in yr_list:
        sel = np.where(times_sel.year == yr)[0]
        blk = np.empty((len(sel), ny, nx), np.uint8)
        for j, i in enumerate(sel):
            with rasterio.open(tif_path(times_sel[i])) as src:
                blk[j] = src.read(1, window=win)
        is255 = blk == 255
        if fixed255 is None:
            fixed255 = is255[0].copy()
        bad = np.where(~(is255 == fixed255[None]).all(axis=(1, 2)))[0]
        for b in bad:
            violations.append(str(times_sel[sel[b]].date()))
        water[idx0:idx0 + len(sel)] = blk
        idx0 += len(sel)

    # compare with the initial cube's always-255 set (pixels that were 255 on every day in the initial cube)
    old_w = g_old["water"]
    cnt = np.zeros((ny, nx), np.int64)
    for i in range(0, old_w.shape[0], 400):
        cnt += (old_w[i:i + 400] == 255).sum(0)
    old_always = cnt == old_w.shape[0]
    agree = bool(np.array_equal(old_always, fixed255))
    n_land = int((mask.astype(bool) & ~fixed255).sum())
    g.attrs["verification"] = json.dumps(dict(n_days=nt, fixed_255_pixels=int(fixed255.sum()),
                                              days_with_different_255_set=len(violations),
                                              fixed255_equals_old_always255=agree, n_land_pixels=n_land))
    return dict(county=cid, n_days=nt, ny=ny, nx=nx, n_mask=int(mask.sum()), n_land=n_land,
                fixed_255=int(fixed255.sum()), days_violating=len(violations),
                violating_days=";".join(violations[:10]), fixed255_equals_old_always255=agree,
                row0=r0, col0=c0, seconds=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counties", nargs="*")
    ap.add_argument("--years", nargs="*", type=int)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    cids = a.counties or sorted(os.path.basename(p).replace(".zarr", "") for p in glob.glob(f"{OLD}/*.zarr"))
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(rebuild_one, c, a.years): c for c in cids}
        for f in as_completed(futs):
            try:
                r = f.result(); rows.append(r)
                print(f"{r['county']:22s} {r['n_days']} days  land {r['n_land']:7d}  fixed255 {r['fixed_255']:7d}  "
                      f"violations {r['days_violating']}  old-always-255 agrees: {r['fixed255_equals_old_always255']}  "
                      f"{r['seconds']}s  [{time.time()-t0:.0f}s]", flush=True)
            except Exception as e:
                print(f"{futs[f]:22s} FAILED: {e!r}", flush=True); rows.append(dict(county=futs[f], error=repr(e)))
    tag = "" if not a.years else "_test"
    pd.DataFrame(rows).sort_values("county").to_csv(f"{REPORT_DIR}/cube_rebuild_verification{tag}.csv", index=False)
    print("DONE", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()

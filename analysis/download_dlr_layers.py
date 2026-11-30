"""Download DLR Global WaterPack quality layers for the Gulf study window (windowed COG reads over HTTP).

  --mode annual : GWP.OSWF.ANNUAL.YYYY.v1.reliability.tif, 2003..2024 (missing years are skipped and listed)
                  -> <root>/obs_layers/annual_reliability.zarr  (reliability[year, y, x] uint8, years)
  --mode daily  : GWP.OSWF.DAILY.YYYYMMDD.v1.obs.tif, 2003-01-01..2024-12-31
                  -> <root>/obs_layers/daily_obs.zarr  (obs[time, y, x] uint8, chunks (1, Y, X); resumable)

Values (Klein et al. 2024): obs 0 = no clear observation, 1 = observation; reliability 0..100 (% of observed days
in a 30-day window); 101 = land never water, 102 = ocean; 255 = nodata. Only defined for ever-water pixels.
The window is exactly the daily-TIF grid of GWP_data/gulf_coast_daily (3263 x 8548, 0.0020833 deg).
"""
import argparse, os, sys, time
import numpy as np, pandas as pd, zarr, rasterio
from rasterio.windows import Window
from concurrent.futures import ThreadPoolExecutor, as_completed
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "4"); os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "3")

ROOT = GULF_ROOT
OUT = f"{ROOT}/obs_layers"; os.makedirs(OUT, exist_ok=True)
TEMPLATE = f"{ROOT}/GWP_data/gulf_coast_daily/2017/08/20/GWP.OSWF.DAILY.20170820.v1.tif"
BASE = "https://download.geoservice.dlr.de/GWP/files"

with rasterio.open(TEMPLATE) as t:
    T_TRANSFORM, NY, NX = t.transform, t.height, t.width
    LAT = T_TRANSFORM.f + (np.arange(NY) + 0.5) * T_TRANSFORM.e
    LON = T_TRANSFORM.c + (np.arange(NX) + 0.5) * T_TRANSFORM.a


def read_window(url, retries=5):
    last = None
    for k in range(retries):
        try:
            with rasterio.open("/vsicurl/" + url) as src:
                inv = ~src.transform
                c0, r0 = inv * (T_TRANSFORM.c, T_TRANSFORM.f)
                r0, c0 = int(round(r0)), int(round(c0))
                # alignment check against the local grid
                xc, yc = src.transform * (c0, r0)
                assert abs(xc - T_TRANSFORM.c) < 1e-7 and abs(yc - T_TRANSFORM.f) < 1e-7, (xc, yc)
                return src.read(1, window=Window(c0, r0, NX, NY))
        except Exception as e:
            last = e; time.sleep(2 * (k + 1))
    raise RuntimeError(f"{url}: {last!r}")


def annual():
    years = list(range(2003, 2025)); got, missing = [], []
    store = f"{OUT}/annual_reliability.zarr"
    g = zarr.open_group(zarr.DirectoryStore(store), mode="a")
    if "reliability" not in g:
        rel = g.create_dataset("reliability", shape=(len(years), NY, NX), chunks=(1, NY, NX), dtype=np.uint8,
                               fill_value=255, compressor=zarr.Blosc(cname="zstd", clevel=3))
        rel.attrs["_ARRAY_DIMENSIONS"] = ["year", "y", "x"]
        g.create_dataset("years", data=np.array(years)).attrs["_ARRAY_DIMENSIONS"] = ["year"]
        g.create_dataset("lat", data=LAT).attrs["_ARRAY_DIMENSIONS"] = ["y"]
        g.create_dataset("lon", data=LON).attrs["_ARRAY_DIMENSIONS"] = ["x"]
    rel = g["reliability"]
    for k, yr in enumerate(years):
        url = f"{BASE}/yearly/{yr}/GWP.OSWF.ANNUAL.{yr}.v1.reliability.tif"
        try:
            a = read_window(url, retries=2); rel[k] = a; got.append(yr)
            v = a[a <= 100]
            print(f"{yr}: ok  ever-water px {v.size:,}  mean reliability {v.mean():.1f}", flush=True)
        except Exception as e:
            missing.append(yr); print(f"{yr}: MISSING ({str(e)[:80]})", flush=True)
    g.attrs.update(dict(years_available=got, years_missing=missing, source=BASE, downloaded=pd.Timestamp.now().isoformat()))
    print("annual done; missing:", missing)


def daily(workers):
    times = pd.date_range("2003-01-01", "2024-12-31", freq="D")
    store = f"{OUT}/daily_obs.zarr"
    g = zarr.open_group(zarr.DirectoryStore(store), mode="a")
    if "obs" not in g:
        obs = g.create_dataset("obs", shape=(len(times), NY, NX), chunks=(1, NY, NX), dtype=np.uint8,
                               fill_value=255, compressor=zarr.Blosc(cname="zstd", clevel=3))
        obs.attrs["_ARRAY_DIMENSIONS"] = ["time", "y", "x"]
        g.create_dataset("time", data=times.values.astype("datetime64[ns]")).attrs["_ARRAY_DIMENSIONS"] = ["time"]
        g.create_dataset("lat", data=LAT).attrs["_ARRAY_DIMENSIONS"] = ["y"]
        g.create_dataset("lon", data=LON).attrs["_ARRAY_DIMENSIONS"] = ["x"]
        g.attrs.update(dict(values="0 no obs, 1 obs, 101 land never water, 102 ocean, 255 not downloaded", source=BASE))
    obs = g["obs"]
    todo = [i for i in range(len(times)) if not os.path.exists(f"{store}/obs/{i}.0.0")]
    print(f"{len(todo)} of {len(times)} days to download with {workers} workers", flush=True)
    failures = []; t0 = time.time(); done = 0

    def job(i):
        ts = times[i]
        url = f"{BASE}/daily/{ts.year:04d}/{ts.month:02d}/{ts.day:02d}/GWP.OSWF.DAILY.{ts.strftime('%Y%m%d')}.v1.obs.tif"
        a = read_window(url); obs[i] = a
        return i, int((a == 1).sum()), int((a == 0).sum())

    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(job, i): i for i in todo}
        for f in as_completed(futs):
            try:
                i, n1, n0 = f.result(); done += 1
                if done % 200 == 0 or done == len(todo):
                    rate = done / (time.time() - t0)
                    print(f"{done}/{len(todo)}  last {times[i].date()} obs={n1:,} noobs={n0:,}  {rate*3600:.0f}/h  "
                          f"eta {(len(todo)-done)/max(rate,1e-6)/60:.0f} min", flush=True)
            except Exception as e:
                failures.append((int(futs[f]), str(times[futs[f]].date()), repr(e)[:200]))
    pd.DataFrame(failures, columns=["index", "date", "error"]).to_csv(f"{OUT}/daily_obs_failures.csv", index=False)
    print("daily done; failures:", len(failures), f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", choices=["annual", "daily"], required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    annual() if a.mode == "annual" else daily(a.workers)

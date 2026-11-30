"""Validation of hotspot pixels against independent imagery (Sentinel-2, NAIP and Sentinel-1), Supplementary Section 8.
The summaries used in the paper are made by sentinel2_paired_summary.py (Sentinel-2, NAIP) and sentinel1_summary.py (Sentinel-1).

Subcommands
  sample     stratified random sample of hotspot pixels: category group (NI = New + Intensifying; DIM = Diminishing;
             OTH = Sporadic + Oscillating + Consecutive + Historical) x land cover (DEV = developed-dominant pixel;
             NAT = all other classes), N per stratum; writes sample.csv with the GWP water-day dates 2017-2022 per pixel
  s2         for each sampled pixel: Sentinel-2 L2A scenes (AWS Earth Search, no account) within +-1 day of up to K dates
             on which GWP classified the pixel as water, and up to 2 dates on which it was not water; water fraction of the
             250 m footprint from MNDWI > 0 (green, SWIR 20 m) and from the scene classification (SCL water), clear-cell
             share; true-colour thumbnail per check; writes s2_checks.csv
  naip       latest NAIP (Microsoft Planetary Computer, anonymous SAS) 0.6 m RGB+NIR for each pixel: NDWI water fraction and
             a thumbnail for site-type review; writes naip_checks.csv
  summarize  per-pixel verdict (confirmed / false positive / ambiguous) and false-positive rates by stratum with Wilson CIs;
             writes validation_summary.csv and review_sheet.csv (one row per pixel with thumbnail paths)
  s1         Sentinel-1 RTC (Microsoft Planetary Computer) VV backscatter within +-1 day of GWP water and non-water dates;
             share of 10 m cells below -16 dB; each date flagged as an actual MODIS observation or gap-filled; writes s1_checks.csv
Outputs: <root>/outputs_v2/validation_imagery/
Usage: python imagery_validation.py sample --per-stratum 80 ; python imagery_validation.py s2 ; ... naip ; ... s1 ; ... summarize
"""
import argparse, glob, json, os, sys, time, urllib.request, urllib.parse
import numpy as np, pandas as pd, zarr, rasterio, rasterio.warp, rasterio.windows
from rasterio.windows import from_bounds
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR"); os.environ.setdefault("AWS_NO_SIGN_REQUEST", "YES"); os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "3"); os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")
ROOT = GULF_ROOT; R = ROOT; O = f"{R}/outputs_v2"; EHA = f"{O}/EHA"; CUBE = f"{R}/data/by_county_v2"
CCAP = f"{ROOT}/ccap_coastal_county/ccap_coastal_county.tif"; OUT = f"{O}/validation_imagery"; os.makedirs(f"{OUT}/thumbs", exist_ok=True)
GROUPS = {"NI": ["New Hot Spot", "Intensifying Hot Spot"], "DIM": ["Diminishing Hot Spot"], "OTH": ["Sporadic Hot Spot", "Oscillating Hot Spot", "Consecutive Hot Spot", "Historical Hot Spot"]}
DEV_CODES = {2, 3, 4, 5}; BG = {0}
EARTH_SEARCH = "https://earth-search.aws.element84.com/v1/search"; PC_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"; PC_SAS = "https://planetarycomputer.microsoft.com/api/sas/v1/token/naip"
RES = 0.0020833333333333333


def post(url, body, timeout=60):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


# ------------------------------------------------------------------ sample
def cmd_sample(per_stratum, seed=42):
    rng = np.random.default_rng(seed); rows = []
    for s in sorted(glob.glob(f"{EHA}/*_eha.zarr")):
        cid = os.path.basename(s).replace("_eha.zarr", ""); g = zarr.open(s, "r"); cls = g["classification"][:].astype(str); lat, lon = g["lat"][:], g["lon"][:]; mask = g["mask"][:].astype(bool)
        ny, nx = cls.shape; top = lat[0] + RES / 2; left = lon[0] - RES / 2
        with rasterio.open(CCAP) as src:
            win = from_bounds(left, lat[-1] - RES / 2, lon[-1] + RES / 2, top, src.transform); arr = np.nan_to_num(src.read(1, window=win), nan=0).astype(np.int16); tr = src.window_transform(win)
        h, w = arr.shape; cx = tr.c + (np.arange(w) + 0.5) * tr.a; cy = tr.f + (np.arange(h) + 0.5) * tr.e
        col = np.floor((cx - left) / RES).astype(int); row = np.floor((top - cy) / RES).astype(int); okc = (col >= 0) & (col < nx); okr = (row >= 0) & (row < ny)
        rr, cc = np.meshgrid(row[okr], col[okc], indexing="ij"); v = arr[np.ix_(okr, okc)]
        pix = (rr * nx + cc).ravel(); vv = v.ravel(); dev = np.bincount(pix, weights=np.isin(vv, list(DEV_CODES)), minlength=ny * nx); tot = np.bincount(pix, weights=~np.isin(vv, list(BG)), minlength=ny * nx)
        dev_share = np.where(tot > 0, dev / np.maximum(tot, 1), 0).reshape(ny, nx)
        for grp, cats in GROUPS.items():
            sel = np.isin(cls, cats) & mask; ii, jj = np.where(sel)
            for i, j in zip(ii, jj):
                rows.append(dict(county=cid, state=cid.rsplit("_", 1)[1], i=int(i), j=int(j), lon=float(lon[j]), lat=float(lat[i]), category=cls[i, j], group=grp, dev_share=float(dev_share[i, j]), lc="DEV" if dev_share[i, j] >= 0.5 else "NAT"))
    df = pd.DataFrame(rows); df["stratum"] = df.group + "_" + df.lc
    # water days 2017-2022 for EVERY candidate pixel (a Gi* hotspot pixel need not itself be water: the statistic is a neighbourhood mean)
    df["n_water_days_2017_2022"] = 0
    for cid, d in df.groupby("county"):
        g = zarr.open(f"{CUBE}/{cid}.zarr", "r"); t = pd.to_datetime(g["time"][:]); sel = np.where((t.year >= 2017) & (t.year <= 2022))[0]
        w = g["water"][sel[0]:sel[-1] + 1]; df.loc[d.index, "n_water_days_2017_2022"] = (w[:, d.i.values, d.j.values] == 1).sum(0)
    pop = df.groupby("stratum").agg(n_px=("i", "size"), n_ever_water=("n_water_days_2017_2022", lambda x: int((x > 0).sum())), median_water_days=("n_water_days_2017_2022", "median"))
    pop["share_never_water_2017_2022"] = 1 - pop.n_ever_water / pop.n_px; pop.round(3).to_csv(f"{OUT}/population_by_stratum.csv"); print(pop.round(3).to_string())
    cand = df[df.n_water_days_2017_2022 > 0]
    samp = cand.groupby("stratum", group_keys=False).apply(lambda d: d.sample(min(per_stratum, len(d)), random_state=seed)).reset_index(drop=True)
    # GWP water dates 2017-2022 and non-water dates for each sampled pixel
    dates_w, dates_d, nwater = [], [], []
    for cid, d in samp.groupby("county"):
        g = zarr.open(f"{CUBE}/{cid}.zarr", "r"); t = pd.to_datetime(g["time"][:]); sel = np.where((t.year >= 2017) & (t.year <= 2022))[0]
        w = g["water"][sel[0]:sel[-1] + 1][:, d.i.values, d.j.values]; tt = t[sel]
        for k in range(len(d)):
            ww = np.where(w[:, k] == 1)[0]; dd = np.where(w[:, k] == 0)[0]
            dates_w.append(";".join(tt[rng.permutation(ww)[:40]].strftime("%Y-%m-%d"))); dates_d.append(";".join(tt[rng.permutation(dd)[:20]].strftime("%Y-%m-%d"))); nwater.append(int(len(ww)))
        samp.loc[d.index, "gwp_water_dates_2017_2022"] = dates_w[-len(d):]; samp.loc[d.index, "gwp_nonwater_dates"] = dates_d[-len(d):]; samp.loc[d.index, "n_water_days_2017_2022"] = nwater[-len(d):]
    samp.to_csv(f"{OUT}/sample.csv", index=False); print("sample:", samp.stratum.value_counts().to_dict(), "->", f"{OUT}/sample.csv")


# ------------------------------------------------------------------ Sentinel-2
def s2_scenes(lon, lat, start, end, cloud=40):
    """All Sentinel-2 L2A scenes over the point in [start, end] with cloud cover below `cloud`; 100-item pages, next links followed
    (Earth Search returns a 502 for page sizes of a few hundred, which an earlier version swallowed as 'no scenes')."""
    body = {"collections": ["sentinel-2-l2a"], "intersects": {"type": "Point", "coordinates": [lon, lat]}, "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z", "limit": 100, "query": {"eo:cloud_cover": {"lt": cloud}}}
    feats = []
    for _ in range(30):
        try: j = post(EARTH_SEARCH, body)
        except Exception as e:
            if feats: break
            time.sleep(3)
            try: j = post(EARTH_SEARCH, body)
            except Exception: return []
        feats += j.get("features", [])
        nxt = [l for l in j.get("links", []) if l.get("rel") == "next" and l.get("body")]
        if not nxt: break
        body = {**body, **nxt[0]["body"]} if nxt[0].get("merge") else nxt[0]["body"]; body.setdefault("limit", 100)
    return [(pd.Timestamp(f["properties"]["datetime"][:10]), f) for f in feats]


def s2_check(f, lon, lat, thumb=None):
    """Water fraction of the 250 m footprint centred on (lon, lat) on one Sentinel-2 scene."""
    out = {}
    with rasterio.open(f["assets"]["green"]["href"]) as src:
        crs = src.crs; x, y = rasterio.warp.transform("EPSG:4326", crs, [lon], [lat]); x, y = x[0], y[0]
        half = RES / 2 * 111000 * np.cos(np.deg2rad(lat)); halfy = RES / 2 * 111000
        bounds = (x - half, y - halfy, x + half, y + halfy); g = src.read(1, window=from_bounds(*bounds, src.transform)).astype(float)
    with rasterio.open(f["assets"]["swir16"]["href"]) as src: s = src.read(1, window=from_bounds(*bounds, src.transform)).astype(float)
    with rasterio.open(f["assets"]["scl"]["href"]) as src: scl = src.read(1, window=from_bounds(*bounds, src.transform))
    s = np.kron(s, np.ones((2, 2)))[:g.shape[0], :g.shape[1]]; scl = np.kron(scl, np.ones((2, 2)))[:g.shape[0], :g.shape[1]]
    clear = ~np.isin(scl, [0, 1, 3, 8, 9, 10, 11]) & (g > 0)
    mndwi = (g - s) / (g + s + 1e-6)
    out["n_cells"] = int(g.size); out["clear_share"] = float(clear.mean()) if g.size else np.nan
    out["mndwi_water_frac"] = float((mndwi[clear] > 0).mean()) if clear.any() else np.nan; out["scl_water_frac"] = float((scl[clear] == 6).mean()) if clear.any() else np.nan
    if thumb:
        try:
            with rasterio.open(f["assets"]["visual"]["href"]) as src:
                xb = (x - 3 * half, y - 3 * halfy, x + 3 * half, y + 3 * halfy); rgb = src.read(window=from_bounds(*xb, src.transform))
            fig, ax = plt.subplots(figsize=(3, 3), dpi=120); ax.imshow(np.moveaxis(rgb, 0, -1)); n = rgb.shape[1]; ax.add_patch(plt.Rectangle((n / 3, n / 3), n / 3, n / 3, fill=False, edgecolor="yellow", lw=1.5)); ax.set_axis_off()
            ax.set_title(f"{f['properties']['datetime'][:10]} MNDWI water {out['mndwi_water_frac']:.2f}", fontsize=8); fig.savefig(thumb, bbox_inches="tight"); plt.close(fig)
        except Exception: pass
    return out


def _s2_pixel(rec, k_water=4, k_dry=2):
    """Sentinel-2 checks for one sampled pixel: up to k_water GWP water dates and k_dry non-water dates with a clear scene within one day."""
    r = pd.Series(rec); rows = []
    scenes = s2_scenes(r.lon, r.lat, "2017-01-01", "2022-12-31"); sdates = {d: f for d, f in scenes}
    if not scenes: return [dict(county=r.county, i=r.i, j=r.j, stratum=r.stratum, note="no scenes")]
    def nearest(dstr):
        d = pd.Timestamp(dstr); cands = [(abs((sd - d).days), sd) for sd in sdates if abs((sd - d).days) <= 1]
        return sdates[min(cands)[1]] if cands else None
    got = 0
    for kind, lst, kmax in [("water", str(r.gwp_water_dates_2017_2022).split(";"), k_water), ("dry", str(r.gwp_nonwater_dates).split(";"), k_dry)]:
        c = 0
        for dstr in lst:
            if c >= kmax or not dstr or dstr == "nan": break
            f = nearest(dstr)
            if f is None: continue
            try:
                res = s2_check(f, r.lon, r.lat, thumb=f"{OUT}/thumbs/{r.county}_{r.i}_{r.j}_{kind}_{dstr}.png" if c == 0 else None)
            except Exception as e:
                res = dict(note=repr(e)[:120])
            if res.get("clear_share", 0) < 0.8: continue
            rows.append(dict(county=r.county, i=r.i, j=r.j, stratum=r.stratum, category=r.category, lc=r.lc, kind=kind, gwp_date=dstr, s2_date=f["properties"]["datetime"][:10], s2_id=f["id"], **res)); c += 1; got += 1
    if got == 0: rows.append(dict(county=r.county, i=r.i, j=r.j, stratum=r.stratum, note="no clear matching scene", n_scenes=len(scenes)))
    return rows


def cmd_s2(k_water=4, k_dry=2, max_pixels=None, workers=8):
    from concurrent.futures import ProcessPoolExecutor
    samp = pd.read_csv(f"{OUT}/sample.csv"); outp = f"{OUT}/s2_checks.csv"; rows = []; done = set()
    if os.path.exists(outp): prev = pd.read_csv(outp); done = set(zip(prev.county, prev.i, prev.j)); rows = prev.to_dict("records")
    todo = [rec for rec in samp.to_dict("records") if (rec["county"], rec["i"], rec["j"]) not in done]
    if max_pixels: todo = todo[:max_pixels]
    t0 = time.time(); n = 0
    with ProcessPoolExecutor(workers) as ex:
        for res in ex.map(_s2_pixel, todo, [k_water] * len(todo), [k_dry] * len(todo)):
            rows += res; n += 1
            if n % 20 == 0: pd.DataFrame(rows).to_csv(outp, index=False); print(f"{n} pixels, {len(rows)} checks, {time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(outp, index=False); print("done", n, "pixels ->", outp)


# ------------------------------------------------------------------ NAIP
def cmd_naip():
    samp = pd.read_csv(f"{OUT}/sample.csv"); rows = []; t0 = time.time()
    token = json.load(urllib.request.urlopen(PC_SAS, timeout=30))["token"]
    for n, (_, r) in enumerate(samp.iterrows()):
        try:
            feats = post(PC_STAC, {"collections": ["naip"], "intersects": {"type": "Point", "coordinates": [r.lon, r.lat]}, "datetime": "2018-01-01T00:00:00Z/2024-12-31T23:59:59Z", "limit": 5})["features"]
        except Exception as e:
            rows.append(dict(county=r.county, i=r.i, j=r.j, note="stac error")); continue
        if not feats: rows.append(dict(county=r.county, i=r.i, j=r.j, note="no naip")); continue
        f = sorted(feats, key=lambda f: f["properties"]["datetime"])[-1]; href = f["assets"]["image"]["href"] + "?" + token
        try:
            with rasterio.open(href) as src:
                x, y = rasterio.warp.transform("EPSG:4326", src.crs, [r.lon], [r.lat]); x, y = x[0], y[0]
                half = RES / 2 * 111000 * np.cos(np.deg2rad(r.lat)); halfy = RES / 2 * 111000
                a = src.read(window=from_bounds(x - half, y - halfy, x + half, y + halfy, src.transform), out_shape=(src.count, 200, 200)).astype(float)
            red, green, nir = a[0], a[1], a[3] if a.shape[0] >= 4 else a[0]
            ndwi = (green - nir) / (green + nir + 1e-6); wf = float((ndwi > 0.1).mean()); dark = float(((red + green + nir) / 3 < 60).mean())
            rows.append(dict(county=r.county, i=r.i, j=r.j, stratum=r.stratum, naip_date=f["properties"]["datetime"][:10], naip_water_frac=wf, naip_dark_frac=dark))
            fig, ax = plt.subplots(figsize=(3, 3), dpi=120); rgb = np.clip(np.stack([a[0], a[1], a[2]], -1) / 255, 0, 1); ax.imshow(rgb); ax.set_axis_off(); ax.set_title(f"NAIP {f['properties']['datetime'][:10]} NDWI water {wf:.2f}", fontsize=8)
            fig.savefig(f"{OUT}/thumbs/{r.county}_{r.i}_{r.j}_naip.png", bbox_inches="tight"); plt.close(fig)
        except Exception as e:
            rows.append(dict(county=r.county, i=r.i, j=r.j, stratum=r.stratum, note=repr(e)[:120]))
        if (n + 1) % 25 == 0: pd.DataFrame(rows).to_csv(f"{OUT}/naip_checks.csv", index=False); print(f"{n+1} pixels {time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/naip_checks.csv", index=False); print("done ->", f"{OUT}/naip_checks.csv")



# ------------------------------------------------------------------ Sentinel-1 RTC (Planetary Computer, anonymous SAS)
def cmd_s1(k_water=6, k_dry=4, vv_db_thresh=-16.0):
    """Cloud-independent check: Sentinel-1 RTC VV backscatter within +-1 day of GWP water and non-water dates at each
    sampled pixel; water fraction = share of 10 m cells with VV below vv_db_thresh dB. Each GWP date is flagged observed
    or interpolated from DLR's daily observation layer. Writes s1_checks.csv."""
    samp = pd.read_csv(f"{OUT}/sample.csv"); outp = f"{OUT}/s1_checks.csv"
    rows = pd.read_csv(outp).to_dict("records") if os.path.exists(outp) else []; done = {(r["county"], r["i"], r["j"]) for r in rows}
    token = json.load(urllib.request.urlopen("https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-1-rtc", timeout=30))["token"]; tok_t = time.time()
    ob = zarr.open(f"{R}/obs_layers/daily_obs.zarr", "r"); ot = pd.to_datetime(ob["time"][:]); olat, olon = ob["lat"][:], ob["lon"][:]
    t0 = time.time(); n = 0
    for _, r in samp.iterrows():
        if (r.county, r.i, r.j) in done: continue
        if time.time() - tok_t > 2400: token = json.load(urllib.request.urlopen("https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-1-rtc", timeout=30))["token"]; tok_t = time.time()
        try: feats = post(PC_STAC, {"collections": ["sentinel-1-rtc"], "intersects": {"type": "Point", "coordinates": [r.lon, r.lat]}, "datetime": "2017-01-01T00:00:00Z/2022-12-31T23:59:59Z", "limit": 1000})["features"]
        except Exception as e: rows.append(dict(county=r.county, i=r.i, j=r.j, stratum=r.stratum, note="stac error")); n += 1; continue
        scenes = {}
        for f in feats:
            d = pd.Timestamp(f["properties"]["datetime"][:10]); scenes.setdefault(d, f)
        oi = int(np.argmin(np.abs(olat - r.lat))); oj = int(np.argmin(np.abs(olon - r.lon)))
        got = 0
        for kind, lst, kmax in [("water", str(r.gwp_water_dates_2017_2022).split(";"), k_water), ("dry", str(r.gwp_nonwater_dates).split(";"), k_dry)]:
            c = 0
            for dstr in lst:
                if c >= kmax or not dstr or dstr == "nan": break
                d = pd.Timestamp(dstr); cands = [(abs((sd - d).days), sd) for sd in scenes if abs((sd - d).days) <= 1]
                if not cands: continue
                f = scenes[min(cands)[1]]
                try:
                    with rasterio.open(f["assets"]["vv"]["href"] + "?" + token) as src:
                        x, y = rasterio.warp.transform("EPSG:4326", src.crs, [r.lon], [r.lat]); x, y = x[0], y[0]
                        half = RES / 2 * 111000 * np.cos(np.deg2rad(r.lat)); halfy = RES / 2 * 111000
                        a = src.read(1, window=from_bounds(x - half, y - halfy, x + half, y + halfy, src.transform)).astype(float)
                    ok = np.isfinite(a) & (a > 0)
                    if ok.sum() < 50: continue
                    db = 10 * np.log10(a[ok]); wf = float((db < vv_db_thresh).mean()); med = float(np.median(db))
                    obs_code = int(ob["obs"][int(np.where(ot == d)[0][0]), oi, oj]) if (ot == d).any() else -1
                    rows.append(dict(county=r.county, i=r.i, j=r.j, stratum=r.stratum, category=r.category, lc=r.lc, kind=kind, gwp_date=dstr, s1_date=f["properties"]["datetime"][:10], s1_id=f["id"][:40],
                                     s1_water_frac=wf, s1_median_db=med, n_cells=int(ok.sum()), gwp_observed=(1 if obs_code == 1 else (0 if obs_code == 0 else -1)))); c += 1; got += 1
                except Exception as e:
                    continue
        if got == 0: rows.append(dict(county=r.county, i=r.i, j=r.j, stratum=r.stratum, note="no matching scene"))
        n += 1
        if n % 20 == 0: pd.DataFrame(rows).to_csv(outp, index=False); print(f"{n} pixels, {len(rows)} checks, {time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(outp, index=False); print("done", n, "pixels ->", outp)

# ------------------------------------------------------------------ summarize
def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return (c - h, c + h)


def cmd_summarize(fp_thresh=0.02, tp_thresh=0.10):
    samp = pd.read_csv(f"{OUT}/sample.csv"); s2 = pd.read_csv(f"{OUT}/s2_checks.csv"); naip = pd.read_csv(f"{OUT}/naip_checks.csv") if os.path.exists(f"{OUT}/naip_checks.csv") else pd.DataFrame()
    w = s2[(s2.kind == "water") & s2.mndwi_water_frac.notna()] if "kind" in s2 else s2.iloc[0:0]
    per = w.groupby(["county", "i", "j"]).agg(n_checks=("mndwi_water_frac", "size"), max_water=("mndwi_water_frac", "max"), mean_water=("mndwi_water_frac", "mean"), max_scl=("scl_water_frac", "max")).reset_index()
    per["verdict"] = np.where(per.max_water >= tp_thresh, "confirmed water", np.where((per.max_water < fp_thresh) & (per.n_checks >= 2), "no water seen (false positive)", "ambiguous"))
    sheet = samp.merge(per, on=["county", "i", "j"], how="left"); sheet["verdict"] = sheet.verdict.fillna("not checked")
    if len(naip) and "naip_water_frac" in naip: sheet = sheet.merge(naip[["county", "i", "j", "naip_date", "naip_water_frac", "naip_dark_frac"]], on=["county", "i", "j"], how="left")
    sheet["thumb_s2"] = [sorted(glob.glob(f"{OUT}/thumbs/{c}_{i}_{j}_water_*.png"))[:1] for c, i, j in zip(sheet.county, sheet.i, sheet.j)]; sheet["thumb_naip"] = [f"{OUT}/thumbs/{c}_{i}_{j}_naip.png" for c, i, j in zip(sheet.county, sheet.i, sheet.j)]
    sheet.to_csv(f"{OUT}/review_sheet.csv", index=False)
    rows = []
    for st, d in sheet[sheet.verdict != "not checked"].groupby("stratum"):
        n = len(d); fp = int((d.verdict == "no water seen (false positive)").sum()); tp = int((d.verdict == "confirmed water").sum()); lo, hi = wilson(fp, n)
        rows.append(dict(stratum=st, n_checked=n, confirmed=tp, false_positive=fp, ambiguous=n - tp - fp, fp_rate=fp / n, fp_ci_low=lo, fp_ci_high=hi))
    for lc in ["DEV", "NAT"]:
        d = sheet[(sheet.lc == lc) & (sheet.verdict != "not checked")]; n = len(d); fp = int((d.verdict == "no water seen (false positive)").sum()); lo, hi = wilson(fp, n)
        rows.append(dict(stratum=f"ALL_{lc}", n_checked=n, confirmed=int((d.verdict == "confirmed water").sum()), false_positive=fp, ambiguous=n - int((d.verdict == "confirmed water").sum()) - fp, fp_rate=fp / n if n else np.nan, fp_ci_low=lo, fp_ci_high=hi))
    out = pd.DataFrame(rows).round(3); out.to_csv(f"{OUT}/validation_summary.csv", index=False); print(out.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["sample", "s2", "naip", "s1", "summarize"]); ap.add_argument("--per-stratum", type=int, default=80); ap.add_argument("--max-pixels", type=int); a = ap.parse_args()
    {"sample": lambda: cmd_sample(a.per_stratum), "s2": lambda: cmd_s2(max_pixels=a.max_pixels), "naip": cmd_naip, "s1": cmd_s1, "summarize": cmd_summarize}[a.cmd]()

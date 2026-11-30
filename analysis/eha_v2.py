"""Emerging hotspot analysis (EHA) of the annual inundation-frequency maps.

Method: Getis-Ord Gi* in a 7 x 7 pixel window for every annual map (county-wide mean and standard deviation),
hot spot z >= 1.96, cold spot z <= -1.96; Mann-Kendall test and Sen's slope on each pixel's annual Gi* z series;
ESRI-style emerging hotspot categories; permanent-water override (Persistent Hot Spot) at mean frequency >= 90 %.

  1. no magnitude threshold on the Sen's-slope change in the main classification (a 2.0 z-unit criterion is kept
     as the sensitivity classification `classification_mag2`);
  2. serial correlation: Mann-Kendall variance (with the tie correction) inflated with the effective-sample-size
     factor of Yue & Wang (2004), computed from the lag-1 autocorrelation of the detrended (Sen's slope removed)
     series and applied when r1 > 0;
  3. multiple testing: not applied in the main classification; Benjamini-Hochberg FDR variants are stored as
     sensitivity classifications only (fdr_gulf, fdr_decision, fdr_county);
  4. Consecutive Hot/Cold Spot: final run of >= 2 significant years with no significant year before that run.

Classifications written per county so tables can be produced for each:
  classification              main analysis: Yue-Wang corrected p < 0.05, no magnitude threshold
  classification_raw          uncorrected Mann-Kendall p < 0.05, no magnitude threshold (same rules otherwise)
  classification_fdr_gulf     sensitivity: main + BH-FDR over all tested pixels Gulf-wide
  classification_fdr_decision sensitivity: main + BH-FDR over decision-relevant pixels
  classification_fdr_county   sensitivity: main + BH-FDR within county
  classification_mag2         sensitivity: main + 2.0 z-unit magnitude criterion

Inputs : <root>/outputs_v2/annual_frequency/<County>_<ST>_annual_freq.zarr  (from annual_frequency_maps.py)
Outputs: <root>/outputs_v2/EHA/<County>_<ST>_eha.zarr,
         <root>/outputs_v2/EHA/eha_areas_by_county.csv, eha_areas_by_state.csv, eha_pixels_by_state.csv, eha_run_info.json
Areas are sums of the true (geodesic) area of each pixel (pixel_area.py).

Usage: python eha_v2.py [--counties ...] [--workers 12]
       input/output folders can be overridden with the environment variables EHA_AF and EHA_OUT;
       years are dropped with EXCLUDE_YEARS (e.g. EXCLUDE_YEARS=2023 for the main run)
"""
import argparse, glob, json, os, time
import numpy as np, pandas as pd, zarr
from scipy.ndimage import uniform_filter
from scipy.stats import norm
from concurrent.futures import ProcessPoolExecutor, as_completed
from pixel_area import area_grid   # geodesic area of every pixel
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))

ROOT = GULF_ROOT
AF = os.environ.get("EHA_AF", f"{ROOT}/outputs_v2/annual_frequency")
OUT = os.environ.get("EHA_OUT", f"{ROOT}/outputs_v2/EHA")
os.makedirs(OUT, exist_ok=True)

Z95 = 1.96
DISTANCE = 3                      # 7 x 7 window
PERMANENT_WATER_PCT = 90.0
ALPHA = 0.05
FDR_Q = 0.05
MAG2 = 2.0
# areas are summed from pixel_area.area_grid(lat, nx) (about 0.046-0.049 km2 per pixel)
EXCLUDE_YEARS = [int(y) for y in os.environ.get("EXCLUDE_YEARS", "").split(",") if y.strip()]   # e.g. "2023" (defective GWP year)
HOT = ["New Hot Spot", "Consecutive Hot Spot", "Intensifying Hot Spot", "Persistent Hot Spot", "Diminishing Hot Spot",
       "Sporadic Hot Spot", "Oscillating Hot Spot", "Historical Hot Spot"]
COLD = [c.replace("Hot", "Cold") for c in HOT]
ALL_CATS = HOT + COLD + ["No Pattern Detected", "No Data", "Outside"]


# ----------------------------------------------------------------------------- Gi*
def gi_star_year(data, mask, distance=DISTANCE):
    """Getis-Ord Gi* z-score of one annual map (window 2 * distance + 1, county-wide mean and standard deviation)."""
    window = int(2 * distance + 1)
    valid = ~np.isnan(data) & mask
    n_valid = int(valid.sum())
    if n_valid == 0:
        return np.full(data.shape, np.nan)
    x_bar = np.nanmean(data[mask]); s = np.nanstd(data[mask])
    if s == 0:
        return np.full(data.shape, np.nan)
    data_filled = np.where(valid, data, 0.0)
    nb = uniform_filter(valid.astype(float), size=window, mode="constant", cval=0) * window ** 2
    local = uniform_filter(data_filled, size=window, mode="constant", cval=0) * window ** 2
    num = local - x_bar * nb
    den = s * np.sqrt(np.maximum((n_valid * nb - nb ** 2) / (n_valid - 1), 1e-10))
    z = np.where(den > 0, num / den, 0.0)
    return np.where(valid, z, np.nan)


# ----------------------------------------------------------------------------- Mann-Kendall (vectorised)
def mk_sen_vectorised(zs, chunk=60000, t=None):
    """zs: (n, N) with complete series in every column; t: (n,) time values (years), default 0..n-1.
    Returns dict of (N,) arrays: S, p_raw, slope (Sen, per unit of t), r1 (lag-1 autocorr of detrended series),
    cf (Yue-Wang factor), p_corr."""
    n, N = zs.shape
    iu, ju = np.triu_indices(n, k=1)
    tt = np.arange(n, dtype=np.float64) if t is None else np.asarray(t, dtype=np.float64)
    dt = (tt[ju] - tt[iu])[:, None]
    var_s = np.empty(N)                                # per-column variance of S with the tie correction
    S = np.empty(N); slope = np.empty(N); r1 = np.empty(N)
    t = (tt - tt[0])[:, None]
    for a in range(0, N, chunk):
        b = min(a + chunk, N); x = zs[:, a:b]
        d = x[ju] - x[iu]
        S[a:b] = np.sign(d).sum(0)
        # tie correction. c[i] = number of values in the column equal to value i; sum_i (c_i - 1)(2 c_i + 5)
        # equals sum over tie groups of t (t - 1)(2 t + 5), so var S = [n(n-1)(2n+5) - sum_g t_g(t_g-1)(2t_g+5)] / 18
        c = (x[:, None, :] == x[None, :, :]).sum(0)
        tie_term = ((c - 1) * (2 * c + 5)).sum(0)
        var_s[a:b] = (n * (n - 1) * (2 * n + 5) - tie_term) / 18.0
        slope[a:b] = np.median(d / dt, axis=0)
        resid = x - slope[a:b][None, :] * t
        resid = resid - resid.mean(0, keepdims=True)
        num = (resid[:-1] * resid[1:]).sum(0); den = (resid ** 2).sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            r1[a:b] = np.where(den > 0, num / den, 0.0)
    r1 = np.clip(r1, -1, 1)
    k = np.arange(1, n, dtype=np.float64)
    # Yue & Wang (2004) effective sample size with AR(1) autocorrelation; only inflate variance (cf >= 1)
    cf = np.ones(N)
    pos = r1 > 0
    if pos.any():
        rk = r1[pos][:, None] ** k[None, :]
        cf[pos] = 1.0 + 2.0 * ((1.0 - k / n)[None, :] * rk).sum(1)
    cf = np.maximum(cf, 1.0)

    def pval(var):
        with np.errstate(invalid="ignore", divide="ignore"):   # var = 0 only for a constant series (S = 0 -> Z = 0, p = 1)
            Z = np.where(S > 0, (S - 1) / np.sqrt(var), np.where(S < 0, (S + 1) / np.sqrt(var), 0.0))
        return 2.0 * (1.0 - norm.cdf(np.abs(Z)))
    return dict(S=S, p_raw=pval(var_s), p_corr=pval(var_s * cf), slope=slope, r1=r1, cf=cf)


# ----------------------------------------------------------------------------- classification (vectorised)
def trailing_run(h):
    """Length of the run of True values ending at the last time step; h (n, Y, X) bool."""
    run = np.zeros(h.shape[1:], np.int32); alive = np.ones(h.shape[1:], bool)
    for k in range(h.shape[0] - 1, -1, -1):
        alive &= h[k]; run += alive
    return run


def classify(hs, cs, mask, nodata, mean_freq, slope, sig, n_years, mag_thr=0.0, fixed_consecutive=True):
    """Emerging hotspot categories (vectorised).
    fixed_consecutive=True applies the Consecutive rule described above (used for every classification written).
    sig: boolean (Y, X) significance of the Gi* trend under the chosen protocol."""
    n_hot = hs.sum(0); n_cold = cs.sum(0)
    pct_hot = n_hot / n_years; pct_cold = n_cold / n_years
    final_hot = hs[-1]; final_cold = cs[-1]
    ever_hot_before = hs[:-1].any(0); ever_cold_before = cs[:-1].any(0)
    consec_hs = trailing_run(hs); consec_cs = trailing_run(cs)
    total = slope * n_years
    inc = sig & (total >= mag_thr); dec = sig & (total <= -mag_thr)
    perm = (mean_freq >= PERMANENT_WATER_PCT) & mask

    cls = np.full(mask.shape, "No Pattern Detected", dtype="<U30")
    done = ~mask.copy(); cls[~mask] = "Outside"
    nd = nodata & ~done; cls[nd] = "No Data"; done |= nd

    def assign(cond, label):
        nonlocal done
        sel = cond & ~done; cls[sel] = label; done = done | sel

    assign(perm & (pct_hot >= 0.9), "Persistent Hot Spot")                       # permanent-water override
    assign(final_hot & ~ever_hot_before, "New Hot Spot")
    hi = pct_hot >= 0.9
    assign(hi & final_hot & inc, "Intensifying Hot Spot")
    assign(hi & final_hot & dec, "Diminishing Hot Spot")
    assign(hi & final_hot, "Persistent Hot Spot")
    assign(hi & ~final_hot, "Historical Hot Spot")
    assign(final_hot & ever_cold_before, "Oscillating Hot Spot")
    if fixed_consecutive:
        assign(final_hot & (consec_hs >= 2) & (n_hot == consec_hs), "Consecutive Hot Spot")
    else:
        assign(final_hot & (consec_hs >= 2) & ~ever_hot_before, "Consecutive Hot Spot")   # alternative rule, not used (fixed_consecutive=True everywhere)
    assign(final_hot & (n_hot >= 1), "Sporadic Hot Spot")
    # cold mirror
    assign(final_cold & ~ever_cold_before, "New Cold Spot")
    ci = pct_cold >= 0.9
    assign(ci & final_cold & dec, "Intensifying Cold Spot")
    assign(ci & final_cold & inc, "Diminishing Cold Spot")
    assign(ci & final_cold, "Persistent Cold Spot")
    assign(ci & ~final_cold, "Historical Cold Spot")
    assign(final_cold & ever_hot_before, "Oscillating Cold Spot")
    if fixed_consecutive:
        assign(final_cold & (consec_cs >= 2) & (n_cold == consec_cs), "Consecutive Cold Spot")
    else:
        assign(final_cold & (consec_cs >= 2) & ~ever_cold_before, "Consecutive Cold Spot")
    assign(final_cold & (n_cold >= 1), "Sporadic Cold Spot")
    return cls


# ----------------------------------------------------------------------------- per-county pass 1
def pass1(cid):
    t0 = time.time()
    g = zarr.open(f"{AF}/{cid}_annual_freq.zarr", "r")
    freq = g["freq"][:].astype(np.float64); years = g["years"][:]
    mask = g["mask"][:].astype(bool); lat, lon = g["lat"][:], g["lon"][:]
    n, ny, nx = freq.shape
    z = np.full((n, ny, nx), np.nan)
    for k in range(n):
        z[k] = gi_star_year(freq[k], mask)
    keep = ~np.isin(years, EXCLUDE_YEARS)
    z = z[keep]; freq = freq[keep]; years = years[keep]; n = int(keep.sum())
    hs = z >= Z95; cs = z <= -Z95
    complete = mask & np.all(np.isfinite(z), axis=0)
    nodata = mask & np.all(np.isnan(z), axis=0)
    partial = mask & ~complete & ~nodata            # should be empty with the rebuilt cubes
    idx = np.where(complete.ravel())[0]
    zs = z.reshape(n, -1)[:, idx]
    mk = mk_sen_vectorised(zs, t=years)
    arrs = {}
    for name in ["S", "p_raw", "p_corr", "slope", "r1", "cf"]:
        a = np.full(ny * nx, np.nan); a[idx] = mk[name]; arrs[name] = a.reshape(ny, nx)
    store = f"{OUT}/{cid}_eha.zarr"
    root = zarr.open_group(zarr.DirectoryStore(store), mode="w")
    comp = zarr.Blosc(cname="zstd", clevel=3)
    root.create_dataset("z_scores", data=z.astype(np.float32), chunks=(1, ny, nx), compressor=comp)
    root.create_dataset("hotspot_history", data=hs, chunks=(1, ny, nx), compressor=comp)
    root.create_dataset("coldspot_history", data=cs, chunks=(1, ny, nx), compressor=comp)
    root.create_dataset("trend_slope", data=arrs["slope"], compressor=comp)
    root.create_dataset("trend_pvalue", data=arrs["p_corr"], compressor=comp)       # corrected p (main)
    root.create_dataset("trend_pvalue_raw", data=arrs["p_raw"], compressor=comp)
    root.create_dataset("mk_S", data=arrs["S"], compressor=comp)
    root.create_dataset("lag1_autocorr", data=arrs["r1"], compressor=comp)
    root.create_dataset("yue_wang_factor", data=arrs["cf"], compressor=comp)
    root.create_dataset("mean_freq", data=np.nanmean(freq, axis=0).astype(np.float32), compressor=comp)
    root.create_dataset("years", data=years); root.create_dataset("lon", data=lon); root.create_dataset("lat", data=lat)
    root.create_dataset("mask", data=mask); root.create_dataset("land", data=complete)
    root.attrs.update(dict(county_id=cid, state=cid.rsplit("_", 1)[1], gi_window=2 * DISTANCE + 1, z_threshold=Z95,
                           permanent_water_pct=PERMANENT_WATER_PCT, mk="Mann-Kendall, Sen's slope, Yue-Wang(2004) AR1 ESS correction",
                           n_complete=int(complete.sum()), n_nodata=int(nodata.sum()), n_partial=int(partial.sum()),
                           excluded_years=EXCLUDE_YEARS, years_used=[int(y) for y in years]))
    pct_hot = hs.sum(0) / n; pct_cold = cs.sum(0) / n
    decision = complete & (((pct_hot >= 0.9) & hs[-1]) | ((pct_cold >= 0.9) & cs[-1]))   # pixels whose label depends on the test
    root.create_dataset("decision_family", data=decision)
    return dict(county=cid, n_mask=int(mask.sum()), n_complete=int(complete.sum()), n_nodata=int(nodata.sum()),
                n_partial=int(partial.sum()), p_corr=arrs["p_corr"][complete], p_raw=arrs["p_raw"][complete],
                p_corr_decision=arrs["p_corr"][decision], seconds=round(time.time() - t0, 1))


def bh_threshold(p, q=FDR_Q):
    p = np.sort(p[np.isfinite(p)]); m = p.size
    ok = np.where(p <= q * np.arange(1, m + 1) / m)[0]
    return float(p[ok.max()]) if ok.size else 0.0, m


# ----------------------------------------------------------------------------- per-county pass 2
def pass2(cid, p_star, p_star_dec):
    g = zarr.open(f"{OUT}/{cid}_eha.zarr", "a")
    hs = g["hotspot_history"][:]; cs = g["coldspot_history"][:]; mask = g["mask"][:].astype(bool)
    z = g["z_scores"][:]; nodata = mask & np.all(np.isnan(z), axis=0)
    slope = g["trend_slope"][:]; p_corr = g["trend_pvalue"][:]; p_raw = g["trend_pvalue_raw"][:]
    mean_freq = g["mean_freq"][:].astype(np.float64); n = hs.shape[0]
    land = g["land"][:].astype(bool)
    p_star_county, _ = bh_threshold(p_corr[land], FDR_Q)
    with np.errstate(invalid="ignore"):
        sig_main = np.isfinite(p_corr) & (p_corr <= p_star)            # Yue-Wang + BH-FDR, Gulf-wide family
        sig_yw = np.isfinite(p_corr) & (p_corr < ALPHA)                 # Yue-Wang only
        sig_fdrc = np.isfinite(p_corr) & (p_corr <= p_star_county)      # Yue-Wang + BH-FDR, county family
        sig_raw = np.isfinite(p_raw) & (p_raw < ALPHA)                  # uncorrected Mann-Kendall
        sig_dec = np.isfinite(p_corr) & (p_corr <= p_star_dec)          # Yue-Wang + BH-FDR, family = decision-relevant pixels Gulf-wide
    sl = np.nan_to_num(slope)
    cls = {"main": classify(hs, cs, mask, nodata, mean_freq, sl, sig_yw, n, 0.0, True),          # main analysis: Yue-Wang corrected p < 0.05
           "raw": classify(hs, cs, mask, nodata, mean_freq, sl, sig_raw, n, 0.0, True),   # differs from main only in the significance flag
           "fdr_gulf": classify(hs, cs, mask, nodata, mean_freq, sl, sig_main, n, 0.0, True),
           "fdr_decision": classify(hs, cs, mask, nodata, mean_freq, sl, sig_dec, n, 0.0, True),
           "fdr_county": classify(hs, cs, mask, nodata, mean_freq, sl, sig_fdrc, n, 0.0, True),
           "mag2": classify(hs, cs, mask, nodata, mean_freq, sl, sig_yw, n, MAG2, True)}
    names = {"main": "classification", "raw": "classification_raw", "fdr_gulf": "classification_fdr_gulf",
             "fdr_decision": "classification_fdr_decision", "fdr_county": "classification_fdr_county", "mag2": "classification_mag2"}
    for proto, arr in cls.items():
        if names[proto] in g: del g[names[proto]]
        g.create_dataset(names[proto], data=arr.astype("U30"))
    if "classification_yw" in g: del g["classification_yw"]
    g.attrs.update(dict(fdr_q=FDR_Q, fdr_p_threshold_gulf=p_star, fdr_p_threshold_county=p_star_county, fdr_p_threshold_decision=p_star_dec, threshold_used=0.0,
                        classification="MAIN: Mann-Kendall with Yue-Wang (2004) serial-correlation correction, p < 0.05, no magnitude threshold, Consecutive rule as defined",
                        classification_raw="uncorrected Mann-Kendall p < 0.05 (tie-corrected variance), no magnitude threshold, Consecutive rule as defined (same rules as main, only the significance flag differs)",
                        classification_fdr_gulf="sensitivity: main + BH-FDR q=0.05 over all tested pixels Gulf-wide",
                        classification_fdr_decision="sensitivity: main + BH-FDR over decision-relevant pixels",
                        classification_fdr_county="sensitivity: main + BH-FDR within county",
                        classification_mag2="sensitivity: main + 2.0 z-unit magnitude criterion"))
    dims = {"z_scores": ["year", "y", "x"], "hotspot_history": ["year", "y", "x"], "coldspot_history": ["year", "y", "x"], "years": ["year"], "lat": ["y"], "lon": ["x"]}
    for k, v in g.arrays():
        if "_ARRAY_DIMENSIONS" not in v.attrs: v.attrs["_ARRAY_DIMENSIONS"] = dims.get(k, ["y", "x"] if v.ndim == 2 else (["year", "y", "x"] if v.ndim == 3 else ["dim0"]))
    rows = []
    A = area_grid(g["lat"][:], hs.shape[2])            # geodesic area of every pixel of this county (km2)
    for proto, arr in cls.items():
        for c in ALL_CATS:
            sel = arr == c
            nn = int(sel.sum())
            rows.append(dict(county=cid, state=cid.rsplit("_", 1)[1], protocol=proto, category=c, n_px=nn, area_km2=float(A[sel].sum())))   # area = sum of pixel areas
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--counties", nargs="*"); ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    cids = a.counties or sorted(os.path.basename(p).replace("_annual_freq.zarr", "") for p in glob.glob(f"{AF}/*_annual_freq.zarr"))
    t0 = time.time(); info = []; pool = []; pool_raw = []; pool_dec = []
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(pass1, c) for c in cids]):
            r = f.result(); pool.append(r.pop("p_corr")); pool_raw.append(r.pop("p_raw")); pool_dec.append(r.pop("p_corr_decision")); info.append(r)
            print(f"[pass1] {r['county']:22s} complete {r['n_complete']:7d} nodata {r['n_nodata']:6d} partial {r['n_partial']:4d} {r['seconds']}s  [{time.time()-t0:.0f}s]", flush=True)
    P = np.concatenate(pool); PR = np.concatenate(pool_raw); p_star, m = bh_threshold(P)
    PD = np.concatenate(pool_dec); p_star_dec, m_dec = bh_threshold(PD)
    print(f"decision-relevant family: {m_dec:,} pixels, p threshold {p_star_dec:.3e}, Yue-Wang p<0.05: {(PD<ALPHA).sum():,}, FDR rejections: {(PD<=p_star_dec).sum():,}", flush=True)
    print(f"BH-FDR q={FDR_Q}: family size {m:,}, p threshold {p_star:.3e}; uncorrected p<0.05: {(PR<ALPHA).sum():,}; "
          f"Yue-Wang p<0.05: {(P<ALPHA).sum():,}; Yue-Wang + FDR rejections: {(P<=p_star).sum():,}", flush=True)
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(pass2, c, p_star, p_star_dec) for c in cids]):
            rows += f.result()
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/eha_areas_by_county.csv", index=False)
    st = df.groupby(["protocol", "category", "state"])["area_km2"].sum().unstack("state").fillna(0)
    stn = df.groupby(["protocol", "category", "state"])["n_px"].sum().unstack("state").fillna(0); stn["Gulf"] = stn.sum(1)
    stn.astype(int).to_csv(f"{OUT}/eha_pixels_by_state.csv")   # pixel counts next to the areas
    st["Gulf"] = st.sum(1); st.round(2).to_csv(f"{OUT}/eha_areas_by_state.csv")
    json.dump(dict(counties=cids, fdr_q=FDR_Q, fdr_p_threshold=p_star, family_size=int(m), uncorrected_rejections=int((PR < ALPHA).sum()),
                   yue_wang_rejections=int((P < ALPHA).sum()), fdr_rejections=int((P <= p_star).sum()),
                   decision_family_size=int(m_dec), fdr_p_threshold_decision=p_star_dec, fdr_decision_rejections=int((PD <= p_star_dec).sum()), run=pd.Timestamp.now().isoformat(), seconds=round(time.time() - t0),
                   county_info=info), open(f"{OUT}/eha_run_info.json", "w"), indent=1)
    changing = [c for c in HOT if c != "Persistent Hot Spot"]
    for proto in ["raw", "main", "fdr_gulf", "fdr_decision", "fdr_county", "mag2"]:
        sub = st.loc[proto]
        print(f"\n[{proto}] changing hot-spot area km2 (excl. Persistent):", sub.loc[changing].sum().round(1).to_dict())
        print(f"[{proto}] New+Intensifying km2:", sub.loc[["New Hot Spot", "Intensifying Hot Spot"]].sum().round(1).to_dict())
    print("DONE", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()

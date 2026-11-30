"""Pixel-level trends in annual inundation frequency (paper Methods, Quantifying the rate of change, and Table 3).

Sen's slope and the Mann-Kendall test (tie-corrected variance) on each pixel's annual frequency series (units: percentage
points per year; years in EXCLUDE_YEARS dropped; baseline = mean 2015-2024), with the Yue & Wang (2004) AR(1)
effective-sample-size variance correction. Benjamini-Hochberg FDR (q = 0.05) flags are computed over the Gulf-wide
family of pixels with a non-degenerate test (inundated in at least one year; never-inundated pixels have S = 0 and
p = 1 by construction and are excluded from the family). Significance in the main analysis = Yue-Wang corrected p < 0.05 (`sig_yw`);
uncorrected and FDR flags are kept for sensitivity.

Outputs: <root>/outputs_v2/pixel_trends/<County>_<ST>_trend.zarr
           slope (pp/yr), p_raw, p_corr, r1, sig_raw, sig_fdr, baseline_2015_2024, baseline_2003_2024, ever_inundated
         pixel_trends_by_state.csv  (source of Table 3, all protocols)
         pixel_trends_by_county.csv
         pixel_trends_by_category.csv (joined with the EHA classification when present)
         pixel_trends_run_info.json
Usage: python pixel_trends_v2.py [--counties ...] [--workers 12]
"""
import argparse, glob, json, os, time
import numpy as np, pandas as pd, zarr
from concurrent.futures import ProcessPoolExecutor, as_completed
from eha_v2 import mk_sen_vectorised, bh_threshold, HOT, COLD, EXCLUDE_YEARS   # Mann-Kendall with tie correction and Yue-Wang factor
from pixel_area import area_grid   # per-pixel geodesic area
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))

ROOT = GULF_ROOT
AF = os.environ.get("EHA_AF", f"{ROOT}/outputs_v2/annual_frequency"); EHA = os.environ.get("EHA_OUT", f"{ROOT}/outputs_v2/EHA")
OUT = os.environ.get("PT_OUT", f"{ROOT}/outputs_v2/pixel_trends"); os.makedirs(OUT, exist_ok=True)
DAYS_PER_PP = 3.65; ALPHA = 0.05; FDR_Q = 0.05
BASE_YEARS = np.arange(2015, 2025)
# areas are sums of pixel_area.area_grid over the selected pixels


def pass1(cid):
    t0 = time.time()
    g = zarr.open(f"{AF}/{cid}_annual_freq.zarr", "r")
    freq = g["freq"][:].astype(np.float64); years = g["years"][:]; mask = g["mask"][:].astype(bool)
    keep = ~np.isin(years, EXCLUDE_YEARS); freq = freq[keep]; years = years[keep]
    n, ny, nx = freq.shape
    complete = mask & np.all(np.isfinite(freq), axis=0)
    idx = np.where(complete.ravel())[0]
    mk = mk_sen_vectorised(freq.reshape(n, -1)[:, idx], t=years)
    arrs = {}
    for name in ["p_raw", "p_corr", "slope", "r1"]:
        a = np.full(ny * nx, np.nan); a[idx] = mk[name]; arrs[name] = a.reshape(ny, nx).astype(np.float32)
    base_recent = np.nanmean(freq[np.isin(years, BASE_YEARS)], axis=0).astype(np.float32)
    base_all = np.nanmean(freq, axis=0).astype(np.float32)
    ever = complete & (np.nanmax(freq, axis=0) > 0)
    root = zarr.open_group(zarr.DirectoryStore(f"{OUT}/{cid}_trend.zarr"), mode="w")
    comp = zarr.Blosc(cname="zstd", clevel=3)
    for name, arr in [("slope", arrs["slope"]), ("p_raw", arrs["p_raw"]), ("p_corr", arrs["p_corr"]), ("r1", arrs["r1"]),
                      ("baseline_2015_2024", base_recent), ("baseline_2003_2024", base_all), ("ever_inundated", ever), ("mask", mask), ("complete", complete)]:
        root.create_dataset(name, data=arr, compressor=comp)
    root.create_dataset("years", data=years); root.create_dataset("lat", data=g["lat"][:]); root.create_dataset("lon", data=g["lon"][:])
    root.attrs.update(dict(county_id=cid, units_slope="percentage points of annual inundation frequency per year",
                           mk="Mann-Kendall + Sen's slope; p_corr = Yue-Wang (2004) AR(1) ESS correction",
                           baseline_years=[int(y) for y in years if y in BASE_YEARS], baseline_midpoint=float(np.mean([y for y in years if y in BASE_YEARS])),
                           excluded_years=EXCLUDE_YEARS, years_used=[int(y) for y in years]))
    return dict(county=cid, p_corr=arrs["p_corr"][ever], p_raw=arrs["p_raw"][ever], seconds=round(time.time() - t0, 1))


def pass2(cid, p_star):
    g = zarr.open(f"{OUT}/{cid}_trend.zarr", "a")
    p_raw = g["p_raw"][:]; p_corr = g["p_corr"][:]; slope = g["slope"][:]; complete = g["complete"][:].astype(bool); ever = g["ever_inundated"][:].astype(bool)
    with np.errstate(invalid="ignore"):
        sig_raw = complete & (p_raw < ALPHA); sig_yw = complete & (p_corr < ALPHA); sig_fdr = complete & (p_corr <= p_star)
    for name, arr in [("sig_yw", sig_yw), ("sig_raw", sig_raw), ("sig_fdr", sig_fdr)]:
        if name in g: del g[name]
        g.create_dataset(name, data=arr)
    g.attrs.update(dict(fdr_q=FDR_Q, fdr_p_threshold=p_star))
    cls = None
    ep = f"{EHA}/{cid}_eha.zarr"
    if os.path.exists(ep):
        ge = zarr.open(ep, "r")
        if "classification" in ge: cls = ge["classification"][:].astype(str)
    st = cid.rsplit("_", 1)[1]
    A = area_grid(g["lat"][:], slope.shape[1])          # km2 of every pixel of this county
    rows = []
    def stats(sel, sig, label, group, value):
        pos = sel & sig & (slope > 0); neg = sel & sig & (slope < 0)
        rows.append(dict(county=cid, state=st, protocol=label, group=group, value=value, n_px=int(sel.sum()),
                         n_ever_inundated=int((sel & ever).sum()),
                         n_pos_slope=int((sel & ever & (slope > 0)).sum()), n_neg_slope=int((sel & ever & (slope < 0)).sum()),
                         n_sig_pos=int(pos.sum()), n_sig_neg=int(neg.sum()),   # pixel counts kept
                         area_sig_pos_km2=float(A[pos].sum()), area_sig_neg_km2=float(A[neg].sum()),   # per-pixel areas
                         area_ever_inundated_km2=float(A[sel & ever].sum()), area_km2=float(A[sel].sum()),
                         median_slope_sig_pos=float(np.median(slope[pos])) if pos.any() else np.nan,
                         median_slope_sig_neg=float(np.median(slope[neg])) if neg.any() else np.nan,
                         median_days_sig_pos=float(np.median(slope[pos]) * DAYS_PER_PP) if pos.any() else np.nan,
                         median_slope_ever=float(np.median(slope[sel & ever])) if (sel & ever).any() else np.nan,
                         q25_slope_ever=float(np.percentile(slope[sel & ever], 25)) if (sel & ever).any() else np.nan,
                         q75_slope_ever=float(np.percentile(slope[sel & ever], 75)) if (sel & ever).any() else np.nan))
    for label, sig in [("yue_wang", sig_yw), ("raw", sig_raw), ("fdr_corrected", sig_fdr)]:
        stats(complete, sig, label, "county", cid)
        if cls is not None:
            for c in HOT + COLD + ["No Pattern Detected"]:
                sel = complete & (cls == c)
                if sel.any(): stats(sel, sig, label, "category", c)
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--counties", nargs="*"); ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    cids = a.counties or sorted(os.path.basename(p).replace("_annual_freq.zarr", "") for p in glob.glob(f"{AF}/*_annual_freq.zarr"))
    t0 = time.time(); pool = []; pool_raw = []
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(pass1, c) for c in cids]):
            r = f.result(); pool.append(r["p_corr"]); pool_raw.append(r["p_raw"]); print(f"[pass1] {r['county']:22s} {r['seconds']}s  [{time.time()-t0:.0f}s]", flush=True)
    P = np.concatenate(pool); PR = np.concatenate(pool_raw); p_star, m = bh_threshold(P, FDR_Q)
    print(f"BH-FDR q={FDR_Q}: family (ever-inundated pixels) {m:,}, p threshold {p_star:.3e}, uncorrected p<0.05 {(PR<ALPHA).sum():,}, "
          f"Yue-Wang p<0.05 {(P<ALPHA).sum():,}, Yue-Wang + FDR rejections {(P<=p_star).sum():,}", flush=True)
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(pass2, c, p_star) for c in cids]):
            rows += f.result()
    df = pd.DataFrame(rows)
    df[df.group == "county"].to_csv(f"{OUT}/pixel_trends_by_county.csv", index=False)
    agg = dict(n_px="sum", n_ever_inundated="sum", n_pos_slope="sum", n_neg_slope="sum", n_sig_pos="sum", n_sig_neg="sum", area_sig_pos_km2="sum", area_sig_neg_km2="sum",
               area_ever_inundated_km2="sum", area_km2="sum")   # counts and per-pixel areas
    by_state = df[df.group == "county"].groupby(["protocol", "state"]).agg(agg)
    # medians among significant pixels need the pixel values: recompute from zarrs per state
    med = []
    for proto, signame in [("yue_wang", "sig_yw"), ("raw", "sig_raw"), ("fdr_corrected", "sig_fdr")]:
        pools = {}
        for cid in cids:
            g = zarr.open(f"{OUT}/{cid}_trend.zarr", "r"); st = cid.rsplit("_", 1)[1]
            s = g["slope"][:]; sig = g[signame][:].astype(bool); ev = g["ever_inundated"][:].astype(bool)
            pools.setdefault(st, []).append(s[sig & (s > 0)]); pools.setdefault("Gulf", []).append(s[sig & (s > 0)])
            pools.setdefault(("neg", st), []).append(s[sig & (s < 0)]); pools.setdefault(("neg", "Gulf"), []).append(s[sig & (s < 0)])
        for st in ["TX", "LA", "MS", "AL", "FL", "Gulf"]:
            v = np.concatenate(pools[st]); vn = np.concatenate(pools[("neg", st)])
            med.append(dict(protocol=proto, state=st, median_increase_days_per_yr=float(np.median(v) * DAYS_PER_PP) if v.size else np.nan,
                            median_decrease_days_per_yr=float(np.median(vn) * DAYS_PER_PP) if vn.size else np.nan))
    gulf = by_state.groupby("protocol").sum(); gulf["state"] = "Gulf"; gulf = gulf.reset_index().set_index(["protocol", "state"])
    by_state = pd.concat([by_state, gulf]).reset_index().merge(pd.DataFrame(med), on=["protocol", "state"], how="left")
    by_state.to_csv(f"{OUT}/pixel_trends_by_state.csv", index=False)
    df[df.group == "category"].groupby(["protocol", "value"]).agg(agg).to_csv(f"{OUT}/pixel_trends_by_category.csv")
    json.dump(dict(fdr_q=FDR_Q, fdr_p_threshold=p_star, family="ever-inundated pixels, Gulf-wide", family_size=int(m), uncorrected_rejections=int((PR < ALPHA).sum()),
                   yue_wang_rejections=int((P < ALPHA).sum()), fdr_rejections=int((P <= p_star).sum()),
                   run=pd.Timestamp.now().isoformat()), open(f"{OUT}/pixel_trends_run_info.json", "w"), indent=1)
    print(by_state.round(2).to_string(index=False)); print("DONE", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()

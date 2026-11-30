"""Sensitivity of pixel trends to the least-observed years (Supplementary Table 3).

Window 2003-2022 (DLR observation layers exist for these years only). For every pixel inundated in at least one year,
the three years with the fewest observed days are dropped and the Yue-Wang-corrected Mann-Kendall test and Sen's slope
are recomputed on the remaining 17 years of the GAP-FILLED frequency, and compared with the same estimator on all 20
years: significant area by state, sign agreement, retention, reversals.
Output: <root>/outputs_v2/sensitivity/low_obs_year_sensitivity.csv
"""
import glob, os, time
import numpy as np, pandas as pd, zarr
from concurrent.futures import ProcessPoolExecutor, as_completed
from scipy.stats import norm
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis"))   # shared modules (eha_v2, pixel_area, ...) are in ../analysis
from pixel_area import area_grid   # per-pixel geodesic area
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))

ROOT = GULF_ROOT
AF = f"{ROOT}/outputs_v2/annual_frequency"; AO = f"{ROOT}/outputs_v2/annual_frequency_obsonly"; PT = f"{ROOT}/outputs_v2/pixel_trends"
OUT = f"{ROOT}/outputs_v2/sensitivity"; os.makedirs(OUT, exist_ok=True)
ALPHA = 0.05; DROP = 3


def mk_drop(x, t):
    """x (n, N) values, t (n, N) time index with NaN where dropped; MK + Sen + Yue-Wang on the kept years per column."""
    n, N = x.shape; keep = np.isfinite(t)
    iu, ju = np.triu_indices(n, k=1)
    xi, xj = x[iu], x[ju]; ti, tj = t[iu], t[ju]
    ok = np.isfinite(ti) & np.isfinite(tj)
    d = np.where(ok, xj - xi, 0.0); S = np.sign(d).sum(0)
    sl = np.where(ok, (xj - xi) / (tj - ti), np.nan); slope = np.nanmedian(sl, axis=0)
    m = keep.sum(0).astype(float)
    # tie correction as in eha_v2.mk_sen_vectorised, counted among the kept years only: sum_i (c_i - 1)(2 c_i + 5) = sum_g t_g (t_g - 1)(2 t_g + 5)
    c = ((x[:, None, :] == x[None, :, :]) & keep[:, None, :] & keep[None, :, :]).sum(0)
    tie_term = np.where(keep, (c - 1) * (2 * c + 5), 0).sum(0)
    var = (m * (m - 1) * (2 * m + 5) - tie_term) / 18.0
    # lag-1 autocorrelation of detrended series over kept years (consecutive kept entries)
    resid = np.where(keep, x - slope[None, :] * np.nan_to_num(t), np.nan)
    resid = resid - np.nanmean(resid, 0, keepdims=True)
    r0 = resid[:-1]; r1 = resid[1:]; both = np.isfinite(r0) & np.isfinite(r1)
    num = np.nansum(np.where(both, r0 * r1, 0.0), 0); den = np.nansum(np.where(keep, resid ** 2, 0.0), 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = np.clip(np.where(den > 0, num / den, 0.0), -1, 1)
    cf = np.ones(N); pos = rho > 0
    k = np.arange(1, n, dtype=float)
    if pos.any():
        rk = rho[pos][:, None] ** k[None, :]; mm = m[pos][:, None]
        cf[pos] = 1.0 + 2.0 * (np.clip(1.0 - k[None, :] / mm, 0, None) * rk).sum(1)
    cf = np.maximum(cf, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):   # var = 0 only for constant series (S = 0)
        Z = np.where(S > 0, (S - 1) / np.sqrt(var * cf), np.where(S < 0, (S + 1) / np.sqrt(var * cf), 0.0))
    return slope, 2 * (1 - norm.cdf(np.abs(Z)))


def one(cid):
    st = cid.rsplit("_", 1)[1]
    g = zarr.open(f"{AF}/{cid}_annual_freq.zarr", "r"); freq_all = g["freq"][:].astype(np.float64); years = g["years"][:]
    ao = zarr.open(f"{AO}/{cid}_annual_freq.zarr", "r"); nobs_all = ao["n_obs"][:].astype(np.float64); noinfo = ao["never_water"][:].astype(bool)
    keep = years <= 2022                                     # observation layers exist for 2003-2022 only
    freq = freq_all[keep]; nobs = nobs_all[keep]; n = freq.shape[0]
    mask = g["mask"][:].astype(bool); land = g["land"][:].astype(bool)
    A = area_grid(g["lat"][:], mask.shape[1])          # km2 of every pixel of this county
    ever = land & ~noinfo & np.all(np.isfinite(freq), axis=0) & (np.nanmax(freq, axis=0) > 0)
    idx = np.where(ever.ravel())[0]; x = freq.reshape(n, -1)[:, idx]; no = nobs.reshape(n, -1)[:, idx]
    t_full = np.tile(np.arange(n, dtype=float)[:, None], (1, idx.size))
    slope_f, p_f = mk_drop(x, t_full)                        # reference: all 20 years, same estimator
    slope_full = np.full(freq.shape[1] * freq.shape[2], np.nan); pf = np.full_like(slope_full, np.nan); slope_full[idx] = slope_f; pf[idx] = p_f
    slope_full = slope_full.reshape(ever.shape); pf = pf.reshape(ever.shape); sig = ever & (pf < ALPHA)
    order = np.argsort(no, axis=0)[:DROP]                    # years with fewest observed days, per pixel
    t = t_full.copy(); np.put_along_axis(t, order, np.nan, axis=0)
    slope, p = mk_drop(x, t)
    sl = np.full(freq.shape[1] * freq.shape[2], np.nan); pp = np.full_like(sl, np.nan); sl[idx] = slope; pp[idx] = p
    sl = sl.reshape(ever.shape); pp = pp.reshape(ever.shape)
    s2 = ever & (pp < ALPHA); up2 = s2 & (sl > 0); dn2 = s2 & (sl < 0); up1 = sig & (slope_full > 0); dn1 = sig & (slope_full < 0)
    return dict(county=cid, state=st, n_ever=int(ever.sum()), area_sig_up_full=float(A[up1].sum()), area_sig_down_full=float(A[dn1].sum()),   # per-pixel areas
                area_sig_up_drop3=float(A[up2].sum()), area_sig_down_drop3=float(A[dn2].sum()), n_sig_up_full=int(up1.sum()), n_sig_down_full=int(dn1.sum()),
                full_up_kept=int((up1 & up2).sum()), full_up_reversed=int((up1 & dn2).sum()), full_down_kept=int((dn1 & dn2).sum()), full_down_reversed=int((dn1 & up2).sum()),
                sign_agreement_ever=float((np.sign(sl[ever]) == np.sign(slope_full[ever])).mean()))


if __name__ == "__main__":
    t0 = time.time(); cids = sorted(os.path.basename(p).replace("_annual_freq.zarr", "") for p in glob.glob(f"{AO}/*_annual_freq.zarr")); rows = []
    with ProcessPoolExecutor(12) as ex:
        for f in as_completed([ex.submit(one, c) for c in cids]): rows.append(f.result())
    df = pd.DataFrame(rows); df.to_csv(f"{OUT}/low_obs_year_sensitivity_by_county.csv", index=False)
    g = df.groupby("state").sum(numeric_only=True); g.loc["Gulf"] = g.sum()
    g["kept_up_share"] = g.full_up_kept / g.n_sig_up_full; g["kept_down_share"] = g.full_down_kept / g.n_sig_down_full   # from pixel counts
    g = g.drop(columns=["n_sig_up_full", "n_sig_down_full"]); g.round(3).to_csv(f"{OUT}/low_obs_year_sensitivity.csv"); print(g.round(3).to_string()); print("DONE", round(time.time() - t0), "s")

"""Start-year and end-year sensitivity (Supplementary Tables 13 and 14) of (a) the pixel-level frequency trends and
(b) the emerging-hotspot classification, under the main analysis (Yue-Wang corrected Mann-Kendall, p < 0.05).

Windows: 2003-2024 (full), 2005-2024, 2008-2024, 2010-2024, 2003-2022.
(a) per state: significantly increasing / decreasing area, share of ever-inundated pixels with positive slope,
    and, for pixels significant in the full record, how many stay significant with the same sign or reverse.
(b) per state: New + Intensifying and Diminishing areas when the Gi* z series (saved per year) is restricted
    to the window and the classification is re-run (final year = last year of the window).
Outputs: <root>/outputs_v2/sensitivity/trend_window_sensitivity_pixels.csv, eha_window_sensitivity.csv
"""
import glob, os, time
import numpy as np, pandas as pd, zarr
from concurrent.futures import ProcessPoolExecutor, as_completed
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis"))   # shared modules (eha_v2, pixel_area, ...) are in ../analysis
from eha_v2 import mk_sen_vectorised, classify, HOT, EXCLUDE_YEARS   # tie-corrected Mann-Kendall
from pixel_area import area_grid   # per-pixel geodesic area
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))

ROOT = GULF_ROOT
AF = f"{ROOT}/outputs_v2/annual_frequency"; EHA = f"{ROOT}/outputs_v2/EHA"; PT = f"{ROOT}/outputs_v2/pixel_trends"
OUT = f"{ROOT}/outputs_v2/sensitivity"; os.makedirs(OUT, exist_ok=True)
WINDOWS = [(2003, 2024), (2005, 2024), (2008, 2024), (2010, 2024), (2003, 2022)]
ALPHA = 0.05


def one(cid):
    st = cid.rsplit("_", 1)[1]
    g = zarr.open(f"{AF}/{cid}_annual_freq.zarr", "r"); freq = g["freq"][:].astype(np.float64); years = g["years"][:]
    mask = g["mask"][:].astype(bool); n, ny, nx = freq.shape
    A = area_grid(g["lat"][:], nx)                       # km2 of every pixel of this county
    gt = zarr.open(f"{PT}/{cid}_trend.zarr", "r"); ever = gt["ever_inundated"][:].astype(bool); complete = gt["complete"][:].astype(bool)
    full_sig = gt["sig_yw"][:].astype(bool); full_slope = gt["slope"][:]
    ge = zarr.open(f"{EHA}/{cid}_eha.zarr", "r"); z = ge["z_scores"][:].astype(np.float64); mean_freq = ge["mean_freq"][:].astype(np.float64); zyears = ge["years"][:]
    rows_px, rows_eha = [], []
    idx = np.where(ever.ravel())[0]
    for (y0, y1) in WINDOWS:
        w = (years >= y0) & (years <= y1) & ~np.isin(years, EXCLUDE_YEARS)
        # (a) pixel trends on ever-inundated pixels
        mk = mk_sen_vectorised(freq[w].reshape(w.sum(), -1)[:, idx], t=years[w])
        slope = np.full(ny * nx, np.nan); p = np.full(ny * nx, np.nan)
        slope[idx] = mk["slope"]; p[idx] = mk["p_corr"]; slope = slope.reshape(ny, nx); p = p.reshape(ny, nx)
        sig = ever & (p < ALPHA); up = sig & (slope > 0); dn = sig & (slope < 0)
        fs_up = full_sig & (full_slope > 0); fs_dn = full_sig & (full_slope < 0)
        rows_px.append(dict(county=cid, state=st, window=f"{y0}-{y1}", n_ever=int(ever.sum()),
                            n_pos_slope=int((ever & (slope > 0)).sum()), n_neg_slope=int((ever & (slope < 0)).sum()),
                            n_sig_up=int(up.sum()), n_sig_down=int(dn.sum()), area_sig_up_km2=float(A[up].sum()), area_sig_down_km2=float(A[dn].sum()),   # per-pixel areas
                            full_sig_up_n=int(fs_up.sum()), full_sig_up_kept=int((fs_up & up).sum()), full_sig_up_reversed=int((fs_up & dn).sum()),
                            full_sig_down_n=int(fs_dn.sum()), full_sig_down_kept=int((fs_dn & dn).sum()), full_sig_down_reversed=int((fs_dn & up).sum())))
        # (b) EHA classification on the window
        wz = (zyears >= y0) & (zyears <= y1)
        zw = z[wz]; hs = zw >= 1.96; cs = zw <= -1.96; nw = int(wz.sum())
        comp = mask & np.all(np.isfinite(zw), axis=0); nodata = mask & ~comp
        idz = np.where(comp.ravel())[0]; mkz = mk_sen_vectorised(zw.reshape(nw, -1)[:, idz], t=zyears[wz])
        sl = np.zeros(ny * nx); pz = np.full(ny * nx, np.nan); sl[idz] = mkz["slope"]; pz[idz] = mkz["p_corr"]
        sl = sl.reshape(ny, nx); pz = pz.reshape(ny, nx)
        with np.errstate(invalid="ignore"):
            sigz = np.isfinite(pz) & (pz < ALPHA)
        cls = classify(hs, cs, mask, nodata, mean_freq, sl, sigz, nw, 0.0, True)
        r = dict(county=cid, state=st, window=f"{y0}-{y1}")
        for c in HOT: r[c] = float(A[cls == c].sum())   # per-pixel areas
        rows_eha.append(r)
    return rows_px, rows_eha


if __name__ == "__main__":
    t0 = time.time(); cids = sorted(os.path.basename(p).replace("_annual_freq.zarr", "") for p in glob.glob(f"{AF}/*_annual_freq.zarr"))
    px, eha = [], []
    with ProcessPoolExecutor(12) as ex:
        for f in as_completed([ex.submit(one, c) for c in cids]):
            a, b = f.result(); px += a; eha += b
    px = pd.DataFrame(px); eha = pd.DataFrame(eha)
    px.to_csv(f"{OUT}/trend_window_sensitivity_pixels_by_county.csv", index=False); eha.to_csv(f"{OUT}/eha_window_sensitivity_by_county.csv", index=False)
    g = px.groupby(["window", "state"]).sum(numeric_only=True)
    g["share_pos_slope"] = g.n_pos_slope / (g.n_pos_slope + g.n_neg_slope)
    g["kept_up_share"] = g.full_sig_up_kept / g.full_sig_up_n; g["kept_down_share"] = g.full_sig_down_kept / g.full_sig_down_n
    gulf = px.groupby("window").sum(numeric_only=True); gulf["state"] = "Gulf"; gulf = gulf.reset_index().set_index(["window", "state"])
    gulf["share_pos_slope"] = gulf.n_pos_slope / (gulf.n_pos_slope + gulf.n_neg_slope); gulf["kept_up_share"] = gulf.full_sig_up_kept / gulf.full_sig_up_n; gulf["kept_down_share"] = gulf.full_sig_down_kept / gulf.full_sig_down_n
    g = pd.concat([g, gulf]).round(3); g.drop(columns=["n_sig_up", "n_sig_down"]).to_csv(f"{OUT}/trend_window_sensitivity_pixels.csv")   # counts stay in the by-county file)
    cols = ["area_sig_up_km2", "area_sig_down_km2", "share_pos_slope", "kept_up_share", "kept_down_share", "full_sig_up_reversed", "full_sig_down_reversed"]
    print(g[cols].to_string())
    e = eha.groupby(["window", "state"])[HOT].sum(); e["New+Intensifying"] = e["New Hot Spot"] + e["Intensifying Hot Spot"]
    eg = eha.groupby("window")[HOT].sum(); eg["New+Intensifying"] = eg["New Hot Spot"] + eg["Intensifying Hot Spot"]; eg["state"] = "Gulf"
    e = pd.concat([e, eg.reset_index().set_index(["window", "state"])]).round(1); e.to_csv(f"{OUT}/eha_window_sensitivity.csv")
    print(e[["New+Intensifying", "Intensifying Hot Spot", "Diminishing Hot Spot"]].to_string()); print("DONE", round(time.time() - t0), "s")

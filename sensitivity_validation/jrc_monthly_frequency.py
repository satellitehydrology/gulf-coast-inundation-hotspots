"""JRC Global Surface Water MONTHLY history (v1.4, 2003-2021, 30 m; values 0 no data, 1 not water, 2 water) aggregated to the
GWP 250 m grid as a yearly inundation frequency comparable with ours: for every pixel and year, the share of observed
cell-months that are water (all 30 m cells inside the pixel, all 12 months). Then the serial-correlation-corrected Mann-Kendall
test and Sen's slope on the 19 yearly values, compared with the GWP pixel trends (main protocol) and with GWP restricted to
2003-2021 on the same pixels: sign agreement, net balance per state, regional yearly series.
Outputs: outputs_v2/sensitivity/jrc_monthly/<county>_jrc_monthly.zarr, jrc_monthly_vs_gwp_by_state.csv, jrc_monthly_net_balance_by_state.csv,
         jrc_monthly_regional_series.csv, jrc_monthly_vs_categories_by_state.csv"""
import glob, os, sys, time, numpy as np, pandas as pd, zarr, rasterio, rasterio.windows
from concurrent.futures import ProcessPoolExecutor, as_completed
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis")); from eha_v2 import mk_sen_vectorised   # tie-corrected Mann-Kendall
from pixel_area import area_grid   # per-pixel geodesic area
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))
R = GULF_ROOT; O = f"{R}/outputs_v2"; EHA = f"{O}/EHA"; PT = f"{O}/pixel_trends"; AF = f"{O}/annual_frequency"; L = f"{R}/data/jrc_monthly"; OUT = f"{O}/sensitivity/jrc_monthly"; os.makedirs(OUT, exist_ok=True)
YEARS = list(range(2003, 2022)); RES = 0.0020833333333333333; MIN_OBS = 100
HOT = ["New Hot Spot", "Consecutive Hot Spot", "Intensifying Hot Spot", "Persistent Hot Spot", "Diminishing Hot Spot", "Sporadic Hot Spot", "Oscillating Hot Spot", "Historical Hot Spot"]


def tiles_for(left, bottom, right, top):
    out = set()
    for lon in (left + 1e-6, right - 1e-6):
        for lat in (bottom + 1e-6, top - 1e-6): out.add((160000 if lat >= 30 else 200000, 320000 if lon < -90 else 360000))
    return sorted(out)


def one(cid):
    t0 = time.time(); g = zarr.open(f"{EHA}/{cid}_eha.zarr", "r"); lat, lon = g["lat"][:], g["lon"][:]; mask = g["mask"][:].astype(bool); ny, nx = mask.shape
    top = lat[0] + RES / 2; left = lon[0] - RES / 2; bottom = lat[-1] - RES / 2; right = lon[-1] + RES / 2; tiles = tiles_for(left, bottom, right, top)
    freq = np.full((len(YEARS), ny, nx), np.nan, np.float32); nobs = np.zeros((len(YEARS), ny, nx), np.int32)
    for k, yr in enumerate(YEARS):
        cnt_obs = np.zeros(ny * nx, np.int64); cnt_w = np.zeros(ny * nx, np.int64)
        for mo in range(1, 13):
            for (row, col) in tiles:
                fn = f"{L}/{yr}_{mo:02d}-{row:010d}-{col:010d}.tif"
                if not os.path.exists(fn): continue
                with rasterio.open(fn) as src:
                    b = (max(left, src.bounds.left), max(bottom, src.bounds.bottom), min(right, src.bounds.right), min(top, src.bounds.top))
                    if b[0] >= b[2] or b[1] >= b[3]: continue
                    win = rasterio.windows.from_bounds(*b, src.transform); a = src.read(1, window=win); tr = src.window_transform(win)
                h, w = a.shape; cx = tr.c + (np.arange(w) + 0.5) * tr.a; cy = tr.f + (np.arange(h) + 0.5) * tr.e
                cc = np.floor((cx - left) / RES).astype(int); rr = np.floor((top - cy) / RES).astype(int); okc = (cc >= 0) & (cc < nx); okr = (rr >= 0) & (rr < ny)
                RR, CC = np.meshgrid(rr[okr], cc[okc], indexing="ij"); v = a[np.ix_(okr, okc)]; pix = (RR * nx + CC).ravel(); vv = v.ravel()
                cnt_obs += np.bincount(pix[vv >= 1], minlength=ny * nx); cnt_w += np.bincount(pix[vv == 2], minlength=ny * nx)
        freq[k] = np.where(cnt_obs >= MIN_OBS, cnt_w / np.maximum(cnt_obs, 1), np.nan).reshape(ny, nx); nobs[k] = cnt_obs.reshape(ny, nx)
    z = zarr.open_group(zarr.DirectoryStore(f"{OUT}/{cid}_jrc_monthly.zarr"), mode="w"); comp = zarr.Blosc(cname="zstd", clevel=3)
    d = z.create_dataset("freq", data=freq, chunks=(1, ny, nx), compressor=comp); d.attrs["_ARRAY_DIMENSIONS"] = ["year", "y", "x"]
    d = z.create_dataset("n_obs_cellmonths", data=nobs, chunks=(1, ny, nx), compressor=comp); d.attrs["_ARRAY_DIMENSIONS"] = ["year", "y", "x"]
    z.create_dataset("years", data=np.array(YEARS)).attrs["_ARRAY_DIMENSIONS"] = ["year"]; z.create_dataset("lat", data=lat).attrs["_ARRAY_DIMENSIONS"] = ["y"]; z.create_dataset("lon", data=lon).attrs["_ARRAY_DIMENSIONS"] = ["x"]
    complete = mask & np.all(np.isfinite(freq), axis=0) & (np.nanmax(freq, axis=0) > 0); idx = np.where(complete.ravel())[0]
    jslope = np.full(ny * nx, np.nan); jp = np.full(ny * nx, np.nan)
    if len(idx):
        mk = mk_sen_vectorised(freq.reshape(len(YEARS), -1)[:, idx].astype(np.float64), t=np.array(YEARS, float)); jslope[idx] = mk["slope"]; jp[idx] = mk["p_corr"]
    jslope = jslope.reshape(ny, nx); jp = jp.reshape(ny, nx); z.create_dataset("jrc_slope", data=jslope.astype(np.float32)); z.create_dataset("jrc_p_corr", data=jp.astype(np.float32))
    # GWP on the same pixels: main (2003-2024 without 2023) and restricted to 2003-2021
    pt = zarr.open(f"{PT}/{cid}_trend.zarr", "r"); gslope = pt["slope"][:]; gsig = pt["sig_yw"][:].astype(bool); ever = pt["ever_inundated"][:].astype(bool); cls = g["classification"][:].astype(str); st = cid.rsplit("_", 1)[1]
    af = zarr.open(f"{AF}/{cid}_annual_freq.zarr", "r"); gf = af["freq"][:]; fy = af["years"][:]; sel = np.isin(fy, YEARS)
    g21s = np.zeros(ny * nx); g21p = np.ones(ny * nx)
    if len(idx):
        mk2 = mk_sen_vectorised(gf[sel].reshape(sel.sum(), -1)[:, idx].astype(np.float64), t=fy[sel].astype(float)); g21s[idx] = mk2["slope"]; g21p[idx] = mk2["p_corr"]
    g21s = g21s.reshape(ny, nx); g21p = g21p.reshape(ny, nx); jsig = complete & (jp < 0.05); rows = []
    def rec(sel_, group, value):
        n = int(sel_.sum())
        if n == 0: return
        js = jslope[sel_]; gs = gslope[sel_]; both = (js != 0) & (gs != 0) & np.isfinite(js)
        rows.append(dict(county=cid, state=st, group=group, value=value, n_px=n, n_jrc_pos=int((js > 0).sum()), n_jrc_neg=int((js < 0).sum()), n_jrc_sig_pos=int((jsig[sel_] & (js > 0)).sum()), n_jrc_sig_neg=int((jsig[sel_] & (js < 0)).sum()),
                         n_same_sign=int(((js > 0) == (gs > 0))[both].sum()), n_both_nonzero=int(both.sum()), n_gwp_pos=int((gs > 0).sum()), n_gwp_neg=int((gs < 0).sum())))
    rec(complete & ever, "all", "ever_inundated_both"); rec(complete & gsig & (gslope > 0), "gwp_trend", "sig_increase"); rec(complete & gsig & (gslope < 0), "gwp_trend", "sig_decrease")
    rec(complete & jsig & (jslope > 0), "jrc_trend", "jrc_sig_increase"); rec(complete & jsig & (jslope < 0), "jrc_trend", "jrc_sig_decrease")
    for c in HOT: rec(complete & (cls == c), "category", c)
    bal = []; A = area_grid(lat, nx)                    # km2 of every pixel of this county
    for record, s_, p_, sg in [("JRC monthly 2003-2021", jslope, jp, None), ("GWP 2003-2021 same pixels", g21s, g21p, None), ("GWP main 2003-2024 same pixels", gslope, None, gsig)]:
        sig = (p_ < 0.05) if p_ is not None else sg
        bal.append(dict(county=cid, state=st, record=record, n_px=int(complete.sum()), sig_up_km2=float(A[complete & sig & (s_ > 0)].sum()), sig_dn_km2=float(A[complete & sig & (s_ < 0)].sum()), pos_km2=float(A[complete & (s_ > 0)].sum()), neg_km2=float(A[complete & (s_ < 0)].sum()),   # per-pixel areas
                        n_sig_up=int((complete & sig & (s_ > 0)).sum()), n_sig_dn=int((complete & sig & (s_ < 0)).sum())))
    m = np.where(complete[None], freq, np.nan).reshape(len(YEARS), -1); gm = np.where(complete[None], gf, np.nan).reshape(len(fy), -1)
    ser = [dict(county=cid, state=st, record="jrc_monthly", year=int(y), value=float(np.nanmean(m[k])) if complete.any() else np.nan, n=int(complete.sum())) for k, y in enumerate(YEARS)] + \
          [dict(county=cid, state=st, record="gwp", year=int(y), value=float(np.nanmean(gm[k])) if complete.any() else np.nan, n=int(complete.sum())) for k, y in enumerate(fy)]
    print(f"{cid:22s} {time.time()-t0:.0f}s complete {int(complete.sum())}", flush=True); return rows, bal, ser


if __name__ == "__main__":
    with rasterio.open(f"{L}/2010_06-0000200000-0000320000.tif") as src:
        a = src.read(1, window=rasterio.windows.from_bounds(-91.0, 29.2, -90.6, 29.5, src.transform)); print("value check (Terrebonne window, 2010-06):", dict(zip(*np.unique(a, return_counts=True))), flush=True)
    cids = sorted(os.path.basename(p).replace("_eha.zarr", "") for p in glob.glob(f"{EHA}/*_eha.zarr")); rows = []; bal = []; ser = []; t0 = time.time()
    with ProcessPoolExecutor(12) as ex:
        for f in as_completed([ex.submit(one, c) for c in cids]): r, b, s = f.result(); rows += r; bal += b; ser += s
    df = pd.DataFrame(rows); df.to_csv(f"{OUT}/jrc_monthly_vs_gwp_by_county.csv", index=False)
    agg = {c: "sum" for c in ["n_px", "n_jrc_pos", "n_jrc_neg", "n_jrc_sig_pos", "n_jrc_sig_neg", "n_same_sign", "n_both_nonzero", "n_gwp_pos", "n_gwp_neg"]}
    for grp, name in [("gwp_trend", "jrc_monthly_vs_gwp_by_state.csv"), ("jrc_trend", "gwp_vs_jrc_monthly_by_state.csv"), ("category", "jrc_monthly_vs_categories_by_state.csv"), ("all", "jrc_monthly_all_pixels_by_state.csv")]:
        d = df[df.group == grp]; g = d.groupby(["value", "state"]).agg(agg); gg = d.groupby("value").agg(agg); gg["state"] = "Gulf"; g = pd.concat([g, gg.reset_index().set_index(["value", "state"])])
        g["share_jrc_pos"] = g.n_jrc_pos / g.n_px; g["share_jrc_neg"] = g.n_jrc_neg / g.n_px; g["share_same_sign"] = g.n_same_sign / g.n_both_nonzero; g["share_gwp_pos"] = g.n_gwp_pos / g.n_px; g = g.round(3); g.to_csv(f"{OUT}/{name}"); print(f"\n{name}"); print(g[["n_px", "share_jrc_pos", "share_jrc_neg", "share_same_sign", "share_gwp_pos"]].to_string())
    b = pd.DataFrame(bal); b.to_csv(f"{OUT}/jrc_monthly_net_balance_by_county.csv", index=False)   # county rows with pixel counts
    ba = b.groupby(["record", "state"])[["n_px", "sig_up_km2", "sig_dn_km2", "pos_km2", "neg_km2"]].sum(); bg = b.groupby("record")[["n_px", "sig_up_km2", "sig_dn_km2", "pos_km2", "neg_km2"]].sum(); bg["state"] = "Gulf"; ba = pd.concat([ba, bg.reset_index().set_index(["record", "state"])]).round(1)
    ba.to_csv(f"{OUT}/jrc_monthly_net_balance_by_state.csv"); print("\nnet balance (km2):"); print(ba.to_string())
    s = pd.DataFrame(ser); w = s.groupby(["record", "state", "year"]).apply(lambda x: np.average(x.value.dropna(), weights=x.n[x.value.notna()]) if x.value.notna().any() else np.nan).rename("value").reset_index(); w.to_csv(f"{OUT}/jrc_monthly_regional_series.csv", index=False)
    print("\nregional series (TX, LA, FL):"); print(w[w.state.isin(["TX", "LA", "FL"])].pivot_table(index="year", columns=["record", "state"], values="value").round(3).to_string()); print("DONE", round(time.time() - t0), "s")

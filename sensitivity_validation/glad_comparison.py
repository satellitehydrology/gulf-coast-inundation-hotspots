"""Independent Landsat check of the trend directions (Supplementary Table 17): GLAD global surface water dynamics
1999-2021 (Pickens et al., 2020, RSE 243:111792; class99_21.tif, 30 m, public GCS bucket earthenginepartners-hansen/water).
Classes: 1 land, 2 permanent water, 3 water gain, 4 water loss, 5 dry period, 6 wet period, 7 stable seasonal,
8 high-frequency change, 10 probable permanent land, 11 probable permanent water, 12 sparse data, 255 no data.

For every 250 m pixel: share of 30 m cells in each GLAD class. Then, by state, for our pixels with significant
increasing / decreasing frequency trends (main protocol) and for the hotspot categories: mean GLAD gain and loss
shares and the share of pixels where GLAD gain exceeds loss. Also the reverse view: among pixels where GLAD shows
gain (or loss) in at least 20 percent of cells, the sign balance of our Sen's slopes.
Outputs: <root>/outputs_v2/sensitivity/glad/glad_class_shares_<county>.npz, glad_vs_trends_by_state.csv, glad_vs_categories_by_state.csv
"""
import glob, os, time, numpy as np, pandas as pd, zarr, rasterio, rasterio.windows
from concurrent.futures import ProcessPoolExecutor, as_completed
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))
os.environ["GDAL_DISABLE_READDIR_ON_OPEN"] = "EMPTY_DIR"
R = GULF_ROOT; O = f"{R}/outputs_v2"; EHA = f"{O}/EHA"; PT = f"{O}/pixel_trends"; OUT = f"{O}/sensitivity/glad"; os.makedirs(OUT, exist_ok=True)
BASE = "https://storage.googleapis.com/earthenginepartners-hansen/water"; RES = 0.0020833333333333333; CLASSES = [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12]
HOT = ["New Hot Spot", "Consecutive Hot Spot", "Intensifying Hot Spot", "Persistent Hot Spot", "Diminishing Hot Spot", "Sporadic Hot Spot", "Oscillating Hot Spot", "Historical Hot Spot"]


def tile_name(lon, lat):
    lat0 = 30 if lat < 30 else 40; lon0 = 100 if lon < -90 else 90
    return f"{lat0}N_{lon0:03d}W"


def one(cid):
    t0 = time.time(); g = zarr.open(f"{EHA}/{cid}_eha.zarr", "r"); lat, lon = g["lat"][:], g["lon"][:]; mask = g["mask"][:].astype(bool); ny, nx = mask.shape
    top = lat[0] + RES / 2; left = lon[0] - RES / 2; bottom = lat[-1] - RES / 2; right = lon[-1] + RES / 2
    cache = f"{OUT}/glad_class_shares_{cid}.npz"; tiles = {"cached npz"}   # reuse cached GLAD class shares if present; fetch only if missing
    if os.path.exists(cache):
        zc = np.load(cache); shares = zc["shares"]; assert [int(c) for c in zc["classes"]] == CLASSES and shares.shape[:2] == (ny, nx)
    else:
        counts = np.zeros((ny * nx, len(CLASSES)), np.int32); tot = np.zeros(ny * nx, np.int32)
        tiles = {tile_name(x, y) for x in (left + 1e-6, right - 1e-6) for y in (bottom + 1e-6, top - 1e-6)}
        for tn in tiles:
            with rasterio.open(f"/vsicurl/{BASE}/{tn}/class99_21.tif") as src:
                b = (max(left, src.bounds.left), max(bottom, src.bounds.bottom), min(right, src.bounds.right), min(top, src.bounds.top))
                if b[0] >= b[2] or b[1] >= b[3]: continue
                win = rasterio.windows.from_bounds(*b, src.transform); a = src.read(1, window=win); tr = src.window_transform(win)
            h, w = a.shape; cx = tr.c + (np.arange(w) + 0.5) * tr.a; cy = tr.f + (np.arange(h) + 0.5) * tr.e
            col = np.floor((cx - left) / RES).astype(int); row = np.floor((top - cy) / RES).astype(int); okc = (col >= 0) & (col < nx); okr = (row >= 0) & (row < ny)
            rr, cc = np.meshgrid(row[okr], col[okc], indexing="ij"); v = a[np.ix_(okr, okc)]; pix = (rr * nx + cc).ravel(); vv = v.ravel()
            valid = vv != 255; tot += np.bincount(pix[valid], minlength=ny * nx)
            for k, c in enumerate(CLASSES): counts[:, k] += np.bincount(pix[vv == c], minlength=ny * nx)
        shares = np.where(tot[:, None] > 0, counts / np.maximum(tot[:, None], 1), np.nan).reshape(ny, nx, len(CLASSES)).astype(np.float32)
        np.savez_compressed(f"{OUT}/glad_class_shares_{cid}.npz", shares=shares, classes=np.array(CLASSES), n_cells=tot.reshape(ny, nx))
    gt = zarr.open(f"{PT}/{cid}_trend.zarr", "r"); slope = gt["slope"][:]; sig = gt["sig_yw"][:].astype(bool); ever = gt["ever_inundated"][:].astype(bool); cls = g["classification"][:].astype(str)
    gain = shares[:, :, CLASSES.index(3)]; loss = shares[:, :, CLASSES.index(4)]; st = cid.rsplit("_", 1)[1]
    rows = []
    def rec(sel, group, value):
        n = int(sel.sum())
        if n == 0: return
        gn, ls = gain[sel], loss[sel]; ok = np.isfinite(gn) & np.isfinite(ls); sl_ = slope[sel]
        r = dict(county=cid, state=st, group=group, value=value, n_px=n, mean_gain_share=float(np.nanmean(gn)), mean_loss_share=float(np.nanmean(ls)),
                 n_gain_gt_loss=int((gn[ok] > ls[ok]).sum()), n_loss_gt_gain=int((ls[ok] > gn[ok]).sum()), n_neither=int(((gn[ok] == 0) & (ls[ok] == 0)).sum()),
                 n_equal_nonzero=int(((gn[ok] == ls[ok]) & (gn[ok] > 0)).sum()), n_no_glad_data=int((~ok).sum()),   # equal non-zero gain and loss; no valid GLAD cells
                 sum_pos_slope=int((sl_ > 0).sum()), sum_neg_slope=int((sl_ < 0).sum()), n_zero_slope=int((sl_ == 0).sum()), n_no_slope=int((~np.isfinite(sl_)).sum()))   # zero slope; no slope
        # every row must sum to its pixel total, in both the GLAD columns and the slope columns
        assert r["n_gain_gt_loss"] + r["n_loss_gt_gain"] + r["n_neither"] + r["n_equal_nonzero"] + r["n_no_glad_data"] == n, r
        assert r["sum_pos_slope"] + r["sum_neg_slope"] + r["n_zero_slope"] + r["n_no_slope"] == n, r
        rows.append(r)
    rec(ever & sig & (slope > 0), "trend", "sig_increase"); rec(ever & sig & (slope < 0), "trend", "sig_decrease"); rec(ever & ~sig, "trend", "not_significant")
    for c in HOT: rec(mask & (cls == c), "category", c)
    rec(ever & (gain >= 0.2) & (loss < gain), "glad", "gain_ge_20pct"); rec(ever & (loss >= 0.2) & (gain < loss), "glad", "loss_ge_20pct")
    print(f"{cid:22s} {time.time()-t0:.0f}s tiles {sorted(tiles)}", flush=True); return rows


if __name__ == "__main__":
    cids = sorted(os.path.basename(p).replace("_eha.zarr", "") for p in glob.glob(f"{EHA}/*_eha.zarr")); rows = []
    with ProcessPoolExecutor(6) as ex:
        for f in as_completed([ex.submit(one, c) for c in cids]): rows += f.result()
    df = pd.DataFrame(rows); df.to_csv(f"{OUT}/glad_vs_trends_by_county.csv", index=False)
    agg = dict(n_px="sum", n_gain_gt_loss="sum", n_loss_gt_gain="sum", n_neither="sum", n_equal_nonzero="sum", n_no_glad_data="sum", sum_pos_slope="sum", sum_neg_slope="sum", n_zero_slope="sum", n_no_slope="sum")
    def finish(g):
        g["share_gain_gt_loss"] = g.n_gain_gt_loss / g.n_px; g["share_loss_gt_gain"] = g.n_loss_gt_gain / g.n_px; g["share_pos_slope"] = g.sum_pos_slope / (g.sum_pos_slope + g.sum_neg_slope); return g.round(3)
    for grp, name in [("trend", "glad_vs_trends_by_state.csv"), ("category", "glad_vs_categories_by_state.csv"), ("glad", "trends_vs_glad_by_state.csv")]:
        d = df[df.group == grp]; g = d.groupby(["value", "state"]).agg(agg); gg = d.groupby("value").agg(agg); gg["state"] = "Gulf"; g = pd.concat([g, gg.reset_index().set_index(["value", "state"])])
        g = finish(g)
        assert (g.n_gain_gt_loss + g.n_loss_gt_gain + g.n_neither + g.n_equal_nonzero + g.n_no_glad_data == g.n_px).all() and (g.sum_pos_slope + g.sum_neg_slope + g.n_zero_slope + g.n_no_slope == g.n_px).all()
        g.to_csv(f"{OUT}/{name}"); print(f"\n{name}"); print(g[["n_px", "share_gain_gt_loss", "share_loss_gt_gain", "share_pos_slope"]].to_string())

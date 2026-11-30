"""Context of the decreasing trends (Supplementary Table 10): (a) land cover and baseline frequency of pixels with significant decreasing / increasing
frequency trends (main protocol), by state; (b) state-mean annual inundation frequency time series 2003-2024
(land-pixel weighted) to show the 2023 drought year.
Outputs: <root>/outputs_v2/sensitivity/trend_pixels_landcover_by_state.csv, state_mean_frequency_timeseries.csv,
         fig_state_mean_frequency_timeseries.png
"""
import glob, os, numpy as np, pandas as pd, zarr, rasterio
from rasterio.windows import from_bounds
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis"))   # shared modules (eha_v2, pixel_area, ...) are in ../analysis
from exposure_landcover_svi_v2 import CCAP_GROUP
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))

ROOT = GULF_ROOT; R = ROOT; PT = f"{R}/outputs_v2/pixel_trends"; AF = f"{R}/outputs_v2/annual_frequency"
CCAP = f"{ROOT}/ccap_coastal_county/ccap_coastal_county.tif"; OUT = f"{R}/outputs_v2/sensitivity"
plt.rcParams["font.family"] = "serif"; plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
GROUPS = sorted(set(CCAP_GROUP.values())); gidx = {g: i for i, g in enumerate(GROUPS)}
rows = []
for s in sorted(glob.glob(f"{PT}/*_trend.zarr")):
    cid = os.path.basename(s).replace("_trend.zarr", ""); st = cid.rsplit("_", 1)[1]
    g = zarr.open(s, "r"); slope = g["slope"][:]; sig = g["sig_yw"][:].astype(bool); base = g["baseline_2003_2024"][:]; lat, lon = g["lat"][:], g["lon"][:]
    ny, nx = slope.shape; res = abs(lat[1] - lat[0]); top = lat[0] + res / 2; left = lon[0] - res / 2
    with rasterio.open(CCAP) as src:
        win = from_bounds(left, lat[-1] - res / 2, lon[-1] + res / 2, top, src.transform); arr = np.nan_to_num(src.read(1, window=win), nan=0).astype(np.int16); tr = src.window_transform(win)
    h, w = arr.shape; cx = tr.c + (np.arange(w) + 0.5) * tr.a; cy = tr.f + (np.arange(h) + 0.5) * tr.e
    col = np.floor((cx - left) / res).astype(int); row = np.floor((top - cy) / res).astype(int); okc = (col >= 0) & (col < nx); okr = (row >= 0) & (row < ny)
    rr, cc = np.meshgrid(row[okr], col[okc], indexing="ij"); vals = arr[np.ix_(okr, okc)]
    grp = np.vectorize(lambda v: gidx[CCAP_GROUP.get(int(v), "Background")])(np.unique(vals)); lut = dict(zip(np.unique(vals), grp)); gv = np.vectorize(lut.get)(vals)
    pix = (rr * nx + cc).ravel(); counts = np.zeros((ny * nx, len(GROUPS)), np.int32); np.add.at(counts, (pix, gv.ravel()), 1)
    counts[:, gidx["Background"]] = 0                       # dominant class among classified cells
    dom = np.where(counts.sum(1) > 0, counts.argmax(1), -1).reshape(ny, nx)
    for label, sel in [("sig_decrease", sig & (slope < 0)), ("sig_increase", sig & (slope > 0))]:
        if not sel.any(): continue
        d = dom[sel]; b = base[sel]
        r = dict(county=cid, state=st, trend=label, n_px=int(sel.sum()), baseline_median=float(np.nanmedian(b)), baseline_p25=float(np.nanpercentile(b, 25)), baseline_p75=float(np.nanpercentile(b, 75)),
                 share_baseline_gt50=float((b > 50).mean()), share_baseline_lt10=float((b < 10).mean()))
        for k, gname in enumerate(GROUPS):
            if gname == "Background": continue
            r[gname] = int((d == k).sum())
        r["unclassified"] = int((d == -1).sum()); rows.append(r)
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/trend_pixels_landcover_by_county.csv", index=False)
agg = df.groupby(["state", "trend"]).sum(numeric_only=True)
lc_cols = [c for c in GROUPS if c != "Background"] + ["unclassified"]
pct = agg[lc_cols].div(agg[lc_cols].sum(1), axis=0) * 100
med = df.groupby(["state", "trend"]).apply(lambda d: pd.Series(dict(baseline_median_px_weighted=np.average(d.baseline_median, weights=d.n_px), share_baseline_gt50=np.average(d.share_baseline_gt50, weights=d.n_px), share_baseline_lt10=np.average(d.share_baseline_lt10, weights=d.n_px))))
outt = pd.concat([agg[["n_px"]], pct.round(1), med.round(3)], axis=1); outt.to_csv(f"{OUT}/trend_pixels_landcover_by_state.csv")
print(outt[["n_px", "Estuarine Wetland", "Palustrine Wetland", "Open Water", "Developed", "Shore/Barren", "Agriculture", "unclassified", "baseline_median_px_weighted", "share_baseline_gt50"]].to_string())

# state-mean frequency time series
afs = pd.read_csv(f"{AF}/annual_frequency_summary.csv"); afs["state"] = afs.county.str.rsplit("_", n=1).str[1]
ts = afs.groupby(["state", "year"]).apply(lambda d: np.average(d.mean_freq_new, weights=d.n_land)).unstack(0); ts.round(3).to_csv(f"{OUT}/state_mean_frequency_timeseries.csv")
fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=200)
for st, col in zip(["TX", "LA", "MS", "AL", "FL"], ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]):
    ax.plot(ts.index, ts[st] / ts[st].mean() * 100 - 100, marker="o", ms=3, color=col, label=st)
ax.axhline(0, color="black", lw=0.8); ax.set_xlabel("Year"); ax.set_ylabel("Departure of state-mean annual frequency from its 2003 to 2024 mean (%)"); ax.legend(frameon=False, ncol=5)
ax.set_title("State-mean inundation frequency over land pixels, 2003 to 2024"); fig.tight_layout(); fig.savefig(f"{OUT}/fig_state_mean_frequency_timeseries.png", bbox_inches="tight"); plt.close(fig)
print(); print((ts / ts.mean() * 100 - 100).round(1).to_string())

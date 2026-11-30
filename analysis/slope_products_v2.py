"""Sen's slopes of annual inundation frequency for ALL ever-inundated pixels (not only significant ones), Supplementary Section 4.

Products (<root>/outputs_v2/slope_products/):
  fig_slope_map.png              Gulf-wide map of Sen's slope (pp per year) for every pixel inundated in at least one year
  fig_slope_hist_by_state.png    distributions of slope by state (ever-inundated pixels), with the significant subset
  slope_distribution_by_state.csv / slope_distribution_by_category.csv  percentiles, sign shares, significant shares
Figure style: Times New Roman, diverging signed colour scale, plain titles.
"""
import glob, os
import numpy as np, pandas as pd, zarr, rasterio
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))

ROOT = GULF_ROOT; R = ROOT
PT = f"{R}/outputs_v2/pixel_trends"; EHA = f"{R}/outputs_v2/EHA"; OUT = f"{R}/outputs_v2/slope_products"; os.makedirs(OUT, exist_ok=True)
TEMPLATE = f"{ROOT}/GWP_data/gulf_coast_daily/2017/08/20/GWP.OSWF.DAILY.20170820.v1.tif"
plt.rcParams["font.family"] = "serif"; plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
HOT = ["New Hot Spot", "Consecutive Hot Spot", "Intensifying Hot Spot", "Persistent Hot Spot", "Diminishing Hot Spot", "Sporadic Hot Spot", "Oscillating Hot Spot", "Historical Hot Spot"]

with rasterio.open(TEMPLATE) as t:
    tr, NY, NX = t.transform, t.height, t.width
LAT = tr.f + (np.arange(NY) + 0.5) * tr.e; LON = tr.c + (np.arange(NX) + 0.5) * tr.a
grid = np.full((NY, NX), np.nan, np.float32); sig_grid = np.zeros((NY, NX), bool)
rows_state, rows_cat = [], []
pool = {}
for s in sorted(glob.glob(f"{PT}/*_trend.zarr")):
    cid = os.path.basename(s).replace("_trend.zarr", ""); st = cid.rsplit("_", 1)[1]
    g = zarr.open(s, "r"); slope = g["slope"][:]; ever = g["ever_inundated"][:].astype(bool); sig = g["sig_yw"][:].astype(bool)
    lat, lon = g["lat"][:], g["lon"][:]; r0 = int(np.argmin(np.abs(LAT - lat[0]))); c0 = int(np.argmin(np.abs(LON - lon[0])))
    sub = grid[r0:r0 + slope.shape[0], c0:c0 + slope.shape[1]]; sub[ever] = slope[ever]
    sg = sig_grid[r0:r0 + slope.shape[0], c0:c0 + slope.shape[1]]; sg[ever & sig] = True
    cls = zarr.open(f"{EHA}/{cid}_eha.zarr", "r")["classification"][:].astype(str)
    pool.setdefault(st, []).append((slope[ever], sig[ever]))
    for c in HOT:
        sel = ever & (cls == c)
        if sel.any(): pool.setdefault(("cat", c), []).append((slope[sel], sig[sel]))


def stats(label, key, parts):
    v = np.concatenate([p[0] for p in parts]); sg = np.concatenate([p[1] for p in parts])
    return dict(group=label, value=key, n_px=int(v.size), share_positive=float((v > 0).mean()), share_negative=float((v < 0).mean()), share_zero=float((v == 0).mean()),
                p10=float(np.percentile(v, 10)), p25=float(np.percentile(v, 25)), median=float(np.median(v)), p75=float(np.percentile(v, 75)), p90=float(np.percentile(v, 90)),
                mean=float(v.mean()), share_sig=float(sg.mean()), share_sig_pos=float((sg & (v > 0)).mean()), share_sig_neg=float((sg & (v < 0)).mean()),
                median_sig_pos_days_yr=float(np.median(v[sg & (v > 0)]) * 3.65) if (sg & (v > 0)).any() else np.nan,
                median_sig_neg_days_yr=float(np.median(v[sg & (v < 0)]) * 3.65) if (sg & (v < 0)).any() else np.nan)

for st in ["TX", "LA", "MS", "AL", "FL"]: rows_state.append(stats("state", st, pool[st]))
rows_state.append(stats("state", "Gulf", sum([pool[s] for s in ["TX", "LA", "MS", "AL", "FL"]], [])))
for c in HOT:
    if ("cat", c) in pool: rows_cat.append(stats("category", c, pool[("cat", c)]))
pd.DataFrame(rows_state).round(4).to_csv(f"{OUT}/slope_distribution_by_state.csv", index=False)
pd.DataFrame(rows_cat).round(4).to_csv(f"{OUT}/slope_distribution_by_category.csv", index=False)
print(pd.DataFrame(rows_state)[["value", "n_px", "share_positive", "share_negative", "median", "p10", "p90", "share_sig_pos", "share_sig_neg"]].round(3).to_string(index=False))

# map
fig, ax = plt.subplots(figsize=(12, 5), dpi=220)
lim = float(np.nanpercentile(np.abs(grid), 99))
im = ax.imshow(grid, extent=[LON.min(), LON.max(), LAT.min(), LAT.max()], cmap="RdBu_r", norm=TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim), interpolation="nearest")
ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.set_title("Sen's slope of annual inundation frequency, 2003 to 2024, all pixels inundated in at least one year")
cb = plt.colorbar(im, ax=ax, fraction=0.025, pad=0.02); cb.set_label("Percentage points per year (negative = decreasing)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_slope_map.png", bbox_inches="tight"); plt.close(fig)

# histograms by state
fig, axes = plt.subplots(1, 5, figsize=(15, 3.4), dpi=200, sharey=False)
bins = np.linspace(-3, 3, 61)
for ax, st in zip(axes, ["TX", "LA", "MS", "AL", "FL"]):
    v = np.concatenate([p[0] for p in pool[st]]); sg = np.concatenate([p[1] for p in pool[st]])
    ax.hist(np.clip(v, -3, 3), bins=bins, color="#bbbbbb", label="all ever-inundated pixels")
    ax.hist(np.clip(v[sg], -3, 3), bins=bins, color="#b2182b", label="significant (p < 0.05)")
    ax.axvline(0, color="black", lw=0.8); ax.set_title(st); ax.set_xlabel("Sen's slope (pp per year)"); ax.set_yscale("log")
axes[0].set_ylabel("Pixels"); axes[0].legend(frameon=False, fontsize=7)
fig.suptitle("Distribution of pixel-level trends by state, 2003 to 2024"); fig.tight_layout()
fig.savefig(f"{OUT}/fig_slope_hist_by_state.png", bbox_inches="tight"); plt.close(fig)
print("done ->", OUT)

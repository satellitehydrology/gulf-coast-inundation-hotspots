"""Observation availability from DLR's annual reliability layers (Supplementary Section 1, Supplementary Table 1, Supplementary Figures 1 and 2).

Inputs : <root>/obs_layers/annual_reliability.zarr (reliability[year, y, x]; 0..100 = % of days with an actual
         observation within a 30-day window, averaged over the year; 101 = land never water; 102 = ocean; 255 = missing year)
         county masks/grids from GWP_data/by_county/<id>.zarr (lat, lon, mask only; the water arrays are not used)
Outputs: <root>/outputs_v2/reliability/
         reliability_by_state_year.csv, reliability_by_county.csv, reliability_trend_by_state.csv,
         reliability_pixel_trend.zarr (slope, p, mean over ever-water pixels on the study grid),
         fig_reliability_map.png, fig_reliability_by_state_year.png
"""
import glob, os, time
import numpy as np, pandas as pd, zarr
from scipy.stats import norm
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))

ROOT = GULF_ROOT
REL = f"{ROOT}/obs_layers/annual_reliability.zarr"
OLD = f"{ROOT}/GWP_data/by_county"
OUT = f"{ROOT}/outputs_v2/reliability"; os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.family"] = "serif"; plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]

g = zarr.open(REL, "r"); years_all = g["years"][:]; avail = g.attrs["years_available"]
keep = np.isin(years_all, avail); years = years_all[keep]
rel = g["reliability"][:][keep].astype(np.float32)             # (n, Y, X)
lat, lon = g["lat"][:], g["lon"][:]
everwater = np.all(rel <= 100, axis=0)                         # defined pixels
rel[:, ~everwater] = np.nan
n = len(years)
print("years", years.tolist(), "ever-water pixels", int(everwater.sum()))

# county membership on the study grid
cid_of = np.full(everwater.shape, "", dtype="<U24")
for s in sorted(glob.glob(f"{OLD}/*.zarr")):
    cid = os.path.basename(s).replace(".zarr", ""); z = zarr.open(s, "r")
    clat, clon, m = z["lat"][:], z["lon"][:], z["mask"][:].astype(bool)
    r0 = int(np.argmin(np.abs(lat - clat[0]))); c0 = int(np.argmin(np.abs(lon - clon[0])))
    sub = cid_of[r0:r0 + m.shape[0], c0:c0 + m.shape[1]]
    sub[m & (sub == "")] = cid
in_study = cid_of != ""
state_of = np.array([c.rsplit("_", 1)[1] if c else "" for c in cid_of.ravel()]).reshape(cid_of.shape)

# 1. tables by state/year and by county
rows = []
for st in ["TX", "LA", "MS", "AL", "FL"]:
    sel = (state_of == st) & everwater
    for k, yr in enumerate(years):
        v = rel[k][sel]; rows.append(dict(state=st, year=int(yr), n_px=int(sel.sum()), mean=float(np.nanmean(v)), p10=float(np.nanpercentile(v, 10)), p90=float(np.nanpercentile(v, 90))))
sy = pd.DataFrame(rows); sy.to_csv(f"{OUT}/reliability_by_state_year.csv", index=False)
print(sy.pivot(index="state", columns="year", values="mean").round(1).to_string())

crow = []
mean_rel = np.nanmean(rel, axis=0)
for cid in np.unique(cid_of[in_study]):
    sel = (cid_of == cid) & everwater; v = mean_rel[sel]
    crow.append(dict(county=cid, state=cid.rsplit("_", 1)[1], n_everwater=int(sel.sum()), mean=float(np.nanmean(v)) if v.size else np.nan,
                     p10=float(np.nanpercentile(v, 10)) if v.size else np.nan, min_year_mean=float(np.nanmin([np.nanmean(rel[k][sel]) for k in range(n)])) if v.size else np.nan))
pd.DataFrame(crow).sort_values("mean").to_csv(f"{OUT}/reliability_by_county.csv", index=False)

# 2. per-pixel Mann-Kendall trend of reliability (n years)
sel = everwater & in_study
X = rel[:, sel]                                               # (n, N)
iu, ju = np.triu_indices(n, k=1); d = X[ju] - X[iu]
S = np.sign(d).sum(0); var_s = n * (n - 1) * (2 * n + 5) / 18.0
Z = np.where(S > 0, (S - 1) / np.sqrt(var_s), np.where(S < 0, (S + 1) / np.sqrt(var_s), 0.0)); p = 2 * (1 - norm.cdf(np.abs(Z)))
slope = np.median(d / (ju - iu)[:, None], axis=0)
trend_slope = np.full(sel.shape, np.nan); trend_p = np.full(sel.shape, np.nan)
trend_slope[sel] = slope; trend_p[sel] = p
tz = zarr.open_group(zarr.DirectoryStore(f"{OUT}/reliability_pixel_trend.zarr"), mode="w")
for name, arr in [("slope_pct_per_yr", trend_slope.astype(np.float32)), ("p", trend_p.astype(np.float32)), ("mean", mean_rel.astype(np.float32))]:
    tz.create_dataset(name, data=arr, compressor=zarr.Blosc(cname="zstd", clevel=3))
tz.create_dataset("lat", data=lat); tz.create_dataset("lon", data=lon); tz.attrs.update(dict(years=years.tolist()))
trow = []
for st in ["TX", "LA", "MS", "AL", "FL", "ALL"]:
    s2 = sel if st == "ALL" else (sel & (state_of == st))
    sl = trend_slope[s2]; pp = trend_p[s2]
    trow.append(dict(state=st, n_px=int(s2.sum()), median_slope_pct_per_yr=float(np.nanmedian(sl)), share_sig=float((pp < 0.05).mean()),
                     share_sig_up=float(((pp < 0.05) & (sl > 0)).mean()), share_sig_down=float(((pp < 0.05) & (sl < 0)).mean()),
                     mean_change_over_record_pct=float(np.nanmedian(sl) * (n - 1))))
pd.DataFrame(trow).to_csv(f"{OUT}/reliability_trend_by_state.csv", index=False)
print(pd.DataFrame(trow).round(3).to_string(index=False))

# 3. figures
fig, ax = plt.subplots(figsize=(11, 4.6), dpi=200)
show = np.where(in_study & everwater, mean_rel, np.nan)
im = ax.imshow(show, extent=[lon.min(), lon.max(), lat.min(), lat.max()], cmap="viridis", vmin=0, vmax=100, interpolation="nearest")
ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.set_title(f"Mean annual observation reliability, {years[0]} to {years[-1]} (ever-water pixels)")
plt.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="Reliability (% of days observed)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_reliability_map.png", bbox_inches="tight"); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
for st, col in zip(["TX", "LA", "MS", "AL", "FL"], ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]):
    d2 = sy[sy.state == st]; ax.plot(d2.year, d2["mean"], marker="o", ms=3, color=col, label=st)
ax.set_xlabel("Year"); ax.set_ylabel("Mean reliability (% of days observed)"); ax.set_ylim(0, 60)
ax.set_title("Observation availability by state"); ax.legend(frameon=False, ncol=5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_reliability_by_state_year.png", bbox_inches="tight"); plt.close(fig)
print("done ->", OUT)

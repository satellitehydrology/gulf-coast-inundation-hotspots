"""Per-pixel map of the 2023 anomaly: 2023 annual frequency relative to the 2003-2022 mean, for pixels with a mean
frequency of at least 5 percent, with the MODIS sinusoidal tile boundaries (h09/h10 at x = -80 equatorial degrees,
v05/v06 at 30 N) drawn on top. Output: <root>/outputs_v2/sensitivity/fig_2023_anomaly_map.png and the same for 2024.
"""
import glob, os, numpy as np, rasterio, zarr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))
ROOT = GULF_ROOT; R = ROOT; AF = f"{R}/outputs_v2/annual_frequency"; OUT = f"{R}/outputs_v2/sensitivity"
plt.rcParams["font.family"] = "serif"; plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
with rasterio.open(f"{ROOT}/GWP_data/gulf_coast_daily/2017/08/20/GWP.OSWF.DAILY.20170820.v1.tif") as t:
    tr, NY, NX = t.transform, t.height, t.width
LAT = tr.f + (np.arange(NY) + 0.5) * tr.e; LON = tr.c + (np.arange(NX) + 0.5) * tr.a
for yr in [2023, 2024]:
    grid = np.full((NY, NX), np.nan, np.float32)
    for s in sorted(glob.glob(f"{AF}/*_annual_freq.zarr")):
        g = zarr.open(s, "r"); f = g["freq"][:]; years = g["years"][:]; land = g["land"][:].astype(bool); lat, lon = g["lat"][:], g["lon"][:]
        clim = np.nanmean(f[years <= 2022], axis=0); cur = f[years == yr][0]
        with np.errstate(invalid="ignore", divide="ignore"):
            rel = np.where(land & (clim >= 5), 100 * (cur / clim - 1), np.nan)
        r0 = int(np.argmin(np.abs(LAT - lat[0]))); c0 = int(np.argmin(np.abs(LON - lon[0])))
        sub = grid[r0:r0 + rel.shape[0], c0:c0 + rel.shape[1]]; ok = np.isfinite(rel) & ~np.isfinite(sub); sub[ok] = rel[ok]
    fig, ax = plt.subplots(figsize=(12, 5), dpi=220)
    im = ax.imshow(grid, extent=[LON.min(), LON.max(), LAT.min(), LAT.max()], cmap="RdBu", norm=TwoSlopeNorm(vcenter=0, vmin=-100, vmax=100), interpolation="nearest")
    lat_line = np.linspace(LAT.min(), LAT.max(), 200); ax.plot(-80.0 / np.cos(np.deg2rad(lat_line)), lat_line, "k--", lw=1, label="MODIS tile edge h09 | h10")
    ax.plot([LON.min(), LON.max()], [30, 30], "k:", lw=1, label="MODIS tile edge v05 | v06")
    ax.set_xlim(LON.min(), LON.max()); ax.set_ylim(LAT.min(), LAT.max()); ax.legend(loc="lower left", frameon=False, fontsize=8)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.set_title(f"Annual inundation frequency in {yr} relative to the 2003 to 2022 mean (pixels with mean frequency of at least 5%)")
    cb = plt.colorbar(im, ax=ax, fraction=0.025, pad=0.02); cb.set_label("Departure from 2003 to 2022 mean (%)")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_{yr}_anomaly_map.png", bbox_inches="tight"); plt.close(fig)
    v = grid[np.isfinite(grid)]; print(yr, "pixels", v.size, "share below -30%:", round(float((v < -30).mean()), 3), "median", round(float(np.median(v)), 1))
print("done")

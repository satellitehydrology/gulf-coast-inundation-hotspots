"""Louisiana conversion check (Supplementary Table 11): do pixels that turned into open water during the record end up
Persistent Hot Spot? Cross-tabulation of the mean annual inundation frequency in 2003-2007 against 2020-2024 (2023 excluded, i.e.
2020, 2021, 2022, 2024), bins < 50%, 50-90%, >= 90%, with pixel counts and km2, for (a) Louisiana pixels classified Persistent Hot
Spot in the main run and (b) all Louisiana ever-inundated pixels.
Output: <root>/outputs_v2/sensitivity/la_conversion_crosstab.csv
"""
import glob, os, numpy as np, pandas as pd, zarr
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis"))   # shared modules (eha_v2, pixel_area, ...) are in ../analysis
from pixel_area import area_grid
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))

R = GULF_ROOT; O = f"{R}/outputs_v2"
EARLY = [2003, 2004, 2005, 2006, 2007]; LATE = [2020, 2021, 2022, 2024]; LABELS = ["<50%", "50-90%", ">=90%"]
def binit(v): return np.where(v < 50, 0, np.where(v < 90, 1, 2))
rows = []
for s in sorted(glob.glob(f"{O}/EHA/*_LA_eha.zarr")):
    cid = os.path.basename(s).replace("_eha.zarr", ""); g = zarr.open(s, "r"); af = zarr.open(f"{O}/annual_frequency/{cid}_annual_freq.zarr", "r"); pt = zarr.open(f"{O}/pixel_trends/{cid}_trend.zarr", "r")
    yrs = af["years"][:]; f = af["freq"][:].astype(np.float64); cls = g["classification"][:].astype(str); A = area_grid(g["lat"][:], cls.shape[1])
    e = np.nanmean(f[np.isin(yrs, EARLY)], axis=0); l = np.nanmean(f[np.isin(yrs, LATE)], axis=0); ok = np.isfinite(e) & np.isfinite(l)
    for pop, sel in [("Louisiana Persistent Hot Spot (main)", (cls == "Persistent Hot Spot") & ok), ("Louisiana ever-inundated", pt["ever_inundated"][:].astype(bool) & ok)]:
        be, bl = binit(e[sel]), binit(l[sel]); a = A[sel]
        for i in range(3):
            for j in range(3):
                m = (be == i) & (bl == j); rows.append(dict(population=pop, county=cid, freq_2003_2007=LABELS[i], freq_2020_2024_ex2023=LABELS[j], n_px=int(m.sum()), km2=float(a[m].sum())))
d = pd.DataFrame(rows)
t = d.groupby(["population", "freq_2003_2007", "freq_2020_2024_ex2023"], sort=False)[["n_px", "km2"]].sum().reset_index()
t["share_of_population_pct"] = 100 * t.n_px / t.groupby("population").n_px.transform("sum")
t.round(2).to_csv(f"{O}/sensitivity/la_conversion_crosstab.csv", index=False)
for pop, x in t.groupby("population", sort=False):
    print(f"\n{pop}: pixels (km2), rows = 2003-2007 mean frequency, columns = 2020-2024 (2023 excluded)")
    print(x.pivot(index="freq_2003_2007", columns="freq_2020_2024_ex2023", values="n_px").reindex(index=LABELS, columns=LABELS).to_string())
    print(x.pivot(index="freq_2003_2007", columns="freq_2020_2024_ex2023", values="km2").reindex(index=LABELS, columns=LABELS).round(1).to_string())

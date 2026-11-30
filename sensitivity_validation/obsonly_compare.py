"""Compare the observed-days-only run with the gap-filled main run: per-year observed days by county (2023 check),
category agreement, New + Intensifying and pixel-trend areas by state."""
import glob, os, numpy as np, pandas as pd, zarr
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis"))   # shared modules (eha_v2, pixel_area, ...) are in ../analysis
from pixel_area import area_grid   # per-pixel geodesic area
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))
R = GULF_ROOT; NI = ["New Hot Spot", "Intensifying Hot Spot"]
TILE = {"Terrebonne_LA","Lafourche_LA","Plaquemines_LA","St_Mary_LA","Iberia_LA","St_Bernard_LA","Jefferson_LA","Gulf_FL","Dixie_FL","Pasco_FL","Franklin_FL","Hillsborough_FL","Collier_FL","Hernando_FL","Taylor_FL","Levy_FL","Citrus_FL","Monroe_FL","Lee_FL","Manatee_FL","Pinellas_FL","Charlotte_FL","Sarasota_FL","Wakulla_FL"}
# 1. observed days per year, ever-water pixels, by county
rows = []
for s in sorted(glob.glob(f"{R}/outputs_v2/annual_frequency_obsonly/*_annual_freq.zarr")):
    cid = os.path.basename(s).replace("_annual_freq.zarr", ""); g = zarr.open(s, "r"); n = g["n_obs"][:]; years = g["years"][:]; ever = g["land"][:].astype(bool) & ~g["never_water"][:].astype(bool)
    for k, yr in enumerate(years):
        if yr > 2022: continue
        rows.append(dict(county=cid, state=cid.rsplit("_", 1)[1], in_tile=cid in TILE, year=int(yr), mean_obs_days=float(n[k][ever].mean()) if ever.any() else np.nan))
ob = pd.DataFrame(rows); ob.to_csv(f"{R}/outputs_v2/sensitivity/evidence_2023/observed_days_by_county_year.csv", index=False)
t = ob.groupby(["in_tile", "year"]).mean_obs_days.mean().unstack(0).round(0); print("mean observed days per year over ever-water pixels, inside vs outside tile h10v06"); print(t.T.to_string())
# 2. category agreement and areas
rows = []
for s in sorted(glob.glob(f"{R}/outputs_v2/EHA/*_eha.zarr")):
    cid = os.path.basename(s).replace("_eha.zarr", ""); st = cid.rsplit("_", 1)[1]
    a = zarr.open(f"{R}/outputs_v2/sensitivity/filled_2003_2022/EHA/{cid}_eha.zarr", "r")["classification"][:].astype(str); b = zarr.open(f"{R}/outputs_v2/sensitivity/obsonly/EHA/{cid}_eha.zarr", "r")["classification"][:].astype(str)
    ni_a, ni_b = np.isin(a, NI), np.isin(b, NI); hot_a, hot_b = np.char.endswith(a, "Hot Spot"), np.char.endswith(b, "Hot Spot")
    A = area_grid(zarr.open(s, "r")["lat"][:], a.shape[1])   # km2 of every pixel of this county
    rows.append(dict(state=st, NI_filled=A[ni_a].sum(), NI_obsonly=A[ni_b].sum(), NI_both=A[ni_a & ni_b].sum(), hot_filled=A[hot_a].sum(), hot_obsonly=A[hot_b].sum(), hot_both=A[hot_a & hot_b].sum()))   # per-pixel areas
df = pd.DataFrame(rows); g = df.groupby("state").sum(); g.loc["Gulf"] = g.sum(); g["NI_overlap_share"] = g.NI_both / g.NI_filled; g["hot_overlap_share"] = g.hot_both / g.hot_filled
g.round(2).to_csv(f"{R}/outputs_v2/sensitivity/obsonly_vs_filled_summary.csv"); print("\nclassification 2003-2022: gap-filled vs observed-days-only"); print(g.round(2).to_string())
pt_a = pd.read_csv(f"{R}/outputs_v2/sensitivity/filled_2003_2022/pixel_trends/pixel_trends_by_state.csv"); pt_b = pd.read_csv(f"{R}/outputs_v2/sensitivity/obsonly/pixel_trends/pixel_trends_by_state.csv")
m = pt_a[pt_a.protocol == "yue_wang"].set_index("state")[["area_sig_pos_km2", "area_sig_neg_km2"]].join(pt_b[pt_b.protocol == "yue_wang"].set_index("state")[["area_sig_pos_km2", "area_sig_neg_km2"]], rsuffix="_obsonly")
print("\npixel trends (Yue-Wang p<0.05): gap-filled vs observed-days-only"); print(m.round(1).to_string())

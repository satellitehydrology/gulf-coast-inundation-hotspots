"""Season test summary (source of Supplementary Table 4): hotspot and New + Intensifying areas of the classifications built from the
June-November ('hurricane') and December-May ('nonhurricane') frequency maps against the annual classification of the main analysis, by state.
Areas are sums of per-pixel geodesic areas.
Inputs : outputs_v2/EHA/<county>_eha.zarr (main, 2023 excluded), outputs_v2/sensitivity/season_<season>/EHA/<county>_eha.zarr
         (eha_v2.py with EHA_AF=annual_frequency_season/<season>, EXCLUDE_YEARS=2023)
Output : outputs_v2/sensitivity/season_sensitivity_summary.csv (+ season_sensitivity_by_county.csv with pixel counts)
"""
import glob, os, numpy as np, pandas as pd, zarr
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis"))   # shared modules (eha_v2, pixel_area, ...) are in ../analysis
from pixel_area import area_grid
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))

R = GULF_ROOT; NI = ["New Hot Spot", "Intensifying Hot Spot"]
rows = []
for season in ["hurricane", "nonhurricane"]:
    for s in sorted(glob.glob(f"{R}/outputs_v2/EHA/*_eha.zarr")):
        cid = os.path.basename(s).replace("_eha.zarr", ""); st = cid.rsplit("_", 1)[1]
        ga = zarr.open(s, "r"); gb = zarr.open(f"{R}/outputs_v2/sensitivity/season_{season}/EHA/{cid}_eha.zarr", "r")
        assert 2023 not in list(gb.attrs["years_used"]) and list(ga.attrs["years_used"]) == list(gb.attrs["years_used"]), (cid, season)
        a = ga["classification"][:].astype(str); b = gb["classification"][:].astype(str); A = area_grid(ga["lat"][:], a.shape[1])
        ni_a = np.isin(a, NI); ni_b = np.isin(b, NI); hot_a = np.char.endswith(a, "Hot Spot"); hot_b = np.char.endswith(b, "Hot Spot")
        rows.append(dict(season=season, state=st, county=cid, NI_annual_km2=A[ni_a].sum(), NI_season_km2=A[ni_b].sum(), NI_both_km2=A[ni_a & ni_b].sum(),
                         hot_annual_km2=A[hot_a].sum(), hot_season_km2=A[hot_b].sum(), hot_both_km2=A[hot_a & hot_b].sum(),
                         NI_annual_px=int(ni_a.sum()), NI_season_px=int(ni_b.sum()), NI_both_px=int((ni_a & ni_b).sum()), hot_annual_px=int(hot_a.sum()), hot_season_px=int(hot_b.sum()), hot_both_px=int((hot_a & hot_b).sum())))
df = pd.DataFrame(rows); df.to_csv(f"{R}/outputs_v2/sensitivity/season_sensitivity_by_county.csv", index=False)
cols = ["NI_annual_km2", "NI_season_km2", "NI_both_km2", "hot_annual_km2", "hot_season_km2", "hot_both_km2"]
g = df.groupby(["season", "state"])[cols].sum(); gulf = df.groupby("season")[cols].sum(); gulf["state"] = "Gulf"
g = pd.concat([g, gulf.reset_index().set_index(["season", "state"])]); g["NI_overlap_share_of_annual"] = g.NI_both_km2 / g.NI_annual_km2; g["hot_overlap_share_of_annual"] = g.hot_both_km2 / g.hot_annual_km2
g = g.round(2); g.to_csv(f"{R}/outputs_v2/sensitivity/season_sensitivity_summary.csv"); print(g.to_string())

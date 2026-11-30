"""Tables derived from the build_tables_and_supplement.py outputs: table4_landcover_by_category.csv (Table 4 of the paper,
area and land cover by category), table5_residents_svi_by_category.csv (residents within 1 km and area in medium-high or high SVI tracts by category),
table6_energy_by_category.csv (Table 5 of the paper, energy facilities with the counts by category), and the Figure 6c table
(vulnerability-weighted exposure index, changing categories, ranked).
Run after build_tables_and_supplement.py and vw_exposure_changing_v2.py."""
import re, pandas as pd
import os
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))
R = GULF_ROOT; T = f"{R}/outputs_v2/tables"
e = pd.read_csv(f"{T}/table5_exposure_by_category.csv")
e[["Category", "Area (km2)", "Share of changing area (%)", "Wetland share of area (%)", "Developed share of area (%)"]].to_csv(f"{T}/table4_landcover_by_category.csv", index=False)
e[["Category", "Residents within 1 km", "Area in medium-high or high SVI tracts (km2)"]].to_csv(f"{T}/table5_residents_svi_by_category.csv", index=False)
en = pd.read_csv(f"{T}/table4_energy.csv"); fac = pd.read_csv(f"{R}/outputs_v2/exposure/classification/energy/facility_exposure_all.csv")
CATS = ["New Hot Spot", "Consecutive Hot Spot", "Intensifying Hot Spot", "Diminishing Hot Spot", "Sporadic Hot Spot", "Oscillating Hot Spot", "Historical Hot Spot"]
LMAP = {"refineries": "Petroleum refineries", "pol_terminals": "POL terminals", "ngp_plants": "Natural gas processing plants", "lng": "LNG terminals", "spr": "SPR sites", "power": "Power plants"}
cnt = {LMAP.get(lay, lay): {c.replace(" Hot Spot", ""): int(g.categories_in_buffer.fillna("").astype(str).str.contains(re.escape(c)).sum()) for c in CATS} for lay, g in fac.groupby("layer")}
t6 = pd.concat([en.set_index("Facility type"), pd.DataFrame(cnt).T.reindex(en["Facility type"])], axis=1).reset_index(); t6.to_csv(f"{T}/table6_energy_by_category.csv", index=False)
vw = pd.read_csv(f"{R}/outputs_v2/exposure/classification/vw_exposure_changing_only/vw_exposure_index.csv").sort_values("vw_index", ascending=False).reset_index(drop=True)
vw["rank"] = range(1, len(vw) + 1); vw.to_csv(f"{T}/fig6c_vw_exposure_index_changing_categories.csv", index=False)
print(pd.read_csv(f"{T}/table4_landcover_by_category.csv").to_string(index=False)); print(pd.read_csv(f"{T}/table5_residents_svi_by_category.csv").to_string(index=False)); print(t6.to_string(index=False))

"""Consolidated exposure tables by hotspot category with explicit denominators, for one classification (default: main).

Outputs (<root>/outputs_v2/exposure/<classification>/summary/):
  exposure_by_category_gulf.csv     one row per category (+ All changing, + New + Intensifying): area, % of changing area,
                                    residents within 1 km, area in medium-high/high SVI tracts, facilities within 1.5 km
                                    (count and capacity by type)
  exposure_by_category_state.csv    same by state
"""
import argparse, os, os, numpy as np, pandas as pd
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))
R = GULF_ROOT
HOT = ["New Hot Spot", "Consecutive Hot Spot", "Intensifying Hot Spot", "Diminishing Hot Spot", "Sporadic Hot Spot", "Oscillating Hot Spot", "Historical Hot Spot"]
NI = ["New Hot Spot", "Intensifying Hot Spot"]; STATES = ["TX", "LA", "MS", "AL", "FL"]
LAYERS = [("refineries", "Mbpd"), ("pol_terminals", "barrels"), ("ngp_plants", "MMcf/d"), ("lng", "Bcf"), ("spr", "million barrels"), ("power", "MW")]

ap = argparse.ArgumentParser(); ap.add_argument("--classification", default="classification"); a = ap.parse_args()
E = f"{R}/outputs_v2/exposure{os.environ.get('EXPOSURE_TAG', '')}/{a.classification}"; out = f"{E}/summary"; os.makedirs(out, exist_ok=True)
area = pd.read_csv(f"{os.environ.get('EHA_OUT', R + '/outputs_v2/EHA')}/eha_areas_by_county.csv"); proto = "main" if a.classification == "classification" else a.classification.replace("classification_", "")
area = area[area.protocol == proto]
pop = pd.read_csv(f"{E}/population/population_by_county_category_1000m.csv")
svi = pd.read_csv(f"{E}/svi_by_county_category.csv"); lc = pd.read_csv(f"{E}/landcover_by_county_category.csv")
fac = pd.read_csv(f"{E}/energy/facility_exposure_all.csv")


def block(states):
    sel = (lambda df: df[df.state.isin(states)]) if states else (lambda df: df)
    ar = sel(area); po = sel(pop); sv = sel(svi); l = sel(lc); f = sel(fac)
    chg_area = ar[ar.category.isin(HOT)].area_km2.sum()
    rows = []
    cats = HOT + ["All changing", "New + Intensifying"]
    for c in cats:
        cs = HOT if c == "All changing" else (NI if c == "New + Intensifying" else [c])
        r = dict(category=c, area_km2=ar[ar.category.isin(cs)].area_km2.sum())
        r["pct_of_changing_area"] = 100 * r["area_km2"] / chg_area if chg_area else np.nan
        r["residents_within_1km"] = po[cs].sum().sum() if all(x in po.columns for x in cs) else np.nan
        r["residents_pct_of_county_population"] = 100 * r["residents_within_1km"] / po["County total"].sum()
        s = sv[sv.category.isin(cs)]; r["area_medhigh_high_svi_km2"] = s.area_vulnerable_km2.sum(); r["pct_area_in_medhigh_high_svi"] = 100 * s.area_vulnerable_km2.sum() / s.area_km2.sum() if s.area_km2.sum() else np.nan
        ll = l[l.category.isin(cs)]; cl = ll[ll.group != "Background"].ccap_cells.sum()
        for grp in ["Developed", "Estuarine Wetland", "Palustrine Wetland", "Open Water"]:
            r[f"pct_classified_{grp.replace(' ', '_').lower()}"] = 100 * ll[ll.group == grp].ccap_cells.sum() / cl if cl else np.nan
        for layer, unit in LAYERS:
            fl = f[f.layer == layer]
            # exposed to category set: any of the categories present in the buffer
            def has(cat_str):
                if not isinstance(cat_str, str) or not cat_str: return False
                present = [x.split(":")[0] for x in cat_str.split("; ")]; return any(p in cs for p in present)
            ex = fl[fl.categories_in_buffer.apply(has).astype(bool)] if len(fl) else fl
            r[f"{layer}_n_exposed"] = len(ex); r[f"{layer}_n_total"] = len(fl); r[f"{layer}_cap_exposed_{unit}"] = ex.cap.clip(lower=0).sum(); r[f"{layer}_cap_total_{unit}"] = fl.cap.clip(lower=0).sum()
            r[f"{layer}_pct_cap_exposed"] = 100 * r[f"{layer}_cap_exposed_{unit}"] / r[f"{layer}_cap_total_{unit}"] if r[f"{layer}_cap_total_{unit}"] else np.nan
        rows.append(r)
    return pd.DataFrame(rows)

gulf = block(None); gulf.round(2).to_csv(f"{out}/exposure_by_category_gulf.csv", index=False)
st = pd.concat([block([s]).assign(state=s) for s in STATES]); st.round(2).to_csv(f"{out}/exposure_by_category_state.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(gulf[["category", "area_km2", "pct_of_changing_area", "residents_within_1km", "area_medhigh_high_svi_km2", "pct_classified_developed", "refineries_n_exposed", "refineries_pct_cap_exposed", "power_n_exposed", "power_cap_exposed_MW", "power_pct_cap_exposed"]].round(1).to_string(index=False))


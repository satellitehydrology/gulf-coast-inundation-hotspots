"""Summary tables of the EHA outputs: protocol comparison (source of Supplementary Table 7) and the main-protocol category areas
by state and by county.
Writes to <root>/outputs_v2/EHA/: protocol_comparison.csv, main_areas_by_state.csv, main_areas_by_county.csv
"""
import numpy as np, pandas as pd
import os
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))
R = GULF_ROOT
HOT = ["New Hot Spot", "Consecutive Hot Spot", "Intensifying Hot Spot", "Persistent Hot Spot", "Diminishing Hot Spot", "Sporadic Hot Spot", "Oscillating Hot Spot", "Historical Hot Spot"]
CHANGING = [c for c in HOT if c != "Persistent Hot Spot"]
st = pd.read_csv(f"{R}/outputs_v2/EHA/eha_areas_by_state.csv"); cty = pd.read_csv(f"{R}/outputs_v2/EHA/eha_areas_by_county.csv")

out = []
for proto in ["raw", "main", "fdr_gulf", "fdr_decision", "fdr_county", "mag2"]:
    sub = st[st.protocol == proto].set_index("category")
    r = dict(protocol=proto, changing_Gulf=sub.loc[CHANGING, "Gulf"].sum())
    for s in ["Gulf", "TX", "FL", "LA", "MS", "AL"]: r[f"NI_{s}"] = sub.loc[["New Hot Spot", "Intensifying Hot Spot"], s].sum()
    for c in ["New Hot Spot", "Consecutive Hot Spot", "Intensifying Hot Spot", "Diminishing Hot Spot", "Sporadic Hot Spot", "Oscillating Hot Spot", "Historical Hot Spot"]:
        r[c.replace(" Hot Spot", "_Gulf")] = sub.loc[c, "Gulf"]
    out.append(r)
pt = pd.DataFrame(out).round(1); pt.to_csv(f"{R}/outputs_v2/EHA/protocol_comparison.csv", index=False); print(pt.to_string(index=False))

main = st[st.protocol == "main"].set_index("category").loc[HOT + ["No Pattern Detected"]]
main = main.drop(columns="protocol"); main.loc["Changing (excl. Persistent)"] = main.loc[CHANGING].sum(); main.loc["New + Intensifying"] = main.loc[["New Hot Spot", "Intensifying Hot Spot"]].sum()
main.round(1).to_csv(f"{R}/outputs_v2/EHA/main_areas_by_state.csv"); print(); print(main.round(1).to_string())
m = cty[cty.protocol == "main"].pivot(index="county", columns="category", values="area_km2").fillna(0)
m["Changing (excl. Persistent)"] = m[CHANGING].sum(1); m["New + Intensifying"] = m[["New Hot Spot", "Intensifying Hot Spot"]].sum(1)
m.round(2).sort_values("New + Intensifying", ascending=False).to_csv(f"{R}/outputs_v2/EHA/main_areas_by_county.csv")
print("\nTop 10 counties, New + Intensifying (main):"); print(m["New + Intensifying"].sort_values(ascending=False).head(10).round(1).to_string())
print("\nTop 10 counties, changing (main):"); print(m["Changing (excl. Persistent)"].sort_values(ascending=False).head(10).round(1).to_string())

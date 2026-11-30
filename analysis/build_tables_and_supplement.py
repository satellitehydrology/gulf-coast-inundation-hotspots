"""Tables of the paper (markdown + CSV) and copies of the supplementary tables of Supplementary Sections 1 to 6 from the outputs.
Writes <root>/outputs_v2/tables/ (table2_categories = Table 2, table3_pixel_trends = Table 3, table4_energy = first columns of
Table 5, table5_exposure_by_category = input of Table 4, see manuscript_tables_derived.py) and <root>/outputs_v2/supplement/.
Table numbers in the file names are internal; the mapping to the paper is given in RUN_ORDER.md.
"""
import os, shutil, glob
import numpy as np, pandas as pd
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))
R = GULF_ROOT; O = f"{R}/outputs_v2"; E = f"{O}/exposure/classification"
T = f"{O}/tables"; S = f"{O}/supplement"; os.makedirs(T, exist_ok=True); os.makedirs(S, exist_ok=True)
HOT = ["New Hot Spot", "Consecutive Hot Spot", "Intensifying Hot Spot", "Diminishing Hot Spot", "Sporadic Hot Spot", "Oscillating Hot Spot", "Historical Hot Spot"]
STATES = ["TX", "LA", "MS", "AL", "FL"]; NAMES = {"TX": "Texas", "LA": "Louisiana", "MS": "Mississippi", "AL": "Alabama", "FL": "Florida", "Gulf": "Gulf-wide"}


def md(df, floatfmt="{:,.1f}"):
    cols = list(df.columns); lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join((floatfmt.format(v) if isinstance(v, (float, np.floating)) and np.isfinite(v) else ("" if (isinstance(v, float) and not np.isfinite(v)) else str(v))) for v in r.values) + " |")
    return "\n".join(lines)

# ---------------- Table 2: criteria (text)
t2 = pd.DataFrame([
    ["New Hotspot", "Hotspot in the final year only, never in any earlier year", "Not applied", "First-time clustering"],
    ["Consecutive Hotspot", "Hotspot in the final year and in an unbroken run of at least two years ending in the final year, never before that run, never a cold spot; fewer than 90% of years", "Not applied", "Recently and continuously clustered"],
    ["Intensifying Hotspot", "Hotspot in at least 90% of years including the final year", "Significant upward trend (corrected p < 0.05, Sen's slope > 0)", "Clustering strengthening"],
    ["Persistent Hotspot", "Hotspot in at least 90% of years including the final year", "No significant trend", "Clustering stable; includes permanent water (mean frequency at least 90%), excluded from changing-hotspot totals"],
    ["Diminishing Hotspot", "Hotspot in at least 90% of years including the final year", "Significant downward trend (corrected p < 0.05, Sen's slope < 0)", "Clustering weakening"],
    ["Sporadic Hotspot", "Hotspot in the final year and in some earlier years (fewer than 90%), never a cold spot, not a single unbroken final run", "Not applied", "Intermittent clustering"],
    ["Oscillating Hotspot", "Hotspot in the final year, a significant cold spot in at least one earlier year", "Not applied", "Alternating hot and cold"],
    ["Historical Hotspot", "Hotspot in at least 90% of years but not the final year", "Not applied", "Formerly clustered"]],
    columns=["Category", "Gi* hotspot pattern (21 annual maps, 2003 to 2022 and 2024; hotspot = z-score at least 1.96)", "Mann-Kendall trend of the Gi* z-score series", "Interpretation"])
t2.to_csv(f"{T}/table2_categories.csv", index=False)
open(f"{T}/table2_categories.md", "w").write("Table 2. Emerging hotspot categories. A hotspot is a pixel with a Gi* z-score of at least 1.96 in a given year; at least 90% of years means at least 19 of the 21 annual maps. The trend criterion is the Mann-Kendall test with the Yue and Wang (2004) serial-correlation correction at p < 0.05, with the direction given by the sign of Sen's slope; no magnitude threshold is applied. Cold-spot categories are defined in the same way with reversed signs. Rules are applied in the order listed, first match wins.\n\n" + md(t2))

# ---------------- Table 3: pixel trends by state
pt = pd.read_csv(f"{O}/pixel_trends/pixel_trends_by_state.csv"); pt = pt[pt.protocol == "yue_wang"].set_index("state").reindex(STATES + ["Gulf"])
t3 = pd.DataFrame({"State": [NAMES[s] for s in pt.index], "Ever-inundated area (km2)": pt.area_ever_inundated_km2,   # sum of per-pixel areas
                  
                   "Pixels with positive slope": pt.n_pos_slope.astype(int), "Pixels with negative slope": pt.n_neg_slope.astype(int),
                   "Share positive (%)": 100 * pt.n_pos_slope / (pt.n_pos_slope + pt.n_neg_slope),
                   "Significantly increasing area (km2)": pt.area_sig_pos_km2, "Significantly decreasing area (km2)": pt.area_sig_neg_km2,
                   "Median increase (days per year)": pt.median_increase_days_per_yr, "Median decrease (days per year)": pt.median_decrease_days_per_yr})
t3.to_csv(f"{T}/table3_pixel_trends.csv", index=False)
open(f"{T}/table3_pixel_trends.md", "w").write("Table 3. Pixel-level trends in annual inundation frequency, 2003 to 2024 (2023 excluded). Sen's slope and the serial-correlation-corrected Mann-Kendall test were applied to every pixel inundated in at least one year; the sign columns count all such pixels regardless of significance (pixels with a slope of exactly zero are omitted), and the area columns count pixels significant at p < 0.05. Rates are the median Sen's slope among significant pixels converted at 1 percentage point per year = 3.65 days per year.\n\n" + md(t3))

# ---------------- energy table (table4_energy, first columns of Table 5 of the paper)
t4 = pd.read_csv(f"{E}/energy/table4_summary.csv")
t4o = pd.DataFrame({"Facility type": t4.label, "Capacity unit": t4.unit, "Total facilities": t4.n_fac.astype(int), "Exposed (any changing hotspot)": t4.n_exposed.astype(int), "Exposed (New + Intensifying)": t4.n_exposed_ni.astype(int),
                    "Total capacity": t4.cap_total, "% capacity exposed (any)": t4.pct_cap_exposed, "% capacity exposed (New + Intensifying)": t4.pct_cap_ni.fillna(0)})
t4o.to_csv(f"{T}/table4_energy.csv", index=False)
open(f"{T}/table4_energy.md", "w").write("Table 4. Exposure of Gulf Coast energy infrastructure to changing inundation hotspots. A facility is exposed when at least one hotspot pixel of the stated categories lies within 1.5 km of its reported location. Denominators are the operating facilities located in the 54 study counties in the HIFLD and EIA databases. Capacity units: Mbpd, thousand barrels per day; barrels of storage; MMcf/d, million cubic feet per day; Bcf, billion cubic feet; million barrels; MW, megawatts.\n\n" + md(t4o))

# ---------------- exposure by category with denominators (table5_exposure_by_category, input of Table 4 of the paper)
g = pd.read_csv(f"{E}/summary/exposure_by_category_gulf.csv")
t5 = pd.DataFrame({"Category": g.category.str.replace(" Hot Spot", " Hotspot"), "Area (km2)": g.area_km2, "Share of changing area (%)": g.pct_of_changing_area,
                   "Residents within 1 km": g.residents_within_1km.round(0), "Area in medium-high or high SVI tracts (km2)": g.area_medhigh_high_svi_km2,
                   "Wetland share of area (%)": g.pct_classified_estuarine_wetland + g.pct_classified_palustrine_wetland, "Developed share of area (%)": g.pct_classified_developed,
                   "Refineries within 1.5 km (of 29)": g.refineries_n_exposed.astype(int), "POL terminals (of 223)": g.pol_terminals_n_exposed.astype(int), "LNG terminals (of 5)": g.lng_n_exposed.astype(int),
                   "SPR sites (of 3)": g.spr_n_exposed.astype(int), "Power plants (of 280)": g.power_n_exposed.astype(int), "Generating capacity within 1.5 km (MW)": g.power_cap_exposed_MW.round(0)})
t5.to_csv(f"{T}/table5_exposure_by_category.csv", index=False)
open(f"{T}/table5_exposure_by_category.md", "w").write("Table 5. Exposure by emerging hotspot category. Area is the hotspot area of the category in the 54 study counties; the share is relative to the " + f"{g.loc[g.category == 'All changing', 'area_km2'].iloc[0]:,.0f}" + " km2 of all changing categories (Persistent excluded). Residents are WorldPop 2024 counts within 1 km of a pixel of the category, each resident assigned to the nearest category (denominator 17.4 million residents in the study counties). SVI classes follow the CDC/ATSDR 2022 tract percentiles. Land-cover shares are of the category's area (NOAA C-CAP 2021). Facility counts are facilities with at least one pixel of the category within 1.5 km; a facility can appear in several rows, so rows do not sum to the 'All changing' row.\n\n" + md(t5))   # changing-area total read from the data

# ---------------- Supplement package
def cp(src, dst):
    if os.path.exists(src): shutil.copy(src, dst); return os.path.basename(dst)
    return f"MISSING {src}"
items = []
sens = f"{O}/sensitivity"; rel = f"{O}/reliability"
S1 = [(f"{rel}/reliability_by_state_year.csv", "S1_reliability_by_state_year.csv"), (f"{rel}/reliability_by_county.csv", "S1_reliability_by_county.csv"), (f"{rel}/reliability_trend_by_state.csv", "S1_reliability_trend_by_state.csv"),
      (f"{rel}/fig_reliability_map.png", "FigS1_reliability_map.png"), (f"{rel}/fig_reliability_by_state_year.png", "FigS2_reliability_by_state_year.png"),
      (f"{sens}/obsonly_vs_filled_summary.csv", "S1_observed_days_only_vs_gapfilled_2003_2022.csv"), (f"{sens}/low_obs_year_sensitivity.csv", "S1_low_observation_years.csv"),
      (f"{sens}/season_sensitivity_summary.csv", "S1_season_sensitivity.csv"), (f"{sens}/evidence_2023/observed_days_by_county_year.csv", "S1_observed_days_by_county_year.csv")]
S2 = [(f"{sens}/county_anomaly_2023.csv", "S2_county_anomaly_2023.csv"), (f"{sens}/monthly_anomaly_2021_2024.csv", "S2_monthly_anomaly_2021_2024.csv"), (f"{sens}/fig_2023_anomaly_map.png", "FigS3_2023_anomaly_map.png"),
      (f"{sens}/fig_daily_water_fraction_2021_2024.png", "FigS4_daily_water_fraction_2021_2024.png"), (f"{sens}/evidence_2023/permanent_water_by_tile_year.csv", "S2_permanent_water_by_tile_year.csv"),
      (f"{sens}/evidence_2023/permanent_water_pixels_2021_2024.csv", "S2_permanent_water_pixels_by_county.csv")] + [(f, "S2_tide_" + os.path.basename(f)) for f in glob.glob(f"{sens}/evidence_2023/tide_*.csv")]
S3 = [(f"{O}/EHA/protocol_comparison.csv", "S3_protocol_comparison.csv")]
S4 = [(f"{sens}/state_mean_frequency_timeseries.csv", "S4_state_mean_frequency_timeseries.csv"), (f"{sens}/fig_state_mean_frequency_timeseries.png", "FigS5_state_mean_frequency.png"),
      (f"{sens}/trend_pixels_landcover_by_state.csv", "S4_landcover_of_trending_pixels.csv"), (f"{O}/slope_products/fig_slope_map.png", "FigS6_sen_slope_all_pixels.png"), (f"{O}/slope_products/fig_slope_hist_by_state.png", "FigS7_slope_distributions.png"),
      (f"{O}/slope_products/slope_distribution_by_state.csv", "S4_slope_distribution_by_state.csv"), (f"{O}/slope_products/slope_distribution_by_category.csv", "S4_slope_distribution_by_category.csv")]
S5 = [(f"{E}/energy/facility_exposure_all.csv", "S5_facility_exposure_all.csv"), (f"{E}/projection/facilities_newly_exposed_2044.csv", "S5_facilities_newly_exposed_2044.csv")]
S6 = [(f"{sens}/trend_window_sensitivity_pixels.csv", "S6_window_sensitivity_pixel_trends.csv"), (f"{sens}/eha_window_sensitivity.csv", "S6_window_sensitivity_classification.csv")]
for sec, lst in [("S1", S1), ("S2", S2), ("S3", S3), ("S4", S4), ("S5", S5), ("S6", S6)]:
    for src, dst in lst: items.append((sec, cp(src, f"{S}/{dst}")))
readme = ["# Supplementary package (generated from outputs_v2; main protocol, 2023 excluded)", "",
          "S1 Observation availability and interpolation: DLR reliability by state and year, by county, trends; observed-days-only versus gap-filled classification and trends (2003 to 2022); low-observation-year test; season test; observed days per county and year.",
          "S2 The 2023 product defect: county and monthly anomalies, per-pixel anomaly map with MODIS tile edges, daily water fraction 2021 to 2024, permanent-water test by tile and year and by county, NOAA tide-gauge monthly means.",
          "S3 Statistical protocol: classification areas under each protocol (uncorrected, serial-correlation corrected, FDR variants, magnitude criterion).",
          "S4 All-pixel slopes and context: Sen's slope map and distributions for every ever-inundated pixel; state-mean frequency time series; land cover of significantly trending pixels.",
          "S5 Facility tables: every facility with the hotspot categories and pixel counts inside its 1.5 km buffer; facilities newly exposed by 2044.",
          "S6 Window sensitivity: start-year and end-year tests for pixel trends and for the classification.", "", "Files:"] + [f"- {sec}: {name}" for sec, name in items]
# an existing README.md in the supplement folder is kept; the list is then written alongside it
open(f"{S}/README.md" if not os.path.exists(f"{S}/README.md") else f"{S}/README_tables_and_supplement_S1_S6.md", "w").write("\n".join(readme)); print("\n".join(readme[-len(items):])); print("tables ->", T)

# Run order

All commands are run from the repository folder with the environment of `environment.yml`. Paths below are relative
to the data root (`GULF_HOTSPOT_ROOT`, see `README.md`). `--workers` sets the number of parallel processes.

```
export GULF_HOTSPOT_ROOT=/path/to/data_root
export EXCLUDE_YEARS=2023          # main analysis: 21 annual maps, 2003-2022 and 2024
R=$GULF_HOTSPOT_ROOT
mkdir -p $R/outputs_v2/supplement $R/outputs_v2/sensitivity/evidence_2023   # written to before any script creates them
```

`EXCLUDE_YEARS` is read by `eha_v2.py` (when it is run or imported) and by `pixel_trends_v2.py`, and through `eha_v2`
by `trend_sensitivity_v2.py`. The other scripts read the classification and trend stores, in which the years are
already fixed. Folder overrides used by the sensitivity runs: `EHA_AF` (input annual-frequency folder), `EHA_OUT`
(EHA output folder), `PT_OUT` (pixel-trend output folder).

## 1. Downloads

```
python analysis/download_dlr_layers.py --mode annual     # -> obs_layers/annual_reliability.zarr
python analysis/download_dlr_layers.py --mode daily      # -> obs_layers/daily_obs.zarr (resumable)
bash sensitivity_validation/download_jrc_monthly.sh      # -> data/jrc_monthly/ (912 tiles, 2003-2021)
```

Both DLR modes need the daily GWP maps in `GWP_data/gulf_coast_daily/` (the first daily map defines the grid).

## 2. Preprocessing: county cubes and annual frequency

```
python analysis/rebuild_county_cubes.py --workers 12               # -> data/by_county_v2/<County>_<ST>.zarr, outputs_v2/cube_rebuild_verification.csv
python analysis/annual_frequency_maps.py --workers 12              # -> outputs_v2/annual_frequency/
python sensitivity_validation/seasonal_frequency_maps.py --workers 12   # -> outputs_v2/annual_frequency_season/{hurricane,nonhurricane}/
python sensitivity_validation/obs_only_frequency_maps.py --workers 12 --min-obs 30   # -> outputs_v2/annual_frequency_obsonly/
```

## 3. Emerging hotspot analysis and pixel trends (main run)

```
python analysis/eha_v2.py --workers 12          # -> outputs_v2/EHA/<County>_<ST>_eha.zarr, eha_areas_by_county.csv, eha_areas_by_state.csv, eha_pixels_by_state.csv, eha_run_info.json
python analysis/pixel_trends_v2.py --workers 12 # -> outputs_v2/pixel_trends/<County>_<ST>_trend.zarr, pixel_trends_by_state.csv, _by_county.csv, _by_category.csv
python analysis/summarize_eha.py                # -> outputs_v2/EHA/protocol_comparison.csv, main_areas_by_state.csv, main_areas_by_county.csv
```

## 4. All-pixel slopes, window sensitivity, decreasing-trend context

```
python analysis/slope_products_v2.py                     # -> outputs_v2/slope_products/
python sensitivity_validation/trend_sensitivity_v2.py    # -> outputs_v2/sensitivity/trend_window_sensitivity_pixels.csv, eha_window_sensitivity.csv
python sensitivity_validation/la_decrease_context.py     # -> outputs_v2/sensitivity/trend_pixels_landcover_by_state.csv, state_mean_frequency_timeseries.csv
```

## 5. Exposure and projection

```
python analysis/exposure_landcover_svi_v2.py --workers 12   # -> outputs_v2/exposure/classification/landcover_*.csv, svi_*.csv
python analysis/energy_v2.py                                # -> outputs_v2/exposure/classification/energy/
python analysis/population_v2.py --workers 12               # -> outputs_v2/exposure/classification/population/
python analysis/projection_v2.py --workers 12               # -> outputs_v2/exposure/classification/projection/ (needs energy/facility_exposure_all.csv)
python analysis/summary_tables_v2.py                        # -> outputs_v2/exposure/classification/summary/
python analysis/svi_temporal_v2.py                          # -> outputs_v2/exposure/classification/svi_temporal/ (also writes outputs_v2/supplement/S9_spearman_populations.csv)
python analysis/both_worsened_tracts.py                     # -> svi_temporal/both_worsened_summary.csv, both_worsened_summary_detail.csv, both_worsened_tracts_v2.gpkg
python analysis/vw_exposure_v2.py                           # -> outputs_v2/exposure/classification/vw_exposure/
python analysis/vw_exposure_changing_v2.py                  # -> outputs_v2/exposure/classification/vw_exposure_changing_only/
```

## 6. Sensitivity runs

Seasons (June-November and December-May frequency maps, 2023 excluded):

```
for S in hurricane nonhurricane; do
  EHA_AF=$R/outputs_v2/annual_frequency_season/$S EHA_OUT=$R/outputs_v2/sensitivity/season_$S/EHA python analysis/eha_v2.py --workers 12
  EHA_AF=$R/outputs_v2/annual_frequency_season/$S EHA_OUT=$R/outputs_v2/sensitivity/season_$S/EHA PT_OUT=$R/outputs_v2/sensitivity/season_$S/pixel_trends python analysis/pixel_trends_v2.py --workers 12
done
python sensitivity_validation/season_sensitivity_summary.py   # -> outputs_v2/sensitivity/season_sensitivity_summary.csv, season_sensitivity_by_county.csv
```

Observed days only against the gap-filled record, both on 2003-2022 (the DLR observation layers cover 2003-2022 only):

```
EXCLUDE_YEARS=2023,2024 EHA_AF=$R/outputs_v2/annual_frequency_obsonly EHA_OUT=$R/outputs_v2/sensitivity/obsonly/EHA python analysis/eha_v2.py --workers 12
EXCLUDE_YEARS=2023,2024 EHA_AF=$R/outputs_v2/annual_frequency_obsonly EHA_OUT=$R/outputs_v2/sensitivity/obsonly/EHA PT_OUT=$R/outputs_v2/sensitivity/obsonly/pixel_trends python analysis/pixel_trends_v2.py --workers 12
EXCLUDE_YEARS=2023,2024 EHA_OUT=$R/outputs_v2/sensitivity/filled_2003_2022/EHA python analysis/eha_v2.py --workers 12
EXCLUDE_YEARS=2023,2024 EHA_OUT=$R/outputs_v2/sensitivity/filled_2003_2022/EHA PT_OUT=$R/outputs_v2/sensitivity/filled_2003_2022/pixel_trends python analysis/pixel_trends_v2.py --workers 12
python sensitivity_validation/obsonly_compare.py          # -> outputs_v2/sensitivity/obsonly_vs_filled_summary.csv, evidence_2023/observed_days_by_county_year.csv
python sensitivity_validation/low_obs_year_sensitivity.py # -> outputs_v2/sensitivity/low_obs_year_sensitivity.csv
```

Observation availability, the 2023 defect, Louisiana conversion, developed cover:

```
python sensitivity_validation/reliability_analysis.py     # -> outputs_v2/reliability/
python sensitivity_validation/check_2023.py               # -> outputs_v2/sensitivity/daily_water_fraction_by_state.csv, monthly_anomaly_2021_2024.csv, fig_daily_water_fraction_2021_2024.png
python sensitivity_validation/map_2023_anomaly.py         # -> outputs_v2/sensitivity/fig_2023_anomaly_map.png, fig_2024_anomaly_map.png
python sensitivity_validation/la_conversion_crosstab.py   # -> outputs_v2/sensitivity/la_conversion_crosstab.csv
python sensitivity_validation/developed_cover_check.py --workers 12   # -> outputs_v2/sensitivity/developed_cover_50pct/
```

## 7. Independent Landsat products

```
python sensitivity_validation/jrc_monthly_frequency.py    # -> outputs_v2/sensitivity/jrc_monthly/ (needs data/jrc_monthly/)
python sensitivity_validation/glad_comparison.py          # -> outputs_v2/sensitivity/glad/ (reads GLAD class99_21 tiles over HTTP)
```

## 8. Image validation (Sentinel-2, NAIP, Sentinel-1)

```
python sensitivity_validation/imagery_validation.py sample --per-stratum 80   # -> outputs_v2/validation_imagery/sample.csv (fixed random seed)
python sensitivity_validation/imagery_validation.py s2       # -> s2_checks.csv, thumbs/ (AWS Earth Search)
python sensitivity_validation/imagery_validation.py naip     # -> naip_checks.csv (Planetary Computer)
python sensitivity_validation/imagery_validation.py s1       # -> s1_checks.csv (Planetary Computer)
python sensitivity_validation/imagery_validation.py summarize
python sensitivity_validation/sentinel2_paired_summary.py      # -> paired_verdicts_by_pixel.csv, paired_summary_by_stratum.csv
python sensitivity_validation/sentinel1_summary.py          # -> s1_summary_by_observed.csv, s1_summary_by_stratum.csv, s1_paired_*.csv
```

## 9. Tables

```
python analysis/build_tables_and_supplement.py   # -> outputs_v2/tables/table2..table5_*.csv/.md, supplement copies S1_* to S6_*
python analysis/manuscript_tables_derived.py     # -> outputs_v2/tables/table4_landcover_by_category.csv, table5_residents_svi_by_category.csv, table6_energy_by_category.csv, fig6c_*.csv
python analysis/refresh_supplement_copies.py     # -> outputs_v2/supplement/S1_* to S9_* (copies of the source outputs)
```

## 10. Figures

```
python figures/final_fig02.py          # -> final/figures/fig02.png
python figures/final_figures.py        # -> final/figures/fig03.png to fig16.png, figure_numbers.json, naip_sources.json
python figures/final_supp_figures.py   # -> final/supplement/FigS*.png, final/work/supp_figure_numbers.json
```

`final_figures.py --only 3 12` draws selected figures (keys 3, 4, 5, 6, 7, 8, 9, 10 = Figures 10 and 11, 12,
13 = Figures 13 to 15, 16). `FIG_OUT` changes the output folder and `FIG_DPI` the resolution (default 300).

## Sources of the figures and tables of the paper

| Item | Script | Main inputs |
|---|---|---|
| Figure 1 (study area) | not produced by this code | |
| Figure 2 (workflow) | `figures/final_fig02.py` | none |
| Figure 3 (hotspot categories) | `figures/final_figures.py` (key 3) | `outputs_v2/EHA/*_eha.zarr` |
| Figure 4 (hotspot area by county) | `final_figures.py` (4) | `EHA/eha_areas_by_county.csv` |
| Figure 5 (land cover) | `final_figures.py` (5) | `exposure/classification/landcover_by_county_category.csv` |
| Figure 6 (population, vulnerability-weighted index) | `final_figures.py` (6) | `population/population_by_county_category_1000m.csv`, `vw_exposure_changing_only/vw_exposure_index.csv` |
| Figure 7 (SVI class) | `final_figures.py` (7) | `svi_by_state_category.csv` |
| Figure 8 (SVI change) | `final_figures.py` (8) | `svi_temporal/` |
| Figure 9 (top counties, vulnerable tracts) | `final_figures.py` (9) | `svi_by_county_category.csv` |
| Figures 10 and 11 (energy facilities, power capacity) | `final_figures.py` (10) | `energy/facility_exposure_all.csv`, `energy/power_by_fuel.csv` |
| Figure 12 (facility Gi* trends, site maps) | `final_figures.py` (12) | `energy/facility_exposure_all.csv`, EHA stores, NAIP |
| Figures 13 to 15 (projection) | `final_figures.py` (13) | `projection/` |
| Figure 16 (independent checks) | `final_figures.py` (16) | `supplement/S7_jrc_monthly_net_balance_by_state.csv`, `supplement/S8_s2_paired_summary_by_stratum.csv`, `validation_imagery/paired_verdicts_by_pixel.csv` |
| Table 1 (datasets) | text table, not produced by code | |
| Table 2 (categories) | `analysis/build_tables_and_supplement.py` | `tables/table2_categories.csv` (text of the criteria) |
| Table 3 (pixel trends by state) | `pixel_trends_v2.py` -> `build_tables_and_supplement.py` | `tables/table3_pixel_trends.csv` |
| Table 4 (area and land cover by category) | `summary_tables_v2.py` -> `build_tables_and_supplement.py` -> `manuscript_tables_derived.py` | `tables/table4_landcover_by_category.csv` |
| Table 5 (energy infrastructure) | `energy_v2.py` -> `build_tables_and_supplement.py` -> `manuscript_tables_derived.py` | `tables/table6_energy_by_category.csv` (first columns also in `tables/table4_energy.csv`) |

The file names of `outputs_v2/tables/` follow an internal numbering. The table above gives the paper numbers.

## Sources of the Supplementary Information

The labels are those of the Supplementary Information of the paper. The last column gives the file each item comes
from. Some of these file names keep internal codes (for example `FigS8-1.png` or `S1_...csv`).

| Paper label | Script (and its inputs) | File |
|---|---|---|
| Supplementary Figures 1 and 2 | `final_supp_figures.py s1` (outputs of `reliability_analysis.py`) | `final/supplement/FigS1-1.png`, `FigS1-2.png` |
| Supplementary Figures 3 and 4 | `final_supp_figures.py s2` (annual frequency maps, output of `check_2023.py`) | `final/supplement/FigS2-1.png`, `FigS2-2.png` |
| Supplementary Figures 5 and 6 | `final_supp_figures.py s4` (pixel trends, outputs of `slope_products_v2.py`) | `final/supplement/FigS4-1.png`, `FigS4-2.png` |
| Supplementary Figure 7 | `final_supp_figures.py s7` (outputs of `jrc_monthly_frequency.py`) | `final/supplement/FigS7-1.png` |
| Supplementary Figures 8 and 9 | `final_supp_figures.py s8` (outputs of `imagery_validation.py` and `sentinel2_paired_summary.py`) | `final/supplement/FigS8-1.png`, `FigS8-2.png` |
| Supplementary Figure 10 | `final_supp_figures.py s1s` (outputs of `sentinel1_summary.py`) | `final/supplement/FigS8-3.png` |
| Supplementary Figure 11 | `final_supp_figures.py s9` (output of `both_worsened_tracts.py`) | `final/supplement/FigS9-1.png` |
| Supplementary Table 1 | `reliability_analysis.py` | `reliability/reliability_trend_by_state.csv` |
| Supplementary Table 2 | observed-only and gap-filled runs, `obsonly_compare.py` | `sensitivity/obsonly_vs_filled_summary.csv` |
| Supplementary Table 3 | `low_obs_year_sensitivity.py` | `sensitivity/low_obs_year_sensitivity.csv` |
| Supplementary Table 4 | season runs, `season_sensitivity_summary.py` | `sensitivity/season_sensitivity_summary.csv` |
| Supplementary Table 5 (interpolated days after landfalls) | not produced by these scripts | `supplement/S1_landfall_interpolated_share.csv` |
| Supplementary Table 6 | `check_2023.py` | `sensitivity/monthly_anomaly_2021_2024.csv` |
| Supplementary Table 7 | `eha_v2.py`, `summarize_eha.py` | `EHA/protocol_comparison.csv` |
| Supplementary Tables 8 and 9 | `slope_products_v2.py` | `slope_products/slope_distribution_by_state.csv`, `slope_distribution_by_category.csv` |
| Supplementary Table 10 | `la_decrease_context.py` | `sensitivity/trend_pixels_landcover_by_state.csv` |
| Supplementary Table 11 | `la_conversion_crosstab.py` | `sensitivity/la_conversion_crosstab.csv` |
| Supplementary Table 12 | `projection_v2.py` | `projection/facilities_newly_exposed_2044.csv` |
| Supplementary Tables 13 and 14 | `trend_sensitivity_v2.py` | `sensitivity/trend_window_sensitivity_pixels.csv`, `eha_window_sensitivity.csv` |
| Supplementary Tables 15 and 16 | `jrc_monthly_frequency.py` | `sensitivity/jrc_monthly/jrc_monthly_vs_gwp_by_state.csv`, `jrc_monthly_net_balance_by_state.csv` |
| Supplementary Table 17 | `glad_comparison.py` | `sensitivity/glad/glad_vs_trends_by_state.csv` |
| Supplementary Table 18 (Sentinel-2 paired test) | inputs from `sentinel2_paired_summary.py`, the table file itself is not produced by these scripts (the one-sided Wilcoxon test per stratum is also computed in `final_figures.py`, Figure 16b) | `supplement/S8_s2_paired_test_by_stratum.csv` |
| Supplementary Table 19 (NAIP) | inputs from `imagery_validation.py naip`, the summary file itself is not produced by these scripts | `validation_imagery/naip_summary_by_stratum.csv` |
| Supplementary Tables 20 and 21 | `sentinel1_summary.py` | `validation_imagery/s1_summary_by_observed.csv`, `s1_paired_db_by_stratum.csv` |
| Supplementary Tables 22 and 23 | `svi_temporal_v2.py` | `svi_temporal/svi_change_by_category.csv`, `svi_first_last_by_category.csv` |
| Supplementary Table 24 | `both_worsened_tracts.py` | `svi_temporal/both_worsened_summary_detail.csv` |
| Supplementary Table 25 | `svi_temporal_v2.py` | `supplement/S9_spearman_populations.csv` |
| Supplementary Data 1 (energy facilities) | `energy_v2.py` | `energy/facility_exposure_all.csv` |
| Supplementary Data 2, D2-1 | `reliability_analysis.py` | `reliability/reliability_by_state_year.csv` |
| Supplementary Data 2, D2-2, D2-3 (2023 county anomaly, permanent-water test) | not produced by these scripts | `sensitivity/county_anomaly_2023.csv`, `sensitivity/evidence_2023/permanent_water_by_tile_year.csv` |
| Supplementary Data 2, D2-4 | `sentinel1_summary.py` | `validation_imagery/s1_summary_by_stratum.csv` |

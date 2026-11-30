# Manifest

| File | Description |
|---|---|
| `README.md` | Overview, data sources, data-root layout, method parameters, environment, citation, license |
| `RUN_ORDER.md` | Stages in dependency order with commands and outputs, and the scripts behind each figure and table |
| `environment.yml` | Conda environment (Python 3.10 and the packages imported by the scripts, with versions) |
| `MANIFEST.md` | This list |
| **analysis/** | |
| `analysis/download_dlr_layers.py` | Downloads the DLR GWP daily observation and annual reliability layers for the study window |
| `analysis/rebuild_county_cubes.py` | Rebuilds the daily water cubes of the 54 counties from the daily GWP GeoTIFFs, with consistency checks |
| `analysis/annual_frequency_maps.py` | Annual inundation frequency (% of days classified as water) per pixel, county and year |
| `analysis/pixel_area.py` | Geodesic area of the 1/480-degree grid cells, used for every area in the study |
| `analysis/eha_v2.py` | Emerging hotspot analysis: Gi* per annual map, Mann-Kendall (tie and Yue-Wang corrections) and Sen's slope of the Gi* series, hotspot categories, sensitivity classifications |
| `analysis/pixel_trends_v2.py` | Pixel-level Mann-Kendall and Sen's slope of annual inundation frequency, summaries by state, county and category |
| `analysis/summarize_eha.py` | Hotspot areas by protocol (source of Supplementary Table 7), state and county |
| `analysis/slope_products_v2.py` | Sen's slope of all ever-inundated pixels: map, distributions by state and category |
| `analysis/exposure_landcover_svi_v2.py` | C-CAP 2021 land cover and SVI 2022 class of the hotspot pixels, by county, state and category |
| `analysis/energy_v2.py` | Exposure of energy facilities to changing hotspots within 1.5 km, local Gi* trends, summaries by layer, state and fuel |
| `analysis/population_v2.py` | WorldPop 2024 residents within 1 km (and other buffers) of changing hotspots, nearest-category assignment and union counts |
| `analysis/projection_v2.py` | Linear projection of significant trends to 2034 and 2044, projected new hotspots, newly exposed facilities and residents |
| `analysis/summary_tables_v2.py` | Exposure by hotspot category with denominators (area, residents, SVI, land cover, facilities), Gulf-wide and by state |
| `analysis/svi_temporal_v2.py` | SVI percentile of hotspot pixels in seven SVI editions 2000-2022, change by category, correlation with the Gi* trend |
| `analysis/both_worsened_tracts.py` | Hotspot area in tracts with both a significant rising Gi* trend and a rising SVI percentile, pixel and tract level |
| `analysis/vw_exposure_v2.py` | Vulnerability-weighted exposure index by county (residents near historically hot pixels weighted by SVI) |
| `analysis/vw_exposure_changing_v2.py` | Same index restricted to the changing hotspot categories (Figure 6c) |
| `analysis/build_tables_and_supplement.py` | Tables 2 and 3 and the inputs of Tables 4 and 5 (CSV and markdown), copies of the supplementary tables of Supplementary Sections 1 to 6 |
| `analysis/manuscript_tables_derived.py` | Table 4 (area and land cover by category), Table 5 (energy by category), residents and SVI by category, Figure 6c table |
| `analysis/refresh_supplement_copies.py` | Copies the supplementary tables of Supplementary Sections 1 to 9 from their source outputs into `outputs_v2/supplement/` |
| **sensitivity_validation/** | |
| `sensitivity_validation/seasonal_frequency_maps.py` | Annual frequency from June-November and from December-May only (season test) |
| `sensitivity_validation/obs_only_frequency_maps.py` | Annual frequency from actually observed days only, using the DLR observation layer |
| `sensitivity_validation/obsonly_compare.py` | Observed-days-only against gap-filled classification and trends, 2003-2022, and observed days by county and year |
| `sensitivity_validation/season_sensitivity_summary.py` | Season classifications against the annual classification, by state (Supplementary Table 4) |
| `sensitivity_validation/low_obs_year_sensitivity.py` | Pixel trends after dropping each pixel's three least-observed years (Supplementary Table 3) |
| `sensitivity_validation/trend_sensitivity_v2.py` | Start- and end-year sensitivity of the pixel trends and the classification (Supplementary Tables 13 and 14) |
| `sensitivity_validation/reliability_analysis.py` | Share of observed days from the DLR reliability layers, by state, year and county, and its trend (Supplementary Table 1, Supplementary Figures 1 and 2) |
| `sensitivity_validation/check_2023.py` | Daily and monthly water fraction by state 2003-2024 and the 2021-2024 monthly anomalies (2023 defect, Supplementary Table 6) |
| `sensitivity_validation/map_2023_anomaly.py` | Per-pixel map of the 2023 (and 2024) frequency anomaly with MODIS tile boundaries |
| `sensitivity_validation/la_decrease_context.py` | Land cover and baseline frequency of significantly trending pixels (Supplementary Table 10), state-mean frequency series |
| `sensitivity_validation/la_conversion_crosstab.py` | Louisiana cross-tabulation of mean frequency in 2003-2007 against 2020-2024 (Supplementary Table 11) |
| `sensitivity_validation/developed_cover_check.py` | Residents and facilities near changing hotspots after removing pixels with at least 50% developed cover |
| `sensitivity_validation/download_jrc_monthly.sh` | Downloads the JRC Global Surface Water monthly history tiles of the study area, 2003-2021 |
| `sensitivity_validation/jrc_monthly_frequency.py` | Yearly water frequency from JRC monthly data on the GWP grid, trends and comparison with GWP (Supplementary Tables 15 and 16, Supplementary Figure 7) |
| `sensitivity_validation/glad_comparison.py` | GLAD surface-water dynamics class shares on the GWP grid against the GWP trends (Supplementary Table 17) |
| `sensitivity_validation/imagery_validation.py` | Stratified sample of hotspot pixels and their Sentinel-2, NAIP and Sentinel-1 checks (subcommands sample, s2, naip, s1, summarize) |
| `sensitivity_validation/sentinel2_paired_summary.py` | Paired Sentinel-2 water fraction on GWP water and non-water dates per pixel and stratum, with NAIP values |
| `sensitivity_validation/sentinel1_summary.py` | Sentinel-1 agreement with GWP by date type, MODIS observation and stratum, pixel bootstrap intervals (Supplementary Tables 20 and 21) |
| **figures/** | |
| `figures/mapstyle.py` | Shared paths, fonts, colours, map furniture and NAIP background for all figure scripts |
| `figures/final_fig02.py` | Figure 2 (analysis workflow) |
| `figures/final_figures.py` | Figures 3 to 16 and the numbers quoted in their captions |
| `figures/final_supp_figures.py` | Supplementary Figures 1 to 11 |
| `figures/supp_figure_files.py` | File names and internal numbers of the supplementary figures (Supplementary Figures 1 to 11) |

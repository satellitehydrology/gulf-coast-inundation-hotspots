# Code for "Where Coastal Inundation Is Changing and Who It Threatens Along the U.S. Gulf Coast"

A. Rostami, H. Lee, T. L. T. Du, A. L. Beck (University of Houston). Manuscript submitted to npj Natural Hazards.

## What the code does

The scripts compute annual inundation frequency from the daily DLR Global WaterPack (GWP) water maps for 54 coastal
counties and parishes of the U.S. Gulf Coast (2003-2024, with 2023 excluded because the GWP product is defective in that
year), identify emerging inundation hotspots with the Getis-Ord Gi* statistic and the Mann-Kendall trend test of the
annual Gi* z-scores, estimate pixel-level trends in inundation frequency and project them to 2044, and overlay
the hotspots with land cover (NOAA C-CAP), population (WorldPop), social vulnerability (CDC/ATSDR SVI) and energy
infrastructure (HIFLD). Further scripts test the results for sensitivity to the time window, the season, gap filling,
low-observation years and developed land cover, compare the trends with two Landsat products (JRC Global Surface Water,
GLAD surface-water dynamics), validate a stratified sample of hotspot pixels against Sentinel-2, NAIP and Sentinel-1
imagery, and draw the figures and tables of the paper and its Supplementary Information.

## Data

No data are included in this repository. All inputs are public and must be downloaded from the providers:

| Dataset | Use | Source |
|---|---|---|
| DLR Global WaterPack (GWP), daily water maps, daily observation layer, annual reliability layer | inundation frequency, observation checks | https://geoservice.dlr.de/web/datasets/globalwaterpack |
| NOAA Coastal Change Analysis Program (C-CAP) regional land cover 2021 | land cover of the hotspots | https://coast.noaa.gov/digitalcoast/data/ccapregional.html |
| WorldPop 2024 constrained population, 100 m | exposed residents | https://www.worldpop.org |
| CDC/ATSDR Social Vulnerability Index, editions 2000, 2010, 2014, 2016, 2018, 2020, 2022 | social vulnerability | https://www.atsdr.cdc.gov/placeandhealth/svi/ |
| HIFLD energy infrastructure (refineries, petroleum terminals, natural gas processing plants, LNG terminals, Strategic Petroleum Reserve sites, power plants) | energy exposure | https://portal.datarescueproject.org/offices/homeland-infrastructure-foundation-level-data-hifld/ |
| U.S. Census TIGER/Line county and census tract boundaries | study counties, tract geometry of the SVI editions | https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html |
| JRC Global Surface Water, monthly water history v1.4 | independent Landsat trends | https://global-surface-water.appspot.com |
| GLAD global surface-water dynamics 1999-2021 | independent Landsat change classes | https://glad.umd.edu/dataset/global-surface-water-dynamics |
| Sentinel-2 Level-2A | image validation | AWS Earth Search STAC (https://earth-search.aws.element84.com/v1) |
| Sentinel-1 radiometrically terrain-corrected (RTC) and NAIP orthoimagery | image validation, site-map backgrounds | Microsoft Planetary Computer (https://planetarycomputer.microsoft.com) |

The DLR quality layers and the JRC monthly tiles are downloaded by `analysis/download_dlr_layers.py` and
`sensitivity_validation/download_jrc_monthly.sh`. GLAD, Sentinel-2, Sentinel-1 and NAIP data are read over HTTP by the
scripts that use them. The other inputs are placed by hand in one data root folder.

### Data root

All scripts read and write below one root folder, set with the environment variable `GULF_HOTSPOT_ROOT`
(default: `data_root/` next to the code folders). Expected layout of the inputs:

```
<root>/
  GWP_data/gulf_coast_daily/YYYY/MM/DD/GWP.OSWF.DAILY.YYYYMMDD.v1.tif   daily GWP water maps clipped to the study window
                                                                        (8548 x 3263 pixels of 1/480 degree, -98.0604 to -80.2521 E, 24.5229 to 31.3208 N), 2003-2024
  GWP_data/by_county/<County>_<ST>.zarr      initial county cubes: water (time, y, x, values 0/1 and 255 = no data), lat, lon, mask
                                             (county polygon), time. They define the county grids and masks (see Notes)
  coastal_county/coastal_county.shp          the 54 study counties (TIGER/Line, fields STATEFP and NAME)
  ccap_coastal_county/ccap_coastal_county.tif  C-CAP 2021 land cover clipped to the study counties (EPSG:4326)
  worldpop_2024_gulf54_100m.tif              WorldPop 2024 constrained 100 m population clipped to the study counties
  coastal_county_svi/SVI_<year>_US.csv       SVI tables of the seven editions
  coastal_county_svi/tracts_2000_gulf.gpkg, tracts_2010_gulf.gpkg, SVI2022_coastal_tracts.gpkg   tract geometries
  Energy_infrastructure/petroleum_refineries.geojson, pol_terminals.geojson, ngp_plants.geojson, lng.geojson,
                        spr.geojson, power_plants.geojson
```

Folders written by the code (and read by later stages):

| Folder | Written by | Content |
|---|---|---|
| `obs_layers/` | `download_dlr_layers.py` | DLR daily observation and annual reliability layers |
| `data/by_county_v2/` | `rebuild_county_cubes.py` | county cubes rebuilt from the daily GeoTIFFs |
| `data/jrc_monthly/` | `download_jrc_monthly.sh` | JRC monthly water history tiles |
| `data/tiles_cache/` | `figures/mapstyle.py` | cached NAIP mosaics of the site maps |
| `outputs_v2/annual_frequency*/` | frequency-map scripts | annual (and seasonal, observed-only) frequency maps |
| `outputs_v2/EHA/` | `eha_v2.py`, `summarize_eha.py` | hotspot classification per county and area tables |
| `outputs_v2/pixel_trends/` | `pixel_trends_v2.py` | pixel-level trends |
| `outputs_v2/slope_products/` | `slope_products_v2.py` | all-pixel slope tables and figures |
| `outputs_v2/exposure/classification/` | exposure and projection scripts | land cover, SVI, population, energy, projection, SVI over time, vulnerability-weighted index, summary tables |
| `outputs_v2/sensitivity/` | sensitivity and comparison scripts | sensitivity runs, JRC and GLAD comparisons, 2023 checks |
| `outputs_v2/reliability/` | `reliability_analysis.py` | observation availability |
| `outputs_v2/validation_imagery/` | image-validation scripts | validation sample, image checks and summaries |
| `outputs_v2/tables/`, `outputs_v2/supplement/` | table scripts | tables of the paper and of the Supplementary Information |
| `final/figures/`, `final/supplement/`, `final/work/` | figure scripts | Figures 2-16, supplementary figures, numbers quoted in captions |

The stage-by-stage inputs and outputs are listed in `RUN_ORDER.md`.

## Main method parameters

| Parameter | Value |
|---|---|
| Annual maps | 21 annual inundation-frequency maps, 2003-2022 and 2024 (2023 excluded, `EXCLUDE_YEARS=2023`). Frequency = % of days in the year classified as water |
| Grid and areas | native GWP grid of 1/480 degree. Every area is the sum of the true (geodesic) area of each pixel, 0.046-0.049 km2 (`analysis/pixel_area.py`) |
| Gi* | 7 x 7 pixel window, county-wide mean and standard deviation, hotspot z >= 1.96, cold spot z <= -1.96 |
| Trend test | Mann-Kendall with tie correction and the Yue and Wang (2004) effective-sample-size correction for lag-1 autocorrelation, p < 0.05, Sen's slope, no magnitude threshold |
| Hotspot categories | ESRI emerging-hotspot categories (90% of years = 19 of 21 maps), Persistent Hot Spot override for permanent water (mean frequency >= 90% and hotspot in >= 90% of years) |
| Population exposure | WorldPop 2024 residents within 1 km of a changing hotspot pixel |
| Facility exposure | facility within 1.5 km of a changing hotspot pixel |
| Projection | significant pixel trends extended linearly from the 2003-2024 baseline to 2044 |

## Code layout

```
analysis/                processing, hotspot analysis, trends, exposure, projection, tables
sensitivity_validation/  time windows, seasons, observed days only, low-observation years, reliability, 2023 checks,
                         JRC and GLAD comparisons, Sentinel-2 / NAIP / Sentinel-1 validation, developed-cover check,
                         Louisiana cross-tabulation
figures/                 Figures 2-16, supplementary figures, shared style module
environment.yml          software environment
RUN_ORDER.md             stages in dependency order, commands, outputs, figure and table sources
MANIFEST.md              one line per file
```

Scripts in `sensitivity_validation/` import shared modules (`eha_v2`, `pixel_area`, `energy_v2`,
`exposure_landcover_svi_v2`) from `analysis/` through a `sys.path` line at the top of the script. Scripts are run with
the repository as the working directory (`python analysis/eha_v2.py`, etc.).

## Software environment

Python 3.10 with numpy, pandas, scipy, matplotlib, geopandas, shapely, pyproj, pyogrio, rasterio (GDAL), zarr 2,
numcodecs, xarray and requests. The exact versions are in `environment.yml`.

```
conda env create -f environment.yml
conda activate gulf-hotspots
```

The `zarr` 2 API is used (`zarr.DirectoryStore`, `zarr.Blosc`), so zarr 3 will not work. The package
`planetary-computer` is optional (`figures/mapstyle.py` falls back to the public signing endpoint). The figures use Times
New Roman when it is installed and Liberation Serif or DejaVu Serif otherwise. Several steps read remote data over HTTP
(DLR, JRC, GLAD, AWS Earth Search, Microsoft Planetary Computer) and need an internet connection.

## How to run

Set the data root and run the stages in the order given in `RUN_ORDER.md`:

```
export GULF_HOTSPOT_ROOT=/path/to/data_root
export EXCLUDE_YEARS=2023
python analysis/rebuild_county_cubes.py --workers 12
# continue with the stages listed in RUN_ORDER.md
```

## Notes

- Figure 1 (study area map) is not produced by this code.
- The initial county cubes (`GWP_data/by_county/`) and the clipping of the daily GWP maps to the study window were made in
  an earlier extraction step that is not part of this repository. `rebuild_county_cubes.py` takes the county grids and
  masks from these cubes and rebuilds the daily water arrays from the daily GeoTIFFs.
- Output folder and script names (for example `outputs_v2`, `by_county_v2`, `validation_imagery`, the `_v2` suffix of
  several scripts) are internal names kept so that the scripts and their outputs stay consistent.
- Some output file names keep internal codes such as `S1_` or `FigS8-1`; the corresponding items of the paper are listed in `RUN_ORDER.md`.

## License

MIT License, see `LICENSE`.

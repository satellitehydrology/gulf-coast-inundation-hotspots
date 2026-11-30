"""Social vulnerability over time around the hotspots (paper Results, Community exposure and social vulnerability; Figure 8, Supplementary Section 9).

Each pixel of the main EHA classification takes the overall SVI percentile (RPL_THEMES) of the census tract containing its
centre in each of the seven CDC/ATSDR SVI editions (2000, 2010, 2014, 2016, 2018, 2020, 2022), using the tract boundaries of
the corresponding census. Outputs (<root>/outputs_v2/exposure/classification/svi_temporal/): pixels_svi_timeseries.csv,
svi_change_by_category.csv, svi_first_last_by_category.csv, trend_vs_dsvi_correlation.csv, spearman_populations.csv,
tract_both_worsened.gpkg and figures; also <root>/outputs_v2/supplement/S9_spearman_populations.csv."""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import geopandas as gpd
import xarray as xr

from scipy.stats import theilslopes, spearmanr, pearsonr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import os
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Per-county EHA results (one zarr store per county, written by eha_v2.py; the main classification is read).
EHA_RESULTS_PATH = Path(f"{GULF_ROOT}/outputs_v2/EHA")

# Everything this script creates goes here.
TSVI_OUTPUT_PATH = Path(f"{GULF_ROOT}/outputs_v2/exposure/classification/svi_temporal")
TSVI_OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# The seven SVI editions we use, earliest -> latest.
SVI_YEARS = [2000, 2010, 2014, 2016, 2018, 2020, 2022]
YEAR_FIRST = 2000
YEAR_LAST = 2022

# Hotspot categories that count as "emerging" for the share-rising statistic.
EMERGING_CATEGORIES = ["New Hot Spot", "Intensifying Hot Spot"]

# 'csv'     -> read SVI value per tract from the published CSV, then attach tract
#              geometry from TRACT_GEOM (robust, no spatial file needed for value)
# 'spatial' -> read SVI value directly from the published tract GeoPackage/SHP
SVI_MODE = "csv"

# Where the published SVI CSVs live.
SVI_CSV_DIR = Path(f"{GULF_ROOT}/coastal_county_svi")

# No-data sentinel used throughout the SVI products.
SVI_NODATA = -999

# Common working CRS (metric) for the point-in-polygon joins and the maps.
WORK_CRS = "EPSG:5070"  # CONUS Albers Equal Area

# The SVI editions do not agree on column names or FIPS granularity:
#   * 2000 edition      : header row index 1, overall theme column 'RPL_THEMES',
#                         tract/county id in 'STCNTY'
#   * 2010 edition      : theme column 'R_PL_THEMES', id in 'STCOFIPS'
#   * 2014-2022 editions: theme column 'RPL_THEMES', id in 'STCNTY'
#
# 'svi_col'    -> the overall (all-themes) vulnerability percentile column
# 'fips_col'   -> the GEOID column we merge on
# 'county_col' -> the 5-digit county FIPS column (for county-level roll-ups)
# 'vintage'    -> which census tract boundary vintage this edition aligns to
SVI_CSV = {
    2000: dict(csv=SVI_CSV_DIR / "SVI_2000_US.csv",      header=1, svi_col="RPL_THEMES",  fips_col="FIPS", county_col="STCNTY",   vintage=2000),
    2010: dict(csv=SVI_CSV_DIR / "SVI_2010_US.csv",      header=0, svi_col="R_PL_THEMES", fips_col="FIPS", county_col="STCOFIPS", vintage=2010),
    2014: dict(csv=SVI_CSV_DIR / "SVI_2014_US.csv",      header=0, svi_col="RPL_THEMES",  fips_col="FIPS", county_col="STCNTY",   vintage=2010),
    2016: dict(csv=SVI_CSV_DIR / "SVI_2016_US.csv",      header=0, svi_col="RPL_THEMES",  fips_col="FIPS", county_col="STCNTY",   vintage=2010),
    2018: dict(csv=SVI_CSV_DIR / "SVI_2018_US.csv",      header=0, svi_col="RPL_THEMES",  fips_col="FIPS", county_col="STCNTY",   vintage=2010),
    2020: dict(csv=SVI_CSV_DIR / "SVI_2020_US.csv",      header=0, svi_col="RPL_THEMES",  fips_col="FIPS", county_col="STCNTY",   vintage=2020),
    2022: dict(csv=SVI_CSV_DIR / "SVI_2022_US.csv",      header=0, svi_col="RPL_THEMES",  fips_col="FIPS", county_col="STCNTY",   vintage=2020),
}

# Census tract geometry per vintage. The 2020-vintage layer is the coastal-tract
# GeoPackage also used by the other exposure scripts (geoid column 'FIPS').
TRACT_GEOM = {
    2000: dict(path=SVI_CSV_DIR / "tracts_2000_gulf.gpkg",        geoid_col="GEOID"),
    2010: dict(path=SVI_CSV_DIR / "tracts_2010_gulf.gpkg",        geoid_col="GEOID"),
    2020: dict(path=SVI_CSV_DIR / "SVI2022_coastal_tracts.gpkg",  geoid_col="FIPS"),
}

# Map a requested SVI edition year to the tract vintage it aligns to.
YEAR_TO_VINTAGE = {y: SVI_CSV[y]["vintage"] for y in SVI_YEARS}

def _clean_svi(series):
    """Coerce an SVI column to float and turn the -999 sentinel (and anything
    outside the valid 0-1 percentile range) into NaN."""
    s = pd.to_numeric(series, errors="coerce")
    s = s.where(s != SVI_NODATA)
    s = s.where((s >= 0.0) & (s <= 1.0))
    return s


def _read_svi_csv(year):
    """Return a tidy DataFrame [geoid, county_fips, svi] for one SVI edition."""
    cfg = SVI_CSV[year]
    df = pd.read_csv(cfg["csv"], header=cfg["header"], dtype=str, low_memory=False)
    # Normalize to a predictable schema.
    out = pd.DataFrame()
    out["geoid"] = df[cfg["fips_col"]].astype(str).str.strip().str.zfill(11)
    out["county_fips"] = df[cfg["county_col"]].astype(str).str.strip().str.zfill(5)
    out["svi"] = _clean_svi(df[cfg["svi_col"]])
    out = out.dropna(subset=["geoid"])
    return out


def build_svi_layer_csv(year, study_fips):
    """Build a per-year SVI polygon layer (GeoDataFrame) by joining the published
    SVI CSV value onto the tract geometry of the matching vintage, restricted to
    the study counties."""
    svi = _read_svi_csv(year)
    svi = svi[svi["county_fips"].isin(study_fips)].copy()

    vintage = YEAR_TO_VINTAGE[year]
    tg = TRACT_GEOM[vintage]
    tracts = gpd.read_file(tg["path"])
    geoid_col = tg["geoid_col"]
    tracts = tracts.rename(columns={geoid_col: "geoid"})
    tracts["geoid"] = tracts["geoid"].astype(str).str.strip().str.zfill(11)

    layer = tracts.merge(svi[["geoid", "svi"]], on="geoid", how="inner")
    layer = layer[["geoid", "svi", "geometry"]].copy()
    layer = layer.to_crs(WORK_CRS)
    return layer


def build_svi_layer_spatial(year, study_fips):
    """Alternative builder that reads the SVI value straight from a published
    tract GeoPackage/shapefile for the matching vintage. Kept for parity with
    SVI_MODE='spatial'; build_svi_layer_csv is the default path."""
    vintage = YEAR_TO_VINTAGE[year]
    tg = TRACT_GEOM[vintage]
    cfg = SVI_CSV[year]
    gdf = gpd.read_file(tg["path"])
    gdf = gdf.rename(columns={tg["geoid_col"]: "geoid"})
    gdf["geoid"] = gdf["geoid"].astype(str).str.strip().str.zfill(11)
    if cfg["svi_col"] in gdf.columns:
        gdf["svi"] = _clean_svi(gdf[cfg["svi_col"]])
    else:
        # Fall back to the CSV value if the geometry file lacks the column.
        svi = _read_svi_csv(year)[["geoid", "svi"]]
        gdf = gdf.merge(svi, on="geoid", how="left")
    cfips = gdf["geoid"].str[:5]
    gdf = gdf[cfips.isin(study_fips)].copy()
    return gdf[["geoid", "svi", "geometry"]].to_crs(WORK_CRS)


def build_svi_layer(year, study_fips):
    if SVI_MODE == "spatial":
        return build_svi_layer_spatial(year, study_fips)
    return build_svi_layer_csv(year, study_fips)

def study_county_fips():
    """Return the set of 5-digit county FIPS codes for which an EHA zarr exists.
    Each store is named '{county_id}_eha.zarr'; the county FIPS is recovered from
    the store's attributes (preferred) or inferred downstream from the name."""
    fips = set()
    for store in sorted(EHA_RESULTS_PATH.glob("*_eha.zarr")):
        try:
            ds = xr.open_zarr(store)
        except Exception:
            continue
        cf = ds.attrs.get("county_fips") or ds.attrs.get("STCNTY") or ds.attrs.get("fips")
        if cf is not None:
            fips.add(str(cf).zfill(5))
        ds.close()
    return fips


def load_eha_full(store):
    """Open one county EHA zarr and return a flat DataFrame of its valid pixels
    with classification, trend slope/pvalue, lon, lat."""
    ds = xr.open_zarr(store)

    classification = ds["classification"].values
    trend_slope = ds["trend_slope"].values
    trend_pvalue = ds["trend_pvalue"].values
    lon = ds["lon"].values
    lat = ds["lat"].values
    mask = ds["mask"].values.astype(bool) if "mask" in ds else np.ones_like(trend_slope, dtype=bool)

    # Build a 2D lon/lat grid if the coords are 1D.
    if lon.ndim == 1 and lat.ndim == 1 and classification.ndim == 2:
        lon2d, lat2d = np.meshgrid(lon, lat)
    else:
        lon2d, lat2d = lon, lat

    county_id = ds.attrs.get("county_id", store.stem.replace("_eha", ""))
    county_fips = ds.attrs.get("county_fips") or ds.attrs.get("STCNTY") or ds.attrs.get("fips")
    ds.close()

    flat = pd.DataFrame({
        "county_id": county_id,
        "county_fips": (str(county_fips).zfill(5) if county_fips is not None else None),
        "classification": np.asarray(classification).ravel(),
        "trend_slope": np.asarray(trend_slope).ravel().astype(float),
        "trend_pvalue": np.asarray(trend_pvalue).ravel().astype(float),
        "lon": np.asarray(lon2d).ravel().astype(float),
        "lat": np.asarray(lat2d).ravel().astype(float),
        "mask": np.asarray(mask).ravel().astype(bool),
    })

    # Keep only real, classified, in-mask pixels.
    flat = flat[flat["mask"]]
    flat = flat[flat["classification"].astype(str).str.len() > 0]
    flat = flat[np.isfinite(flat["lon"]) & np.isfinite(flat["lat"])]
    flat = flat.reset_index(drop=True)
    return flat


def pixels_to_points(flat):
    """Turn the flat pixel DataFrame into a GeoDataFrame of points in WORK_CRS."""
    gdf = gpd.GeoDataFrame(
        flat.copy(),
        geometry=gpd.points_from_xy(flat["lon"], flat["lat"]),
        crs="EPSG:4326",
    )
    return gdf.to_crs(WORK_CRS)

def join_pixel_svi_timeseries(points, svi_layers):
    """For a GeoDataFrame of pixel points, attach the SVI value of the containing
    tract for every requested edition. Returns a DataFrame with one 'svi_{year}'
    column per edition plus the pixel attributes.

    The spatial join reorders rows, so we reset the index first and re-align the
    joined SVI back onto the original pixel order with .reindex before assigning.
    """
    out = points.copy().reset_index(drop=True)

    for year, layer in svi_layers.items():
        joined = gpd.sjoin(
            out[["geometry"]].reset_index(drop=True),
            layer[["svi", "geometry"]],
            how="left",
            predicate="within",
        )
        # A point on a tract boundary can match more than one polygon; keep the
        # first match per pixel so the result lines up 1:1 with 'out'.
        joined = joined[~joined.index.duplicated(keep="first")]
        out[f"svi_{year}"] = joined["svi"].reindex(out.index).values

    return pd.DataFrame(out.drop(columns="geometry"))

def add_dsvi(pix):
    """Add first/last SVI and delta-SVI columns (last minus first edition)."""
    pix = pix.copy()
    pix["svi_first"] = pix[f"svi_{YEAR_FIRST}"]
    pix["svi_last"] = pix[f"svi_{YEAR_LAST}"]
    pix["dsvi"] = pix["svi_last"] - pix["svi_first"]
    return pix


def pixel_theilsen(pix):
    """Fit a Theil-Sen slope of SVI versus edition year for each pixel across all
    available editions. Returns the slope (SVI percentile change per year); used
    as a robust alternative to the simple last-minus-first delta."""
    years = np.array(SVI_YEARS, dtype=float)
    cols = [f"svi_{y}" for y in SVI_YEARS]
    arr = pix[cols].to_numpy(dtype=float)

    slopes = np.full(arr.shape[0], np.nan)
    for i in range(arr.shape[0]):
        y = arr[i]
        ok = np.isfinite(y)
        if ok.sum() >= 3:
            try:
                slopes[i] = theilslopes(y[ok], years[ok])[0]
            except Exception:
                slopes[i] = np.nan
    pix = pix.copy()
    pix["svi_slope"] = slopes
    return pix


def category_change_table(pix):
    """Summarize delta-SVI by hotspot category and compute the share of each
    category's area whose SVI rose over the record."""
    g = pix.dropna(subset=["dsvi"]).groupby("classification")
    tbl = g["dsvi"].agg(
        n_pixels="count",
        dsvi_mean="mean",
        dsvi_median="median",
        dsvi_std="std",
    ).reset_index()
    rose = g.apply(lambda d: float((d["dsvi"] > 0).mean())).rename("share_svi_rose")
    tbl = tbl.merge(rose, on="classification", how="left")
    tbl = tbl.sort_values("dsvi_mean", ascending=False).reset_index(drop=True)
    return tbl


def emerging_share_rising(pix):
    """Share of New/Intensifying hotspot area whose SVI rose over the record."""
    em = pix[pix["classification"].isin(EMERGING_CATEGORIES)].dropna(subset=["dsvi"])
    if len(em) == 0:
        return np.nan, 0
    return float((em["dsvi"] > 0).mean()), int(len(em))


def correlation(pix):
    """Spearman and Pearson correlation between the pixel inundation trend
    (trend_slope) and delta-SVI."""
    d = pix.dropna(subset=["trend_slope", "dsvi"])
    if len(d) < 10:
        return dict(n=len(d), spearman_r=np.nan, spearman_p=np.nan,
                    pearson_r=np.nan, pearson_p=np.nan)
    sr, sp = spearmanr(d["trend_slope"], d["dsvi"])
    pr, pp = pearsonr(d["trend_slope"], d["dsvi"])
    return dict(n=int(len(d)), spearman_r=float(sr), spearman_p=float(sp),
                pearson_r=float(pr), pearson_p=float(pp))


def both_worsened(pix, sig_alpha=0.05):
    """Flag pixels where BOTH the inundation trend is significantly increasing
    AND the SVI rose, then roll up to census tracts (tracts where any such pixel
    exists, with the count and share)."""
    pix = pix.copy()
    pix["trend_up"] = (pix["trend_slope"] > 0) & (pix["trend_pvalue"] < sig_alpha)
    pix["svi_up"] = pix["dsvi"] > 0
    pix["both_up"] = pix["trend_up"] & pix["svi_up"]

    # Attach tract GEOID via the 2020-vintage (latest) layer for mapping.
    return pix

def _use_times():
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
    plt.rcParams["mathtext.fontset"] = "stix"


def fig_change_by_category(tbl, out_png):
    """Bar chart of mean delta-SVI by hotspot category."""
    _use_times()
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    order = tbl.sort_values("dsvi_mean")
    colors = ["#b2182b" if v > 0 else "#2166ac" for v in order["dsvi_mean"]]
    ax.barh(order["classification"], order["dsvi_mean"], color=colors,
            edgecolor="black", linewidth=0.4)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Mean change in SVI percentile, 2000 to 2022")
    ax.set_ylabel("")
    ax.set_title("Change in social vulnerability by hotspot category")
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def fig_trend_vs_dsvi(pix, corr, out_png):
    """Scatter of inundation trend (Sen's slope of Gi* z) versus delta-SVI."""
    _use_times()
    d = pix.dropna(subset=["trend_slope", "dsvi"])
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=200)
    ax.scatter(d["trend_slope"], d["dsvi"], s=4, alpha=0.25,
               color="#4d4d4d", edgecolors="none")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.axvline(0, color="black", linewidth=0.6)
    ax.set_xlabel("Inundation trend (Sen's slope of annual Gi* z-score)")
    ax.set_ylabel("Change in SVI percentile, 2000 to 2022")
    txt = f"Spearman rho = {corr['spearman_r']:.3f} (p = {corr['spearman_p']:.3g}), n = {corr['n']:,}"
    ax.set_title("Inundation trend versus change in vulnerability")
    ax.text(0.02, 0.98, txt, transform=ax.transAxes, va="top", ha="left", fontsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def fig_both_worsened_map(tract_gdf, out_png):
    """Map of census tracts where inundation trend and SVI both worsened."""
    _use_times()
    fig, ax = plt.subplots(figsize=(8.0, 5.2), dpi=200)
    base = tract_gdf
    base.plot(ax=ax, color="#f0f0f0", edgecolor="#cccccc", linewidth=0.2)
    hot = base[base["both_up_any"]]
    hot.plot(ax=ax, color="#b2182b", edgecolor="#7f0000", linewidth=0.2)
    ax.set_axis_off()
    ax.set_title("Tracts where inundation trend and SVI both increased")
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)

def tract_both_worsened_layer(points, pix_both, study_fips):
    """Roll the per-pixel both_up flag up to the latest-vintage tract polygons so
    we can map it. Returns a GeoDataFrame restricted to study counties."""
    tg = TRACT_GEOM[2020]
    tracts = gpd.read_file(tg["path"]).rename(columns={tg["geoid_col"]: "geoid"})
    tracts["geoid"] = tracts["geoid"].astype(str).str.strip().str.zfill(11)
    tracts = tracts.to_crs(WORK_CRS)
    tracts = tracts[tracts["geoid"].str[:5].isin(study_fips)].copy()

    pts = points.copy().reset_index(drop=True)
    pts["both_up"] = pix_both["both_up"].reindex(pts.index).fillna(False).values

    j = gpd.sjoin(pts[["both_up", "geometry"]], tracts[["geoid", "geometry"]],
                  how="left", predicate="within")
    roll = j.groupby("geoid")["both_up"].agg(n_both="sum", n_pix="count").reset_index()
    roll["share_both"] = roll["n_both"] / roll["n_pix"]
    roll["both_up_any"] = roll["n_both"] > 0

    out = tracts.merge(roll, on="geoid", how="left")
    out["both_up_any"] = out["both_up_any"].fillna(False)
    out["n_both"] = out["n_both"].fillna(0).astype(int)
    out["n_pix"] = out["n_pix"].fillna(0).astype(int)
    return out

def main():
    print("[T9] study counties from EHA zarrs ...")
    study_fips = study_county_fips()

    # Load every county's pixels.
    print("[T9] loading EHA pixels ...")
    frames = []
    for store in sorted(EHA_RESULTS_PATH.glob("*_eha.zarr")):
        try:
            frames.append(load_eha_full(store))
        except Exception as e:
            print(f"   skip {store.name}: {e}")
    flat = pd.concat(frames, ignore_index=True)
    # Fall back to pixel-derived county set if attrs were missing; then to the 2020 coastal tract layer (54 counties).
    if not study_fips:
        study_fips = set(flat["county_fips"].dropna().unique())
    if not study_fips:
        _t = gpd.read_file(TRACT_GEOM[2020]["path"])
        study_fips = set(_t[TRACT_GEOM[2020]["geoid_col"]].astype(str).str.strip().str.zfill(11).str[:5].unique())
        print(f"   study counties from the 2020 coastal tract layer: {len(study_fips)}")
    print(f"   {len(flat):,} pixels across {flat['county_id'].nunique()} counties")

    points = pixels_to_points(flat)

    # Build the seven SVI layers once.
    print("[T9] building SVI layers for", SVI_YEARS)
    svi_layers = {y: build_svi_layer(y, study_fips) for y in SVI_YEARS}

    # Join and derive.
    print("[T9] joining pixel x SVI time series ...")
    PIX = join_pixel_svi_timeseries(points, svi_layers)
    PIX = add_dsvi(PIX)
    PIX = pixel_theilsen(PIX)

    # ---- OUTPUT (1): change by category + share rising ----
    tbl = category_change_table(PIX)
    share_rise, n_em = emerging_share_rising(PIX)
    tbl.to_csv(TSVI_OUTPUT_PATH / "svi_change_by_category.csv", index=False)
    print(f"[T9] share of New/Intensifying area whose SVI rose: "
          f"{share_rise:.1%} (n={n_em:,})")

    # ---- OUTPUT (2): correlation + both-worsened map ----
    corr = correlation(PIX)
    pd.DataFrame([corr]).to_csv(TSVI_OUTPUT_PATH / "trend_vs_dsvi_correlation.csv", index=False)
    print(f"[T9] trend vs dSVI: Spearman rho={corr['spearman_r']:.3f} "
          f"(p={corr['spearman_p']:.3g}), n={corr['n']:,}")

    # Spearman of the Gi* trend slope against the SVI percentile change for two pixel populations (all pixels with a
    # trend value, and hotspot pixels with SVI data), written next to each other; supplement file S9_spearman_populations.csv (Supplementary Table 25)
    VAR = "Gi* trend slope vs SVI percentile change 2000-2022"
    allp = PIX.dropna(subset=["trend_slope", "dsvi"]); hotp = allp[allp["classification"].astype(str).str.endswith("Hot Spot")]
    sp_rows = [dict(population="all pixels with a trend value and SVI data", n=int(len(allp)), rho=float(spearmanr(allp["trend_slope"], allp["dsvi"])[0]), variable=VAR),
               dict(population="hotspot pixels (all hot categories) with SVI data", n=int(len(hotp)), rho=float(spearmanr(hotp["trend_slope"], hotp["dsvi"])[0]), variable=VAR)]
    spdf = pd.DataFrame(sp_rows); spdf.to_csv(TSVI_OUTPUT_PATH / "spearman_populations.csv", index=False)
    SUPP = Path(f"{GULF_ROOT}/outputs_v2/supplement"); spdf.to_csv(SUPP / "S9_spearman_populations.csv", index=False)
    print("[T9] Spearman by population:"); print(spdf.to_string(index=False))
    # mean SVI in the first and last edition by category (source of Supplementary Table 23)
    d = PIX[PIX["mask"] == True]; fl = []
    for name, sel in [("New Hot Spot", d.classification == "New Hot Spot"), ("Intensifying Hot Spot", d.classification == "Intensifying Hot Spot"),
                      ("New+Intensifying", d.classification.isin(["New Hot Spot", "Intensifying Hot Spot"])), ("Persistent Hot Spot", d.classification == "Persistent Hot Spot"),
                      ("Diminishing Hot Spot", d.classification == "Diminishing Hot Spot"), ("Sporadic Hot Spot", d.classification == "Sporadic Hot Spot"),
                      ("all hot-spot pixels", d.classification.astype(str).str.contains("Hot Spot")), ("all study pixels", d.classification.notna())]:
        x = d[sel]; fl.append(dict(category=name, n=len(x), svi_first_mean=x.svi_first.mean(), svi_last_mean=x.svi_last.mean(), dsvi_mean=x.dsvi.mean(), dsvi_median=x.dsvi.median(), share_rose=(x.dsvi > 0).mean()))
    pd.DataFrame(fl).round(3).to_csv(TSVI_OUTPUT_PATH / "svi_first_last_by_category.csv", index=False)

    PIX_BOTH = both_worsened(PIX)
    tract_layer = tract_both_worsened_layer(points, PIX_BOTH, study_fips)
    tract_layer.to_file(TSVI_OUTPUT_PATH / "tract_both_worsened.gpkg", driver="GPKG")

    # ---- persist the full per-pixel table (CSV, NOT parquet) ----
    # NOTE: writing parquet in this environment triggers an ArrowKeyError
    # ("file scheme already registered"); CSV is used deliberately.
    PIX.to_csv(TSVI_OUTPUT_PATH / "pixels_svi_timeseries.csv", index=False)

    # ---- figures ----
    fig_change_by_category(tbl, TSVI_OUTPUT_PATH / "fig_svi_change_by_category.png")
    fig_trend_vs_dsvi(PIX, corr, TSVI_OUTPUT_PATH / "fig_trend_vs_dsvi.png")
    fig_both_worsened_map(tract_layer, TSVI_OUTPUT_PATH / "fig_both_worsened_map.png")

    print("[T9] done ->", TSVI_OUTPUT_PATH)

main()
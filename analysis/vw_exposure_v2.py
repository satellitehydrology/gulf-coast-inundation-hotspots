"""Vulnerability-weighted exposure index by county: WorldPop 2024 residents within 1 km of historically hot pixels
(all hot categories except Oscillating), weighted by the SVI 2022 percentile of their census tract.
Output: <root>/outputs_v2/exposure/classification/vw_exposure/. The variant restricted to the changing categories
(used in the paper, Figure 6c) is vw_exposure_changing_v2.py."""
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import geopandas as gpd
import xarray as xr

import rasterio
from rasterio.features import rasterize
from scipy.ndimage import binary_dilation

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

EHA_RESULTS_PATH = Path(f"{GULF_ROOT}/outputs_v2/EHA")
WORLDPOP_CROP = Path(f"{GULF_ROOT}/worldpop_2024_gulf54_100m.tif")
SVI_PATH = Path(f"{GULF_ROOT}/coastal_county_svi/SVI2022_coastal_tracts.gpkg")

VW_OUTPUT_PATH = Path(f"{GULF_ROOT}/outputs_v2/exposure/classification/vw_exposure")
VW_OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# 1 km buffer around observed-hotspot pixels (same as Figure 6a).
POP_BUFFER_M = 1000.0

# SVI no-data sentinel.
SVI_NODATA = -999

# The ESRI emerging-hotspot classes that mean "this location has been a hot spot
# at some point in the record" (i.e., historically hot). Oscillating Hot Spot is
# excluded because it alternates between significant hot and cold.
HISTORICAL_HOT_CLASSES = [
    "New Hot Spot",
    "Consecutive Hot Spot",
    "Intensifying Hot Spot",
    "Persistent Hot Spot",
    "Diminishing Hot Spot",
    "Sporadic Hot Spot",
    "Historical Hot Spot",
]

TOP_N = 15  # bars shown in the figure

# State colors for the figure (abbrev -> color).
STATE_COLORS = {
    "TX": "#1b9e77", "LA": "#d95f02", "MS": "#7570b3",
    "AL": "#e7298a", "FL": "#66a61e",
}

def load_worldpop():
    """Load the WorldPop 2024 100 m population raster and its grid metadata."""
    with rasterio.open(WORLDPOP_CROP) as src:
        pop = src.read(1).astype("float64")
        nodata = src.nodata
        if nodata is not None:
            pop[pop == nodata] = 0.0
        pop[~np.isfinite(pop)] = 0.0
        pop[pop < 0] = 0.0
        transform = src.transform
        crs = src.crs
        height, width = src.height, src.width
    return dict(pop=pop, transform=transform, crs=crs, height=height, width=width)


def _norm(s):
    """Normalize a county name for matching: lowercase, strip 'county'/'parish',
    drop non-alphanumerics."""
    s = str(s).lower()
    s = re.sub(r"\b(county|parish)\b", "", s)
    return re.sub(r"[^a-z0-9]", "", s)


def load_svi_and_mapping():
    """Read the SVI tract layer and build the robust name-based county->FIPS map.

    The EHA store ids look like 'Jackson_MS' or 'US_PETROLEUM_DEPOT__CONTINENTA'
    style compound names ending in a two-letter state code. We map
    '<STATE>|<normalized county name>' -> CNTY (5-digit STCNTY) using the SVI
    attribute table, which is exact and does not depend on where a centroid
    happens to land.
    """
    svi_gdf = gpd.read_file(SVI_PATH)

    # Clean the SVI value column (RPL_THEMES, overall percentile).
    svi_col = "RPL_THEMES" if "RPL_THEMES" in svi_gdf.columns else "RPL_THEMES_2022"
    svi_gdf["_svi"] = pd.to_numeric(svi_gdf[svi_col], errors="coerce")
    svi_gdf.loc[svi_gdf["_svi"] == SVI_NODATA, "_svi"] = np.nan
    svi_gdf.loc[(svi_gdf["_svi"] < 0) | (svi_gdf["_svi"] > 1), "_svi"] = np.nan

    # CNTY == 5-digit STCNTY county code in this layer.
    cnty_col = "CNTY" if "CNTY" in svi_gdf.columns else "STCNTY"
    svi_gdf["CNTY"] = svi_gdf[cnty_col].astype(str).str.strip().str.zfill(5)

    # Name-based key: '<ST_ABBR>|<normalized COUNTY name>'.
    svi_gdf["_nk"] = (
        svi_gdf["ST_ABBR"].astype(str).str.upper()
        + "|"
        + svi_gdf["COUNTY"].map(_norm)
    )
    _key2fips = dict(zip(svi_gdf["_nk"], svi_gdf["CNTY"]))

    def cid_to_fips(cid):
        """Map an EHA store id ('<Name>_<ST>') to its 5-digit county FIPS."""
        name, st = cid.rsplit("_", 1)
        return _key2fips.get(st.upper() + "|" + _norm(name.replace("_", " ")))

    return svi_gdf, cid_to_fips


def build_rasters(wp, svi_gdf):
    """Rasterize onto the WorldPop grid:
        svi_raster  -> tract SVI value per pixel
        cnty_raster -> integer county FIPS per pixel (0 = background)
    and precompute pop_x_svi (pop * svi) per pixel.
    """
    transform = wp["transform"]
    out_shape = (wp["height"], wp["width"])
    g = svi_gdf.to_crs(wp["crs"])

    # SVI value raster (float). NaN SVI tracts are left as the fill (-1 sentinel).
    svi_shapes = ((geom, val) for geom, val in zip(g.geometry, g["_svi"].fillna(-1.0)))
    svi_raster = rasterize(
        svi_shapes, out_shape=out_shape, transform=transform,
        fill=-1.0, dtype="float32", all_touched=False,
    ).astype("float64")
    svi_valid = svi_raster >= 0.0
    svi_raster[~svi_valid] = np.nan

    # County FIPS raster (int32). Encode the 5-digit FIPS as an integer.
    cnty_shapes = ((geom, int(fips)) for geom, fips in zip(g.geometry, g["CNTY"]))
    cnty_raster = rasterize(
        cnty_shapes, out_shape=out_shape, transform=transform,
        fill=0, dtype="int32", all_touched=False,
    )

    pop = wp["pop"]
    pop_svi = np.where(svi_valid, pop * svi_raster, 0.0)  # pop * svi per pixel
    pop_svivalid = np.where(svi_valid, pop, 0.0)          # pop where svi valid

    return dict(svi_raster=svi_raster, svi_valid=svi_valid,
                cnty_raster=cnty_raster, pop_svi=pop_svi,
                pop_svivalid=pop_svivalid)

def load_snap(store):
    """Open one EHA zarr and return the arrays needed to locate historical
    hotspot pixels: classification strings plus lon/lat and mask."""
    ds = xr.open_zarr(store)
    classification = np.asarray(ds["classification"].values)
    lon = np.asarray(ds["lon"].values)
    lat = np.asarray(ds["lat"].values)
    mask = np.asarray(ds["mask"].values).astype(bool) if "mask" in ds else None
    county_id = ds.attrs.get("county_id", store.stem.replace("_eha", ""))
    ds.close()

    if lon.ndim == 1 and lat.ndim == 1 and classification.ndim == 2:
        lon, lat = np.meshgrid(lon, lat)
    if mask is None:
        mask = np.ones(classification.shape, dtype=bool)
    return dict(county_id=county_id, classification=classification,
                lon=lon, lat=lat, mask=mask)


def historical_hot_target(snap):
    """Boolean array marking pixels that are historically hot (in any of the
    HISTORICAL_HOT_CLASSES) and inside the valid mask."""
    cls = snap["classification"].astype(str)
    hot = np.isin(cls, HISTORICAL_HOT_CLASSES)
    return hot & snap["mask"]


def dilate_to_buffer(target_mask_on_pop, buffer_px, buffer_px_ew=None):
    """Dilate a boolean mask (already on the WorldPop grid) by the buffer radius
    in pixels, using an approximately circular structuring element.
    buffer_px is the north-south radius in pixels and buffer_px_ew the east-west radius, which uses cos(latitude);
    the kernel is an ellipse in pixel units, i.e. a circle of POP_BUFFER_M on the ground."""
    if buffer_px <= 0:
        return target_mask_on_pop
    r = int(round(buffer_px)); rx = int(round(buffer_px_ew)) if buffer_px_ew is not None else r
    yy, xx = np.ogrid[-r:r + 1, -rx:rx + 1]
    struct = (yy / r) ** 2 + (xx / rx) ** 2 <= 1.0
    return binary_dilation(target_mask_on_pop, structure=struct)


def hot_pixels_to_pop_grid(snap, hot_mask, wp):
    """Map historically-hot EHA pixel centers to WorldPop grid cells via a
    nearest-pixel lookup (rasterio rowcol), returning a boolean array on the
    WorldPop grid marking seed cells to dilate."""
    seeds = np.zeros((wp["height"], wp["width"]), dtype=bool)
    if not hot_mask.any():
        return seeds

    lons = snap["lon"][hot_mask]
    lats = snap["lat"][hot_mask]

    # EHA lon/lat are WGS84; reproject to the WorldPop CRS if needed.
    if str(wp["crs"]).upper() not in ("EPSG:4326", "WGS84"):
        pts = gpd.GeoSeries(gpd.points_from_xy(lons, lats), crs="EPSG:4326").to_crs(wp["crs"])
        xs = pts.x.values
        ys = pts.y.values
    else:
        xs, ys = lons, lats

    inv = ~wp["transform"]
    cols, rows = inv * (xs, ys)
    rows = np.floor(rows).astype(int)
    cols = np.floor(cols).astype(int)
    ok = (rows >= 0) & (rows < wp["height"]) & (cols >= 0) & (cols < wp["width"])
    seeds[rows[ok], cols[ok]] = True
    return seeds


def sum_pop_svi_in_mask(exposure_mask, cnty_raster, fips_int, pop, pop_svi, pop_svivalid):
    """Aggregate the exposure quantities for one county within its exposure mask.

    Uses a nearest-pixel lookup implicitly: both the exposure mask and the SVI /
    county rasters are already aligned on the WorldPop grid, so the per-county
    sums are simple masked reductions.
    """
    in_cnty = cnty_raster == fips_int
    county_pop = float(pop[in_cnty].sum())

    exp_cnty = exposure_mask & in_cnty
    pop_exposed = float(pop[exp_cnty].sum())
    pop_x_svi = float(pop_svi[exp_cnty].sum())
    pop_svivalid_sum = float(pop_svivalid[exp_cnty].sum())

    return county_pop, pop_exposed, pop_x_svi, pop_svivalid_sum

def compute_index():
    wp = load_worldpop()
    svi_gdf, cid_to_fips = load_svi_and_mapping()
    R = build_rasters(wp, svi_gdf)

    # Buffer radius in WorldPop pixels (100 m grid -> 1000 m = ~10 px).
    # pixel size in METRES (the WorldPop grid is in degrees): ~92.5 m north-south at 0.000833 deg
    px_size = abs(wp["transform"].e) * 111000.0
    buffer_px = POP_BUFFER_M / px_size

    rows = []
    stores = sorted(EHA_RESULTS_PATH.glob("*_eha.zarr"))
    for store in stores:
        snap = load_snap(store)
        cid = snap["county_id"]
        fips = cid_to_fips(cid)

        hot = historical_hot_target(snap)
        seeds = hot_pixels_to_pop_grid(snap, hot, wp)
        # east-west pixel count from the WorldPop x spacing times cos(latitude) of this county
        px_size_ew = abs(wp["transform"].a) * 111000.0 * np.cos(np.deg2rad(float(np.mean(snap["lat"]))))
        exposure_mask = dilate_to_buffer(seeds, buffer_px, POP_BUFFER_M / px_size_ew)

        fips_int = int(fips) if fips is not None else -1
        county_pop, pop_exposed, pop_x_svi, pop_svivalid_sum = sum_pop_svi_in_mask(
            exposure_mask, R["cnty_raster"], fips_int,
            wp["pop"], R["pop_svi"], R["pop_svivalid"],
        )

        rows.append(dict(
            county_id=cid,
            CNTY=fips,
            ST_ABBR=cid.rsplit("_", 1)[1].upper(),
            county_pop=county_pop,
            pop_exposed=pop_exposed,
            pop_x_svi=pop_x_svi,
            pop_svivalid=pop_svivalid_sum,
        ))

    vw = pd.DataFrame(rows)

    # VERIFY the mapping before computing anything (summary's _bad check).
    _bad = vw[vw["CNTY"].isna()]["county_id"].tolist()
    if _bad:
        print(f"[VW] WARNING: {len(_bad)} store ids did not map to a FIPS: {_bad}")
    else:
        print("[VW] county -> FIPS mapping complete, 0 unmapped")

    # Derived metrics.
    vw["share_exposed"] = np.where(vw["county_pop"] > 0, vw["pop_exposed"] / vw["county_pop"], np.nan)
    vw["mean_svi_exposed"] = np.where(vw["pop_svivalid"] > 0, vw["pop_x_svi"] / vw["pop_svivalid"], np.nan)
    vw["vw_raw"] = np.where(vw["county_pop"] > 0, vw["pop_x_svi"] / vw["county_pop"], np.nan)
    vw_max = vw["vw_raw"].max()
    vw["vw_index"] = vw["vw_raw"] / vw_max if vw_max and np.isfinite(vw_max) else np.nan

    vw = vw.sort_values("vw_index", ascending=False).reset_index(drop=True)
    return vw

def make_figure(vw, out_png):
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]

    top = vw.dropna(subset=["vw_index"]).head(TOP_N).iloc[::-1]  # largest at top
    labels = [cid.replace("_", " ") for cid in top["county_id"]]
    colors = [STATE_COLORS.get(st, "#999999") for st in top["ST_ABBR"]]

    fig, ax = plt.subplots(figsize=(7.6, 5.4), dpi=220)
    ax.barh(range(len(top)), top["vw_index"], color=colors,
            edgecolor="black", linewidth=0.4)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Vulnerability-weighted exposure index (normalized to maximum)")
    ax.set_xlim(0, 1.02)
    ax.set_title("Vulnerability-weighted exposed population by county")

    # State legend.
    from matplotlib.patches import Patch
    present = [s for s in STATE_COLORS if s in set(top["ST_ABBR"])]
    handles = [Patch(facecolor=STATE_COLORS[s], edgecolor="black", label=s) for s in present]
    if handles:
        ax.legend(handles=handles, title="State", loc="lower right", frameon=False)

    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print("[VW] wrote", out_png)

def main():
    vw = compute_index()
    vw.to_csv(VW_OUTPUT_PATH / "vw_exposure_index.csv", index=False)
    make_figure(vw, VW_OUTPUT_PATH / "fig_vw_exposure_index.png")
    # Quick console readout of the leading counties.
    cols = ["county_id", "CNTY", "share_exposed", "mean_svi_exposed", "vw_index"]
    print(vw[cols].head(TOP_N).to_string(index=False))
    print("[VW] done ->", VW_OUTPUT_PATH)

main()
"""Shared paths and styling for the main and supplementary figures (figures written to <root>/final/figures and
<root>/final/supplement). Times New Roman text, no panel titles (panel letters instead), beige land / blue sea basemap with
county outlines, north arrow, scale bar, NAIP aerial imagery (Microsoft Planetary Computer) for the site maps, legends
placed close to the panels. Environment variables: FIG_OUT (output folder of the main figures), FIG_DPI (default 300)."""
import os, io, math, time, hashlib, numpy as np, pandas as pd, geopandas as gpd, rasterio, requests
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle, Ellipse, FancyArrow
from matplotlib.lines import Line2D
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))

ROOT = GULF_ROOT; R = ROOT; O = f"{R}/outputs_v2"
EHA = f"{O}/EHA"; PT = f"{O}/pixel_trends"; EX = f"{O}/exposure/classification"; FINAL = f"{R}/final"; FIG = f"{FINAL}/figures"; SFIG = f"{FINAL}/supplement"
FIG = os.environ.get("FIG_OUT", FIG); WORK = f"{FINAL}/work"
TILES = f"{R}/data/tiles_cache"         # cache of the NAIP mosaics drawn under the site maps
os.makedirs(FIG, exist_ok=True); os.makedirs(SFIG, exist_ok=True); os.makedirs(WORK, exist_ok=True); os.makedirs(TILES, exist_ok=True)

# ----------------------------------------------------------------------------- fonts (sizes at the printed width)
BASE = 9  # figures are drawn at their final printed width (6.5 in), so 9 pt here is 9 pt in print
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": BASE, "axes.labelsize": BASE + 1, "xtick.labelsize": BASE - 1, "ytick.labelsize": BASE - 1,
                     "legend.fontsize": BASE - 1, "axes.titlesize": BASE, "figure.dpi": 100, "savefig.dpi": 300, "axes.linewidth": 0.7, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3})
DPI = int(os.environ.get("FIG_DPI", "300"))
plt.rcParams["savefig.dpi"] = DPI


STATES = ["TX", "LA", "MS", "AL", "FL"]; STATE_NAMES = {"TX": "Texas", "LA": "Louisiana", "MS": "Mississippi", "AL": "Alabama", "FL": "Florida"}
STATE_COLORS = {"TX": "#1b9e77", "LA": "#d95f02", "MS": "#7570b3", "AL": "#e7298a", "FL": "#66a61e"}
CHANGING = ["New Hot Spot", "Consecutive Hot Spot", "Intensifying Hot Spot", "Diminishing Hot Spot", "Sporadic Hot Spot", "Oscillating Hot Spot", "Historical Hot Spot"]
NI = ["New Hot Spot", "Intensifying Hot Spot"]
CAT_COLORS = {"New Hot Spot": "#FF0000", "Consecutive Hot Spot": "#FF6600", "Intensifying Hot Spot": "#FF00FF", "Diminishing Hot Spot": "#00AA00",
              "Sporadic Hot Spot": "#FFA500", "Oscillating Hot Spot": "#FFFF00", "Historical Hot Spot": "#CD5C5C", "Persistent Hot Spot": "#8B0000"}
CAT_SHORT = {c: c.replace(" Hot Spot", " Hotspot") for c in CAT_COLORS}
LC_COLORS = {"Developed": "#FF0000", "Agriculture": "#AA5500", "Grassland": "#D2B48C", "Forest": "#006400", "Scrub/Shrub": "#CCCC00", "Palustrine Wetland": "#00CCCC",
             "Estuarine Wetland": "#00AA77", "Shore/Barren": "#999999", "Open Water": "#0000FF", "Aquatic Bed": "#0077FF"}
SVI_COLORS = {"Low": "#2166ac", "Low-Medium": "#67a9cf", "Medium-High": "#ef8a62", "High": "#b2182b", "No data": "#bdbdbd"}
STATUS_COLORS = {"NHS+IHS": "#08306b", "Other Hot Spot": "#9ecae1", "Not Exposed": "#d9d9d9"}
STATUS_LABELS = {"NHS+IHS": "New or Intensifying Hotspot within 1.5 km", "Other Hot Spot": "Other changing hotspot within 1.5 km", "Not Exposed": "No changing hotspot within 1.5 km"}
LAND = "#f5efe0"; SEA = "#dbe9f6"; EDGE = "#6e6e6e"

with rasterio.open(f"{ROOT}/GWP_data/gulf_coast_daily/2017/08/20/GWP.OSWF.DAILY.20170820.v1.tif") as _t:
    TR, NY, NX = _t.transform, _t.height, _t.width
LAT = TR.f + (np.arange(NY) + 0.5) * TR.e; LON = TR.c + (np.arange(NX) + 0.5) * TR.a; EXTENT = [LON.min(), LON.max(), LAT.min(), LAT.max()]
counties = gpd.read_file(f"{ROOT}/coastal_county/coastal_county.shp").to_crs("EPSG:4326")
counties["state"] = counties["STATEFP"].astype(str).str.zfill(2).map({"01": "AL", "12": "FL", "22": "LA", "28": "MS", "48": "TX"})
counties["county_id"] = counties["NAME"].str.replace(" ", "_", regex=False).str.replace("'", "", regex=False).str.replace(".", "", regex=False).str.replace("-", "_", regex=False) + "_" + counties["state"]
counties["label"] = counties["NAME"] + np.where(counties.state == "LA", " Parish", " County")


def county_name(cid):
    n, st = cid.rsplit("_", 1); return f"{n.replace('_', ' ')} {'Parish' if st == 'LA' else 'County'}, {st}"


def assemble(reader, dtype=np.float32, fill=np.nan, folder=EHA, suffix="_eha.zarr"):
    """Gulf-wide array from per-county arrays: reader(cid) -> (array, lat, lon, mask)."""
    import glob
    grid = np.full((NY, NX), fill, dtype)
    for s in sorted(glob.glob(f"{folder}/*{suffix}")):
        cid = os.path.basename(s).replace(suffix, ""); arr, lat, lon, mask = reader(cid)
        r0 = int(np.argmin(np.abs(LAT - lat[0]))); c0 = int(np.argmin(np.abs(LON - lon[0])))
        sub = grid[r0:r0 + arr.shape[0], c0:c0 + arr.shape[1]]; sub[mask] = arr[mask]
    return grid


# ----------------------------------------------------------------------------- map furniture
def basemap(ax, extent=EXTENT, land=LAND, sea=SEA, edge=EDGE, lw=0.35, labels=True):
    ax.set_facecolor(sea); counties.plot(ax=ax, facecolor=land, edgecolor=edge, linewidth=lw, zorder=1)
    ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3]); ax.set_aspect(1 / np.cos(np.deg2rad(0.5 * (extent[2] + extent[3]))))
    ax.grid(True, color="#ffffff", linewidth=0.4, alpha=0.9, zorder=0)
    if labels: ax.set_xlabel("Longitude (°)"); ax.set_ylabel("Latitude (°)")
    for s in ax.spines.values(): s.set_linewidth(0.9)


def north_arrow(ax, x=0.965, y=0.90, size=0.07, color="black"):
    ax.annotate("", xy=(x, y + size), xytext=(x, y), xycoords="axes fraction", arrowprops=dict(facecolor=color, edgecolor=color, width=2, headwidth=8, headlength=8), zorder=10)
    ax.text(x, y - 0.02, "N", transform=ax.transAxes, ha="center", va="top", fontsize=BASE + 1, fontweight="bold", zorder=10)


def scale_bar(ax, km=100, x=0.04, y=0.08, lat=None, color="black"):
    """Horizontal bar of `km` kilometres at axes-fraction position (x, y); length converted at the map's central latitude."""
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim(); lat = 0.5 * (y0 + y1) if lat is None else lat
    deg = km / (111.32 * np.cos(np.deg2rad(lat))); frac = deg / (x1 - x0)
    ax.plot([x, x + frac], [y, y], transform=ax.transAxes, color=color, linewidth=2, solid_capstyle="butt", zorder=10)
    for xx in (x, x + frac): ax.plot([xx, xx], [y - 0.015, y + 0.015], transform=ax.transAxes, color=color, linewidth=1.2, zorder=10)
    ax.text(x + frac / 2, y - 0.025, f"{km:g} km", transform=ax.transAxes, ha="center", va="top", fontsize=BASE - 0.5, fontweight="bold", zorder=10)


def panel_label(ax, letter, x=0.012, y=0.975, size=BASE + 2, box=True):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, ha="left", va="top", fontsize=size, fontweight="bold", zorder=20,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2) if box else None)


def state_box(ax, totals, unit, loc=(0.02, 0.05), fmt="{:,.0f}"):
    txt = "\n".join(f"{STATE_NAMES[s]}: {fmt.format(totals.get(s, 0))} {unit}" for s in STATES if s in totals)
    ax.text(loc[0], loc[1], txt, transform=ax.transAxes, fontsize=BASE - 1, va="bottom", ha="left", bbox=dict(facecolor="white", edgecolor="#999999", boxstyle="round,pad=0.4"), zorder=10)


def legend_below(ax_or_fig, handles, ncol, y=-0.12, fontsize=BASE - 1, **kw):
    """Legend centred just under the axes (or figure), no frame."""
    return ax_or_fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, frameon=False, fontsize=fontsize, handlelength=1.6, columnspacing=1.2, **kw)


# ----------------------------------------------------------------------------- aerial background of the site maps
def satellite(ax, lon0, lon1, lat0, lat1, source="naip", alpha=1.0):
    """Draw the NAIP aerial background under the current axes (lon/lat coordinates); see naip_background."""
    return naip_background(ax, lon0, lon1, lat0, lat1, alpha=alpha)


# ----------------------------------------------------------------------------- NAIP aerial background (public domain, USDA FPAC-BC)
PC_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
PC_SIGN = "https://planetarycomputer.microsoft.com/api/sas/v1/sign"
NAIP_LOG = []   # one entry per drawn background: extent, year, item ids, dates (written to naip_sources.json by the caller)


def _pc_sign(href):
    try:
        import planetary_computer
        return planetary_computer.sign_url(href)
    except ImportError:
        r = requests.get(PC_SIGN, params={"href": href}, timeout=60); r.raise_for_status(); return r.json()["href"]


def _naip_items(lon0, lon1, lat0, lat1):
    body = {"collections": ["naip"], "bbox": [lon0, lat0, lon1, lat1], "limit": 200}
    r = requests.post(f"{PC_STAC}/search", json=body, timeout=120); r.raise_for_status(); return r.json()["features"]


def naip_background(ax, lon0, lon1, lat0, lat1, ncol=2400, alpha=1.0):
    """USDA NAIP RGB mosaic for the window, most recent NAIP year whose footprints fully cover it, read with rasterio
    (only the needed window, through a WarpedVRT) and resampled to a regular lon/lat grid that matches the axes.
    No credit text is drawn (the credit goes in the figure legend). Mosaics are cached as .npz in TILES."""
    from shapely.geometry import shape, box as sbox
    from shapely.ops import unary_union
    from rasterio.vrt import WarpedVRT
    from rasterio.enums import Resampling
    from rasterio.transform import from_bounds
    nrow = int(round(ncol * (lat1 - lat0) / ((lon1 - lon0) * np.cos(np.deg2rad(0.5 * (lat0 + lat1))))))
    key = hashlib.md5(f"naip|{lon0:.6f}|{lon1:.6f}|{lat0:.6f}|{lat1:.6f}|{ncol}|{nrow}".encode()).hexdigest()[:16]
    cache = f"{TILES}/naip_{key}.npz"; meta_f = f"{TILES}/naip_{key}.json"
    if os.path.exists(cache) and os.path.exists(meta_f):
        img = np.load(cache)["img"]; meta = __import__("json").load(open(meta_f))
    else:
        feats = _naip_items(lon0, lon1, lat0, lat1); win = sbox(lon0, lat0, lon1, lat1); by_year = {}
        for f in feats: by_year.setdefault(int(f["properties"].get("naip:year") or f["properties"]["datetime"][:4]), []).append(f)
        year = None
        for y in sorted(by_year, reverse=True):
            if unary_union([shape(f["geometry"]) for f in by_year[y]]).buffer(1e-9).contains(win): year = y; break
        if year is None: raise RuntimeError(f"no NAIP year fully covers {lon0, lon1, lat0, lat1}; years found {sorted(by_year)}")
        items = sorted(by_year[year], key=lambda f: f["properties"]["datetime"], reverse=True)   # newest first fills first
        items = [f for f in items if shape(f["geometry"]).intersects(win)]
        dst_tr = from_bounds(lon0, lat0, lon1, lat1, ncol, nrow); img = np.zeros((3, nrow, ncol), np.uint8); filled = np.zeros((nrow, ncol), bool); used = []
        env = rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="3")
        with env:
            for f in items:
                if filled.all(): break
                href = _pc_sign(f["assets"]["image"]["href"])
                with rasterio.open(href) as src, WarpedVRT(src, crs="EPSG:4326", transform=dst_tr, width=ncol, height=nrow, resampling=Resampling.average, nodata=0) as vrt:
                    a = vrt.read([1, 2, 3])
                valid = (a > 0).any(0) & ~filled
                if valid.any():
                    img[:, valid] = a[:, valid]; filled |= valid
                    used.append(dict(id=f["id"], datetime=f["properties"]["datetime"], gsd=f["properties"].get("gsd"), state=f["properties"].get("naip:state"), pixels_filled=int(valid.sum())))
        meta = dict(extent=[lon0, lon1, lat0, lat1], grid=[ncol, nrow], year=year, years_available=sorted(by_year), items=used, filled_fraction=float(filled.mean()),
                    collection="naip", stac=PC_STAC)
        np.savez_compressed(cache, img=img); __import__("json").dump(meta, open(meta_f, "w"), indent=1)
    NAIP_LOG.append(meta)
    ax.imshow(np.moveaxis(img, 0, -1), extent=(lon0, lon1, lat0, lat1), origin="upper", zorder=0, alpha=alpha, interpolation="bilinear")
    return meta


def site_axes(ax, lon, lat, half_km=2.4, deg_ticks=0.01):
    """Set a site window of +/- half_km around (lon, lat) and simple degree ticks."""
    dlat = half_km / 111.32; dlon = dlat / np.cos(np.deg2rad(lat))
    ax.set_xlim(lon - dlon, lon + dlon); ax.set_ylim(lat - dlat, lat + dlat); ax.set_aspect(1 / np.cos(np.deg2rad(lat)))
    ax.set_xticks(np.arange(np.ceil((lon - dlon) / deg_ticks) * deg_ticks, lon + dlon, deg_ticks)); ax.set_yticks(np.arange(np.ceil((lat - dlat) / deg_ticks) * deg_ticks, lat + dlat, deg_ticks))
    ax.set_xticklabels([f"{v:.2f}°" for v in ax.get_xticks()]); ax.set_yticklabels([f"{v:.2f}°" for v in ax.get_yticks()])
    ax.tick_params(labelsize=BASE - 1)


def buffer_ellipse(ax, lon, lat, radius_m=1500, **kw):
    rl = radius_m / 111320.0; return ax.add_patch(Ellipse((lon, lat), 2 * rl / np.cos(np.deg2rad(lat)), 2 * rl, fill=False, **kw))


def save(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white"); plt.close(fig); print("saved", os.path.basename(path), flush=True)

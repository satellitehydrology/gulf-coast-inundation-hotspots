"""Geodesic (spherical) area of the 1/480-degree WGS 84 grid cells used by the GWP rasters and every output of this code.
All areas in the study are sums of these per-pixel areas (a nominal 250 m x 250 m = 0.0625 km2 square would overstate them by about 33%).

    area = R^2 * radians(d) * (sin(radians(lat + d/2)) - sin(radians(lat - d/2)))     R = 6371.0088 km, d = 1/480 degree

pixel_area_km2(lat) -> km2 per row for a 1-D array of pixel-centre latitudes (degrees); about 0.0467 km2 at 29 N.
area_grid(lat, nx)  -> (ny, nx) float64 array of cell areas for a grid with row-centre latitudes lat.
county_area_grid(cid) -> area grid of a county, latitudes read from outputs_v2/EHA/<cid>_eha.zarr (or data/by_county_v2/<cid>.zarr).
"""
import os
import numpy as np
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))

R_EARTH_KM = 6371.0088
D_DEG = 1.0 / 480.0
ROOT = GULF_ROOT


def pixel_area_km2(lat, d=D_DEG):
    lat = np.asarray(lat, dtype=np.float64)
    return R_EARTH_KM ** 2 * np.radians(d) * (np.sin(np.radians(lat + d / 2.0)) - np.sin(np.radians(lat - d / 2.0)))


def area_grid(lat, nx, d=D_DEG):
    a = pixel_area_km2(lat, d)
    return np.repeat(a[:, None], int(nx), axis=1).astype(np.float64)


def county_lat(cid):
    import zarr
    for p in (f"{ROOT}/outputs_v2/EHA/{cid}_eha.zarr", f"{ROOT}/data/by_county_v2/{cid}.zarr"):
        if os.path.exists(p):
            g = zarr.open(p, "r"); return g["lat"][:], g["lon"][:].size
    raise FileNotFoundError(cid)


def county_area_grid(cid):
    lat, nx = county_lat(cid)
    return area_grid(lat, nx)


if __name__ == "__main__":
    print("29 N:", round(float(pixel_area_km2([29.0])[0]), 5), "km2;  25 N:", round(float(pixel_area_km2([25.0])[0]), 5), ";  31 N:", round(float(pixel_area_km2([31.0])[0]), 5))

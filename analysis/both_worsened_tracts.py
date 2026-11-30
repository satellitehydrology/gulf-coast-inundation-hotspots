"""'Both worsened' statistic (paper Results, Community exposure and social vulnerability; Figure 8a, Supplementary Table 24, Supplementary Figure 11):
hot-spot area located in census tracts where the Gi* trend was significantly positive (main protocol) and the
SVI percentile rose between 2000 and 2022, i.e. tracts containing at least one hot-spot pixel with both conditions.
Also the stricter pixel-level version. Input: svi_temporal/pixels_svi_timeseries.csv (hot-spot pixels only are used).
Output: svi_temporal/both_worsened_summary.csv, both_worsened_tracts_v2.gpkg
"""
import numpy as np, pandas as pd, geopandas as gpd
from pixel_area import pixel_area_km2   # per-pixel geodesic area
import os
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))
R = GULF_ROOT; D = f"{R}/outputs_v2/exposure/classification/svi_temporal"
SVI = f"{GULF_ROOT}/coastal_county_svi/SVI2022_coastal_tracts.gpkg"; NI = ["New Hot Spot", "Intensifying Hot Spot"]
p = pd.read_csv(f"{D}/pixels_svi_timeseries.csv", usecols=["county_id", "lon", "lat", "classification", "trend_slope", "trend_pvalue", "dsvi"])
p = p[p.classification.str.endswith("Hot Spot")].copy()
p["both"] = (p.trend_slope > 0) & (p.trend_pvalue < 0.05) & (p.dsvi > 0)
p["a"] = pixel_area_km2(p.lat.to_numpy())   # km2 of each pixel from its own latitude
tr = gpd.read_file(SVI)[["FIPS", "geometry"]].to_crs("EPSG:4326")
pts = gpd.GeoDataFrame(p, geometry=gpd.points_from_xy(p.lon, p.lat), crs="EPSG:4326")
j = gpd.sjoin(pts, tr, how="left", predicate="within"); j = j[~j.index.duplicated(keep="first")]
roll = j.groupby("FIPS").agg(n_hot=("both", "size"), n_both=("both", "sum"), n_ni=("classification", lambda s: s.isin(NI).sum()), a_hot=("a", "sum"))   # a_hot = km2
roll["flag"] = roll.n_both > 0; roll["share_both"] = roll.n_both / roll.n_hot
# areas are sums of per-pixel areas; shares are area shares (pixel counts kept in the *_px columns)
tot_hot = len(j); tot_ni = int(j.classification.isin(NI).sum()); flagged = roll[roll.flag]
a_hot = float(j.a.sum()); a_ni = float(j.a[j.classification.isin(NI)].sum())
ni_sel = j.FIPS.isin(flagged.index) & j.classification.isin(NI); ni_in_flagged = int(ni_sel.sum()); a_ni_flagged = float(j.a[ni_sel].sum())
pni = p[p.classification.isin(NI)]
out = dict(hot_px=tot_hot, hot_km2=a_hot, tracts_total=int(roll.shape[0]), tracts_flagged=int(flagged.shape[0]),
           hot_px_in_flagged_tracts=int(flagged.n_hot.sum()), hot_area_in_flagged_tracts_km2=float(flagged.a_hot.sum()), share_of_hot_area_pct=100 * float(flagged.a_hot.sum()) / a_hot,
           ni_px_in_flagged_tracts=ni_in_flagged, ni_area_in_flagged_tracts_km2=a_ni_flagged, share_of_ni_area_pct=100 * a_ni_flagged / a_ni,
           pixel_level_both_px=int(p.both.sum()), pixel_level_both_km2=float(p.a[p.both].sum()), pixel_level_both_share_pct=100 * float(p.a[p.both].sum()) / float(p.a.sum()),
           pixel_level_both_ni_px=int(pni.both.sum()), pixel_level_both_ni_km2=float(pni.a[pni.both].sum()), pixel_level_both_share_of_ni_pct=100 * float(pni.a[pni.both].sum()) / float(pni.a.sum()),
           sig_increase_hot_px=int(((p.trend_slope > 0) & (p.trend_pvalue < 0.05)).sum()),
           pixel_level_both_share_of_sig_increase_pct=100 * float(p.a[p.both].sum()) / float(p.a[(p.trend_slope > 0) & (p.trend_pvalue < 0.05)].sum()))
# the supplement file keeps the summary columns; the pixel counts and the share of significantly increasing pixels go to a detail file
ORIG = ["hot_px", "hot_km2", "tracts_total", "tracts_flagged", "hot_area_in_flagged_tracts_km2", "share_of_hot_area_pct", "ni_area_in_flagged_tracts_km2", "share_of_ni_area_pct", "pixel_level_both_km2", "pixel_level_both_share_pct", "pixel_level_both_share_of_ni_pct"]
pd.DataFrame([out])[ORIG].round(2).to_csv(f"{D}/both_worsened_summary.csv", index=False); pd.DataFrame([out]).round(3).to_csv(f"{D}/both_worsened_summary_detail.csv", index=False); print(pd.Series(out).round(2).to_string())
g = tr.merge(roll, left_on="FIPS", right_index=True, how="left"); g["flag"] = g.flag.fillna(False); g.to_file(f"{D}/both_worsened_tracts_v2.gpkg", driver="GPKG"); print("done")

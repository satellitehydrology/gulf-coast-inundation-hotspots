"""Energy-infrastructure exposure (paper Methods, Exposure analysis, and Results, Energy infrastructure exposure; Table 5, Figures 10 to 12).

Oil and gas layers and power plants (HIFLD): a facility is exposed when at least one
changing-hotspot pixel (all hot categories except Persistent) lies within 1.5 km of its point; headline category by
priority New > Intensifying > Consecutive > Diminishing > Sporadic > Oscillating > Historical; local trend = mean
Sen's slope of the Gi* z series and share of significant pixels inside the buffer. Vectorised with a spatial join.
The list of categories inside each buffer and the count of pixels per category are written for every facility
(Supplementary Data 1).

Outputs (<root>/outputs_v2/exposure/<classification>/energy/):
  facility_exposure_all.csv, oilgas_<layer>_by_state.csv, power_by_state.csv, power_by_fuel.csv, power_by_county.csv,
  table4_summary.csv (source of the energy table, Table 5 of the paper, with denominators)
Usage: python energy_v2.py [--classification classification] [--buffer 1500]
"""
import argparse, os, glob, os, time
import numpy as np, pandas as pd, zarr, geopandas as gpd
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))

ROOT = GULF_ROOT; R = ROOT; EHA = os.environ.get("EHA_OUT", f"{R}/outputs_v2/EHA")
ENERGY = f"{ROOT}/Energy_infrastructure"; SHP = f"{ROOT}/coastal_county/coastal_county.shp"
STATEFP = {"01": "AL", "12": "FL", "22": "LA", "28": "MS", "48": "TX"}
CHANGING = ["New Hot Spot", "Consecutive Hot Spot", "Intensifying Hot Spot", "Diminishing Hot Spot", "Sporadic Hot Spot", "Oscillating Hot Spot", "Historical Hot Spot"]
NI = ["New Hot Spot", "Intensifying Hot Spot"]
PRIORITY = {c: i for i, c in enumerate(["New Hot Spot", "Intensifying Hot Spot", "Consecutive Hot Spot", "Diminishing Hot Spot", "Sporadic Hot Spot", "Oscillating Hot Spot", "Historical Hot Spot"])}
LAYERS = {
    "refineries": dict(file="petroleum_refineries.geojson", cap=["AD_Mbpd"], unit="Mbpd", status=None, keep=None, name=["Name", "NAME", "Company", "Site"], label="Petroleum refineries"),
    "pol_terminals": dict(file="pol_terminals.geojson", cap=["CAPACITY", "Capacity"], unit="barrels", status=["STATUS", "Status"], keep=["IN SERVICE"], name=["NAME", "Name", "TERMINAL", "SITE"], label="POL terminals"),
    "ngp_plants": dict(file="ngp_plants.geojson", cap=["Cap_MMcfd", "CAP_MMCFD"], unit="MMcf/d", status=None, keep=None, name=["Name", "NAME", "Plant", "PlantName"], label="Natural gas processing plants"),
    "lng": dict(file="lng.geojson", cap=["Stora_Bcf", "STORA_BCF"], unit="Bcf", status=None, keep=None, name=["Name", "NAME", "Terminal"], label="LNG terminals"),
    "spr": dict(file="spr.geojson", cap=["Capacity", "CAPACITY"], unit="million barrels", status=None, keep=None, name=["Name", "NAME", "Site", "SITE"], label="SPR sites"),
    "power": dict(file="power_plants.geojson", cap=["OPER_CAP", "OPER_CAP_MW", "Oper_Cap"], unit="MW", status=["STATUS", "Status"], keep=["OP", "SB"], name=["Plant_Name", "NAME", "Name", "PLANT"], label="Power plants"),
}
FUEL = {"NG": "Gas", "OG": "Gas", "BFG": "Gas", "PG": "Gas", "NUC": "Nuclear", "BIT": "Coal", "SUB": "Coal", "LIG": "Coal", "ANT": "Coal", "WC": "Coal", "RC": "Coal", "SC": "Coal",
        "DFO": "Oil", "RFO": "Oil", "JF": "Oil", "KER": "Oil", "WO": "Oil", "PC": "Other Fossil", "WAT": "Hydro", "SUN": "Solar", "WND": "Wind", "GEO": "Geothermal",
        "WDS": "Biomass", "WDL": "Biomass", "LFG": "Biomass", "OBG": "Biomass", "AB": "Biomass", "MSW": "Biomass", "MSB": "Biomass", "BLQ": "Biomass", "SLW": "Biomass", "OBL": "Biomass", "OBS": "Biomass",
        "MWH": "Battery", "BAT": "Battery", "PUR": "Other", "WH": "Other", "OTH": "Other"}


def find_col(df, cands):
    if not cands: return None
    low = {c.lower(): c for c in df.columns}
    for c in cands:
        if c.lower() in low: return low[c.lower()]
    return None


def to_num(s): return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce")


def load_counties():
    g = gpd.read_file(SHP); g = g.set_crs("EPSG:4326") if g.crs is None else g.to_crs("EPSG:4326")
    g["state"] = g["STATEFP"].astype(str).str.zfill(2).map(STATEFP)
    g["county_id"] = g["NAME"].str.replace(" ", "_", regex=False).str.replace("'", "", regex=False).str.replace(".", "", regex=False).str.replace("-", "_", regex=False) + "_" + g["state"]
    return g


def load_layer(key, study):
    cfg = LAYERS[key]; g = gpd.read_file(f"{ENERGY}/{cfg['file']}"); g = g.set_crs("EPSG:4326") if g.crs is None else g.to_crs("EPSG:4326")
    sc = find_col(g, cfg["status"])
    if sc and cfg["keep"]: g = g[g[sc].astype(str).str.upper().str.strip().isin(cfg["keep"])].copy()
    cc = find_col(g, cfg["cap"]); g["cap"] = to_num(g[cc]) if cc else np.nan; g["cap_unit"] = cfg["unit"]
    nc = find_col(g, cfg["name"]); g["fac_name"] = g[nc].astype(str) if nc else [f"{key}_{i}" for i in range(len(g))]
    g["layer"] = key
    if key == "power":
        fc = find_col(g, ["PRIM_FUEL", "PrimSource", "Prim_Fuel"]); g["prim_fuel"] = g[fc].astype(str).str.upper().str.strip() if fc else "OTH"
        g["fuel_group"] = g["prim_fuel"].map(lambda c: FUEL.get(c, "Other"))
    g = g[g.geometry.notna() & g.geometry.intersects(study)].copy()
    return g[["layer", "fac_name", "cap", "cap_unit", "geometry"] + (["prim_fuel", "fuel_group"] if key == "power" else [])]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--classification", default="classification"); ap.add_argument("--buffer", type=float, default=1500.0); a = ap.parse_args()
    out = f"{R}/outputs_v2/exposure{os.environ.get('EXPOSURE_TAG', '')}/{a.classification}/energy"; os.makedirs(out, exist_ok=True); t0 = time.time()
    counties = load_counties(); study = counties.unary_union
    facs = pd.concat([load_layer(k, study) for k in LAYERS], ignore_index=True)
    facs = gpd.GeoDataFrame(facs, geometry="geometry", crs="EPSG:4326")
    # assign each facility to its county (point in polygon)
    facs = gpd.sjoin(facs, counties[["county_id", "state", "geometry"]], how="left", predicate="within").drop(columns="index_right")
    facs = facs[facs.county_id.notna()].copy(); facs["fid"] = np.arange(len(facs))
    print(f"facilities in study counties: {facs.groupby('layer').size().to_dict()}")
    recs = []
    for cid, fc in facs.groupby("county_id"):
        g = zarr.open(f"{EHA}/{cid}_eha.zarr", "r"); cls = g[a.classification][:].astype(str); sl = g["trend_slope"][:]; pv = g["trend_pvalue"][:]
        lat, lon = g["lat"][:], g["lon"][:]; hs = np.isin(cls, CHANGING); ii, jj = np.where(hs)
        zone = int((fc.geometry.x.mean() + 180) / 6) + 1; utm = f"EPSG:326{zone:02d}"
        fcu = fc.to_crs(utm); buf = fcu.copy(); buf["geometry"] = fcu.geometry.buffer(a.buffer)
        if ii.size:
            pix = gpd.GeoDataFrame({"category": cls[ii, jj], "slope": sl[ii, jj], "p": pv[ii, jj]}, geometry=gpd.points_from_xy(lon[jj], lat[ii]), crs="EPSG:4326").to_crs(utm)
            j = gpd.sjoin(pix, buf[["fid", "geometry"]], how="inner", predicate="within")
        else:
            j = pd.DataFrame(columns=["fid", "category", "slope", "p"])
        for _, f in fc.iterrows():
            inb = j[j.fid == f.fid] if len(j) else j
            cats = sorted(set(inb.category)) if len(inb) else []
            head = min(cats, key=lambda c: PRIORITY[c]) if cats else "Not Exposed"
            counts = {c: int((inb.category == c).sum()) for c in cats}
            recs.append(dict(layer=f.layer, fac_name=f.fac_name, county_id=cid, state=f.state, lon=f.geometry.x, lat=f.geometry.y, cap=f.cap, cap_unit=f.cap_unit,
                             prim_fuel=f.get("prim_fuel"), fuel_group=f.get("fuel_group"), exposure_category=head, exposed_any=bool(cats), exposed_nhs_ihs=bool(set(cats) & set(NI)),
                             n_hotspot_pixels=int(len(inb)), n_ni_pixels=int(inb.category.isin(NI).sum()) if len(inb) else 0,
                             categories_in_buffer="; ".join(f"{c}:{n}" for c, n in counts.items()),
                             mean_trend_slope=float(np.nanmean(inb.slope)) if len(inb) else np.nan, frac_trend_sig=float(np.nanmean(inb.p < 0.05)) if len(inb) else np.nan))
    df = pd.DataFrame(recs); df["status"] = np.where(df.exposed_nhs_ihs, "NHS+IHS", np.where(df.exposed_any, "Other Hot Spot", "Not Exposed"))
    df.to_csv(f"{out}/facility_exposure_all.csv", index=False)

    def agg(g):
        tot = g.cap.sum(min_count=1); ex = g.loc[g.exposed_any, "cap"].sum(min_count=1); ni = g.loc[g.exposed_nhs_ihs, "cap"].sum(min_count=1)
        return pd.Series(dict(n_fac=len(g), n_exposed=int(g.exposed_any.sum()), n_exposed_ni=int(g.exposed_nhs_ihs.sum()), cap_total=tot, cap_exposed=ex, cap_ni=ni,
                              pct_cap_exposed=100 * ex / tot if tot else np.nan, pct_cap_ni=100 * ni / tot if tot else np.nan))
    rows = []
    for k, cfg in LAYERS.items():
        d = df[df.layer == k]; s = agg(d); s["layer"] = k; s["label"] = cfg["label"]; s["unit"] = cfg["unit"]; rows.append(s)
        d.groupby("state").apply(agg).round(2).to_csv(f"{out}/{'power' if k == 'power' else 'oilgas_' + k}_by_state.csv")
    t4 = pd.DataFrame(rows)[["layer", "label", "unit", "n_fac", "n_exposed", "n_exposed_ni", "cap_total", "cap_exposed", "cap_ni", "pct_cap_exposed", "pct_cap_ni"]].round(2)
    t4.to_csv(f"{out}/table4_summary.csv", index=False)
    pw = df[df.layer == "power"]
    pw.groupby("fuel_group").apply(agg).round(2).to_csv(f"{out}/power_by_fuel.csv"); pw.groupby(["county_id", "state"]).apply(agg).round(2).to_csv(f"{out}/power_by_county.csv")
    print(t4.to_string(index=False)); print("\npower by fuel:"); print(pw.groupby("fuel_group").apply(agg).round(1).to_string())
    print("\ncoal and nuclear plants:"); print(pw[pw.fuel_group.isin(["Coal", "Nuclear"])][["fac_name", "county_id", "cap", "exposure_category", "n_hotspot_pixels", "categories_in_buffer"]].to_string(index=False))
    print(f"done {time.time()-t0:.0f}s ->", out)


if __name__ == "__main__":
    main()

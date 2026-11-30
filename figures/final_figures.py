"""Figures 3 to 16 of the paper (<root>/final/figures/figNN.png, or the folder given by FIG_OUT).
Drawn at the printed width (6.5 in) with 9 pt text; panel letters instead of titles; maps with beige land, blue sea, county outlines,
north arrow and scale bar; NAIP aerial imagery (Microsoft Planetary Computer) for the site maps of Figures 12 and 15.
Numbers quoted in the captions are written to figure_numbers.json and the NAIP scenes used to naip_sources.json.
Usage: python final_figures.py [--only 3 12]   (the keys are 3, 4, 5, 6, 7, 8, 9, 10 (= Figures 10 and 11), 12, 13 (= Figures 13 to 15), 16)"""
import argparse, glob, json, os
import numpy as np, pandas as pd, zarr, geopandas as gpd
from matplotlib.colors import ListedColormap, TwoSlopeNorm, Normalize
from matplotlib.cm import ScalarMappable
from mapstyle import *
import mapstyle, textwrap
import matplotlib.patheffects as pe
HALO = lambda lw: [pe.Stroke(linewidth=lw + 1.4, foreground="black", alpha=0.65), pe.Normal()] if SAT == "naip" else None  # thin dark outline on the dashed buffer
SAT = "naip"  # background of Figures 12c, 12d and 15: NAIP aerial imagery (public domain)

W = 6.5; numbers = {}; NAIP_SITES = {}
GULF_H = 3.05  # height of one Gulf-wide map at 6.5 in width
CAT_ORDER = ["Sporadic Hot Spot", "Diminishing Hot Spot", "Historical Hot Spot", "Oscillating Hot Spot", "Consecutive Hot Spot", "Intensifying Hot Spot", "New Hot Spot"]  # drawn in this order, rare on top


def cat_points(cats=CAT_ORDER):
    """(lon, lat, category) of every pixel in the given categories."""
    out = []
    for s in sorted(glob.glob(f"{EHA}/*_eha.zarr")):
        g = zarr.open(s, "r"); cls = g["classification"][:].astype(str); mask = g["mask"][:].astype(bool); lat, lon = g["lat"][:], g["lon"][:]
        for c in cats:
            ii, jj = np.where(mask & (cls == c))
            if len(ii): out.append(pd.DataFrame(dict(lon=lon[jj], lat=lat[ii], cat=c)))
    return pd.concat(out, ignore_index=True)


def gulf_axes(fig, rect=None, ax=None):
    ax = ax or fig.add_axes(rect); basemap(ax); north_arrow(ax, x=0.965, y=0.86, size=0.08); scale_bar(ax, 100, x=0.05, y=0.10); return ax


def choropleth(ax, values, cmap="YlOrRd", label="", vmin=0):
    g = counties.merge(values.rename("v"), left_on="county_id", right_index=True, how="left"); g["v"] = g.v.fillna(0)
    basemap(ax); vmax = float(g.v.max()); norm = Normalize(vmin=vmin, vmax=vmax)
    g.plot(ax=ax, column="v", cmap=cmap, edgecolor=EDGE, linewidth=0.35, norm=norm, zorder=2)
    cb = plt.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.025, pad=0.01, shrink=0.75); cb.set_label(label); cb.ax.tick_params(labelsize=BASE - 1)
    north_arrow(ax, x=0.965, y=0.86, size=0.08); scale_bar(ax, 100, x=0.05, y=0.10); return g


# ------------------------------------------------------------------ Figure 3
def fig3():
    pts = cat_points(); fig = plt.figure(figsize=(W, GULF_H)); ax = fig.add_axes([0.07, 0.12, 0.92, 0.86]); gulf_axes(fig, ax=ax)
    for k, c in enumerate(CAT_ORDER):
        d = pts[pts.cat == c]; ax.scatter(d.lon, d.lat, s=1.6, c=CAT_COLORS[c], marker="o", linewidths=0, zorder=3 + k, rasterized=True)
    h = [Line2D([0], [0], marker="o", color="w", markerfacecolor=CAT_COLORS[c], markersize=7, label=CAT_SHORT[c]) for c in CHANGING]
    ax.legend(handles=h, loc="center", bbox_to_anchor=(0.47, 0.30), ncol=2, frameon=True, fontsize=BASE - 1, handletextpad=0.3, columnspacing=1.0, title="Changing hotspot categories, 2003-2024", title_fontsize=BASE - 0.5)
    save(fig, f"{FIG}/fig03.png"); numbers["fig3_pixels"] = int(len(pts))


# ------------------------------------------------------------------ Figure 4
def fig4():
    area = pd.read_csv(f"{EHA}/eha_areas_by_county.csv"); area = area[area.protocol == "main"]
    ni = area[area.category.isin(NI)].groupby("county").area_km2.sum(); chg = area[area.category.isin(CHANGING)].groupby("county").area_km2.sum()
    fig, axes = plt.subplots(2, 1, figsize=(W, 2 * GULF_H + 0.4))
    choropleth(axes[0], ni, label="Area (km$^2$)"); state_box(axes[0], area[area.category.isin(NI)].groupby("state").area_km2.sum().to_dict(), "km$^2$", loc=(0.30, 0.07)); panel_label(axes[0], "a")
    choropleth(axes[1], chg, label="Area (km$^2$)"); state_box(axes[1], area[area.category.isin(CHANGING)].groupby("state").area_km2.sum().to_dict(), "km$^2$", loc=(0.30, 0.07)); panel_label(axes[1], "b")
    fig.subplots_adjust(hspace=0.22); save(fig, f"{FIG}/fig04.png")
    numbers["fig4_top5_NI"] = ni.sort_values(ascending=False).head(5).round(1).to_dict(); numbers["fig4_top5_changing"] = chg.sort_values(ascending=False).head(5).round(1).to_dict()


# ------------------------------------------------------------------ Figure 5
def fig5():
    lc = pd.read_csv(f"{EX}/landcover_by_county_category.csv"); ni = lc[lc.category.isin(NI) & (lc.group != "Background")]
    groups = ["Estuarine Wetland", "Palustrine Wetland", "Open Water", "Developed", "Shore/Barren", "Agriculture", "Grassland", "Forest", "Scrub/Shrub", "Aquatic Bed"]
    bystate = ni.groupby(["state", "group"]).area_km2.sum().unstack("group").reindex(index=STATES, columns=groups).fillna(0)
    fig = plt.figure(figsize=(W, 2.9 + GULF_H + 0.5)); gs = fig.add_gridspec(2, 1, height_ratios=[2.9, GULF_H + 0.5], hspace=0.32)
    ax = fig.add_subplot(gs[0]); bottom = np.zeros(len(STATES))
    for grp in groups:
        v = bystate[grp].values; ax.bar([STATE_NAMES[s] for s in STATES], v, bottom=bottom, color=LC_COLORS[grp], edgecolor="black", linewidth=0.3, label=grp, width=0.62); bottom += v
    for i, s in enumerate(STATES): ax.text(i, bottom[i] + 6, f"{bottom[i]:.0f} km$^2$", ha="center", fontsize=BASE - 1)
    ax.set_ylabel("New and Intensifying\nHotspot area (km$^2$)"); ax.set_ylim(0, bottom.max() * 1.15); ax.spines[["top", "right"]].set_visible(False); panel_label(ax, "a", box=False, x=0.62, y=0.97)
    legend_below(ax, [Patch(facecolor=LC_COLORS[g], edgecolor="black", label=g) for g in groups], ncol=5, y=-0.10, fontsize=BASE - 1.5)
    dom = ni.groupby(["county", "group"]).area_km2.sum().unstack("group").fillna(0); dom = dom.idxmax(axis=1); dom = dom[ni.groupby("county").area_km2.sum().reindex(dom.index) > 0]
    g = counties.merge(dom.rename("dom"), left_on="county_id", right_index=True, how="left"); counts = g.dom.value_counts()
    ax = fig.add_subplot(gs[1]); basemap(ax)
    for grp, sub in g[g.dom.notna()].groupby("dom"): sub.plot(ax=ax, facecolor=LC_COLORS.get(grp, "#cccccc"), edgecolor=EDGE, linewidth=0.35, zorder=2)
    north_arrow(ax, x=0.965, y=0.86, size=0.08); scale_bar(ax, 100, x=0.05, y=0.10); panel_label(ax, "b")
    ax.legend(handles=[Patch(facecolor=LC_COLORS.get(k, "#ccc"), edgecolor="black", label=f"{k} ({v})") for k, v in counts.items()], loc="center", bbox_to_anchor=(0.47, 0.30), ncol=2, frameon=True, fontsize=BASE - 1, title="Dominant class (number of counties)", title_fontsize=BASE - 0.5)
    save(fig, f"{FIG}/fig05.png"); numbers["fig5_dominant_counts"] = counts.to_dict(); numbers["fig5_state_totals_km2"] = dict(zip(STATES, bottom.round(1).tolist()))


# ------------------------------------------------------------------ Figure 6
def fig6():
    pop = pd.read_csv(f"{EX}/population/population_by_county_category_1000m.csv").set_index("county"); vw = pd.read_csv(f"{EX}/vw_exposure_changing_only/vw_exposure_index.csv")
    fig = plt.figure(figsize=(W, GULF_H + 2.6 + 3.2)); gs = fig.add_gridspec(3, 1, height_ratios=[GULF_H, 2.6, 3.2], hspace=0.38)
    ax = fig.add_subplot(gs[0]); choropleth(ax, pop["All changing"], cmap="PuRd", label="Residents within 1 km"); state_box(ax, pop.groupby("state")["All changing"].sum().to_dict(), "residents", loc=(0.30, 0.07)); panel_label(ax, "a")
    ax = fig.add_subplot(gs[1]); bottom = np.zeros(len(STATES)); st = pop.groupby("state")[CHANGING].sum().reindex(STATES)
    for c in CHANGING:
        v = st[c].values / 1000; ax.bar([STATE_NAMES[s] for s in STATES], v, bottom=bottom, color=CAT_COLORS[c], edgecolor="black", linewidth=0.3, label=CAT_SHORT[c].replace(" Hotspot", ""), width=0.62); bottom += v
    for i, s in enumerate(STATES): ax.text(i, bottom[i] + 12, f"{bottom[i]:,.0f}k", ha="center", fontsize=BASE - 1)
    ax.set_ylabel("Residents within 1 km (thousands)"); ax.set_ylim(0, bottom.max() * 1.12); ax.spines[["top", "right"]].set_visible(False); panel_label(ax, "b", box=False)
    ax.legend(handles=[Patch(facecolor=CAT_COLORS[c], edgecolor="black", label=CAT_SHORT[c].replace(" Hotspot", "")) for c in CHANGING], loc="upper left", bbox_to_anchor=(0.08, 0.98), ncol=2, frameon=False, fontsize=BASE - 1)
    ax = fig.add_subplot(gs[2]); top = vw.head(15).iloc[::-1]
    ax.barh([c.replace("_", " ") for c in top.county_id], top.vw_index, color=[STATE_COLORS[s] for s in top.ST_ABBR], edgecolor="black", linewidth=0.3, height=0.7)
    ax.set_xlabel("Vulnerability-weighted exposure index"); ax.set_xlim(0, 1.05); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(axis="y", labelsize=BASE - 1); panel_label(ax, "c", box=False, x=0.0, y=1.08)
    ax.legend(handles=[Patch(facecolor=STATE_COLORS[s], edgecolor="black", label=STATE_NAMES[s]) for s in STATES if s in set(top.ST_ABBR)], frameon=False, loc="lower right", fontsize=BASE - 1)
    save(fig, f"{FIG}/fig06.png")
    numbers["fig6_total_1km"] = int(round(pop["All changing"].sum())); numbers["fig6_NI_1km"] = int(round(pop[NI].sum().sum())); numbers["fig6_top5"] = pop["All changing"].sort_values(ascending=False).head(5).round().to_dict(); numbers["fig6c_top6"] = vw.head(6)[["county_id", "vw_index"]].round(2).values.tolist()


# ------------------------------------------------------------------ Figure 7
def fig7():
    sv = pd.read_csv(f"{EX}/svi_by_state_category.csv"); ni = sv[sv.category.isin(NI) & sv.state.isin(STATES)].groupby("state")[["area_Low", "area_LowMedium", "area_MediumHigh", "area_High", "area_NoData"]].sum().reindex(STATES)
    tot = ni.sum(1); pct = ni.div(tot, axis=0) * 100
    fig, ax = plt.subplots(figsize=(W, 3.3)); bottom = np.zeros(len(STATES))
    for col, name in [("area_Low", "Low"), ("area_LowMedium", "Low-Medium"), ("area_MediumHigh", "Medium-High"), ("area_High", "High"), ("area_NoData", "No data")]:
        v = pct[col].values; ax.bar([STATE_NAMES[s] for s in STATES], v, bottom=bottom, color=SVI_COLORS[name], edgecolor="black", linewidth=0.3, label=name, width=0.62); bottom += v
    for i, s in enumerate(STATES): ax.text(i, 101.5, f"{tot[s]:.0f} km$^2$", ha="center", fontsize=BASE - 1)
    ax.set_ylabel("Share of hotspot area (%)"); ax.set_ylim(0, 112); ax.set_yticks([0, 20, 40, 60, 80, 100]); ax.spines[["top", "right"]].set_visible(False)
    legend_below(ax, [Patch(facecolor=SVI_COLORS[n], edgecolor="black", label=n) for n in ["Low", "Low-Medium", "Medium-High", "High", "No data"]], ncol=5, y=-0.12)
    save(fig, f"{FIG}/fig07.png"); numbers["fig7_pct_medhigh_high"] = ((pct.area_MediumHigh + pct.area_High).round(1)).to_dict()


# ------------------------------------------------------------------ Figure 8
def fig8():
    d = f"{EX}/svi_temporal"; tr = gpd.read_file(f"{d}/both_worsened_tracts_v2.gpkg"); tbl = pd.read_csv(f"{d}/svi_change_by_category.csv")
    fig = plt.figure(figsize=(W, GULF_H + 2.8)); gs = fig.add_gridspec(2, 1, height_ratios=[GULF_H, 2.8], hspace=0.35)
    ax = fig.add_subplot(gs[0]); basemap(ax); tr["share_pct"] = tr.share_both.fillna(0) * 100; sub = tr[tr.n_hot.fillna(0) > 0]
    norm = Normalize(0, 100); sub.plot(ax=ax, column="share_pct", cmap="Reds", edgecolor="#777777", linewidth=0.1, norm=norm, zorder=2)
    cb = plt.colorbar(ScalarMappable(norm=norm, cmap="Reds"), ax=ax, fraction=0.025, pad=0.01, shrink=0.75); cb.set_label("Hotspot area with rising\ninundation and rising SVI (%)"); cb.ax.tick_params(labelsize=BASE - 1)
    north_arrow(ax, x=0.965, y=0.86, size=0.08); scale_bar(ax, 100, x=0.05, y=0.10); panel_label(ax, "a")
    ax = fig.add_subplot(gs[1]); t = tbl[tbl.classification.str.endswith("Hot Spot")].sort_values("dsvi_mean")
    ax.barh([CAT_SHORT[c] for c in t.classification], t.dsvi_mean, color=["#b2182b" if v > 0 else "#2166ac" for v in t.dsvi_mean], edgecolor="black", linewidth=0.3, height=0.7)
    ax.axvline(0, color="black", lw=0.8); ax.set_xlabel("Mean change in SVI percentile, 2000-2022"); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(axis="y", labelsize=BASE - 1); panel_label(ax, "b", x=0.955, y=0.08)
    save(fig, f"{FIG}/fig08.png"); numbers["fig8_dsvi_by_category"] = t.set_index("classification").dsvi_mean.round(3).to_dict()


# ------------------------------------------------------------------ Figure 9
def fig9():
    sv = pd.read_csv(f"{EX}/svi_by_county_category.csv"); ni = sv[sv.category.isin(NI)].groupby(["county", "state"]).area_vulnerable_km2.sum().reset_index().sort_values("area_vulnerable_km2", ascending=False).head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(W, 3.2)); ax.barh([county_name(c) for c in ni.county], ni.area_vulnerable_km2, color=[STATE_COLORS[s] for s in ni.state], edgecolor="black", linewidth=0.3, height=0.7)
    ax.set_xlabel("Area in medium-high or high SVI tracts (km$^2$)"); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(axis="y", labelsize=BASE - 1)
    ax.legend(handles=[Patch(facecolor=STATE_COLORS[s], edgecolor="black", label=STATE_NAMES[s]) for s in STATES if s in set(ni.state)], frameon=False, loc="lower right", fontsize=BASE - 1)
    save(fig, f"{FIG}/fig09.png"); numbers["fig9_top10"] = ni.iloc[::-1][["county", "area_vulnerable_km2"]].round(1).values.tolist()


# ------------------------------------------------------------------ Figures 10 and 11
def fig10_11():
    fac = pd.read_csv(f"{EX}/energy/facility_exposure_all.csv"); og = fac[fac.layer != "power"]; pw = fac[fac.layer == "power"]
    markers = {"refineries": ("o", "Petroleum refinery"), "pol_terminals": ("s", "POL terminal"), "ngp_plants": ("^", "Gas processing plant"), "lng": ("D", "LNG terminal"), "spr": ("*", "SPR site")}
    fig, axes = plt.subplots(2, 1, figsize=(W, 2 * GULF_H + 1.6)); fig.subplots_adjust(hspace=0.55)
    ax = axes[0]; basemap(ax)
    for layer, (m, lab) in markers.items():
        d = og[og.layer == layer]
        for st, col in STATUS_COLORS.items():
            dd = d[d.status == st]; ax.scatter(dd.lon, dd.lat, marker=m, s=14 if layer != "spr" else 40, c=col, edgecolors="black", linewidths=0.3, zorder=4 if st != "Not Exposed" else 3)
    north_arrow(ax, x=0.965, y=0.86, size=0.08); scale_bar(ax, 100, x=0.05, y=0.10); panel_label(ax, "a")
    h1 = [Line2D([0], [0], marker=m, color="w", markerfacecolor="#ffffff", markeredgecolor="black", markersize=6, label=lab) for m, lab in markers.values()]
    h2 = [Patch(facecolor=c, edgecolor="black", label=STATUS_LABELS[k]) for k, c in STATUS_COLORS.items()]
    legend_below(ax, h1 + h2, ncol=3, y=-0.17, fontsize=BASE - 1.5)
    ax = axes[1]; basemap(ax)
    for st, col in STATUS_COLORS.items():
        d = pw[pw.status == st]; ax.scatter(d.lon, d.lat, s=np.clip(d.cap.fillna(1), 1, 4000) / 60 + 3, c=col, edgecolors="black", linewidths=0.3, alpha=0.9, zorder=4 if st != "Not Exposed" else 3)
    north_arrow(ax, x=0.965, y=0.86, size=0.08); scale_bar(ax, 100, x=0.05, y=0.10); panel_label(ax, "b")
    hs = [Line2D([0], [0], marker="o", color="w", markerfacecolor="#ffffff", markeredgecolor="black", markersize=np.sqrt(s / 60 + 3), label=f"{s:,} MW") for s in [100, 1000, 3000]]
    legend_below(ax, h2 + hs, ncol=3, y=-0.17, fontsize=BASE - 1.5)
    save(fig, f"{FIG}/fig10.png")
    fuel = pd.read_csv(f"{EX}/energy/power_by_fuel.csv").set_index("fuel_group"); fuel = fuel[fuel.cap_total > 0].sort_values("cap_total", ascending=False)
    fig, ax = plt.subplots(figsize=(W, 3.2)); x = np.arange(len(fuel)); w = 0.27
    ax.bar(x - w, fuel.cap_total / 1000, w, color="#bdbdbd", edgecolor="black", linewidth=0.3, label="Total capacity")
    ax.bar(x, fuel.cap_exposed.fillna(0) / 1000, w, color=STATUS_COLORS["Other Hot Spot"], edgecolor="black", linewidth=0.3, label="Within 1.5 km of any changing hotspot")
    ni_cap = pw[pw.exposed_nhs_ihs == True].groupby("fuel_group").cap.sum().reindex(fuel.index).fillna(0)
    ax.bar(x + w, ni_cap / 1000, w, color=STATUS_COLORS["NHS+IHS"], edgecolor="black", linewidth=0.3, label="Within 1.5 km of a New or Intensifying Hotspot")
    for i, (tot, ex) in enumerate(zip(fuel.cap_total, fuel.cap_exposed.fillna(0))): ax.text(i, ex / 1000 + 0.6, f"{100*ex/tot:.0f}%", ha="center", fontsize=BASE - 2)
    ax.set_xticks(x); ax.set_xticklabels(fuel.index, rotation=25, ha="right"); ax.set_ylabel("Generating capacity (GW)"); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=BASE - 1, loc="upper right")
    save(fig, f"{FIG}/fig11.png"); numbers["fig11_pct_exposed_by_fuel"] = (100 * fuel.cap_exposed.fillna(0) / fuel.cap_total).round(1).to_dict(); numbers["fig11_columns"] = list(fuel.columns)


# ------------------------------------------------------------------ Figure 12 (site maps on NAIP imagery, per-pixel Gi* trend)
def site_map(ax, row, letter, cats=CHANGING, half_km=2.3, deg_ticks=0.02, cax=None):
    cid = row.county_id; g = zarr.open(f"{EHA}/{cid}_eha.zarr", "r"); cls = g["classification"][:].astype(str); sl = g["trend_slope"][:]; lat, lon = g["lat"][:], g["lon"][:]; res = abs(lat[1] - lat[0])
    site_axes(ax, row.lon, row.lat, half_km=half_km, deg_ticks=deg_ticks); satellite(ax, *ax.get_xlim(), *ax.get_ylim(), source=SAT)
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim(); ii = np.where((lat >= y0 - res) & (lat <= y1 + res))[0]; jj = np.where((lon >= x0 - res) & (lon <= x1 + res))[0]
    vals = [sl[i, j] for i in ii for j in jj if cls[i, j] in cats]; vmax = max(0.05, float(np.nanmax(np.abs(vals)))) if vals else 0.1; norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax); cmap = plt.get_cmap("RdBu_r")
    for i in ii:
        for j in jj:
            if cls[i, j] in cats: ax.add_patch(Rectangle((lon[j] - res / 2, lat[i] - res / 2), res, res, facecolor=cmap(norm(sl[i, j])), edgecolor="white", linewidth=0.25, alpha=0.75, zorder=3))
    buffer_ellipse(ax, row.lon, row.lat, 1500, edgecolor="white", linestyle="--", linewidth=1.6, zorder=5, path_effects=HALO(1.6)); ax.plot(row.lon, row.lat, marker="s", color="yellow", markeredgecolor="black", markersize=9, zorder=6)
    cb = plt.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal") if cax is not None else plt.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, orientation="horizontal", fraction=0.05, pad=0.16, aspect=28)
    cb.set_label("Sen's slope of the Gi* z-score (per year)", fontsize=BASE - 1); cb.ax.tick_params(labelsize=BASE - 1.5)
    cats_in = {}
    for i in ii:
        for j in jj:
            c = cls[i, j]
            if c in cats and ((lon[j] - row.lon) * np.cos(np.deg2rad(row.lat)) * 111320) ** 2 + ((lat[i] - row.lat) * 111320) ** 2 <= 1500 ** 2: cats_in[c] = cats_in.get(c, 0) + 1
    panel_label(ax, letter); ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    return cats_in


def fig12():
    fac = pd.read_csv(f"{EX}/energy/facility_exposure_all.csv"); fac = fac[fac.exposed_any & fac.mean_trend_slope.notna()]
    og = fac[fac.layer != "power"].sort_values("mean_trend_slope", ascending=False).head(15); pw = fac[fac.layer == "power"].sort_values("mean_trend_slope", ascending=False).head(15)
    H0 = 8.6; DH = float(os.environ.get("FIG12_DH", "1.2")); SH = float(os.environ.get("FIG12_SHIFT", "0.33"))  # DH: extra height of the bar panels, SH: blank band removed above the maps (in)
    H = H0 + DH - SH; fy = lambda f: f * H0 / H   # old figure fraction -> new (same inches from the bottom) for the map panels
    fig = plt.figure(figsize=(W, H))
    for k, (d, letter, x0) in enumerate([(og, "a", 0.265), (pw, "b", 0.765)]):
        ax = fig.add_axes([x0, (0.615 * H0 - SH) / H, 0.215, (0.32 * H0 + DH) / H]); dd = d.iloc[::-1]
        lab = [textwrap.fill(f"{n.strip().title()}\u00a0({c.rsplit('_', 1)[1]})", width=int(os.environ.get("FIG12_WRAP", "40"))).replace("\u00a0", " ") for n, c in zip(dd.fac_name, dd.county_id)]
        ax.barh(np.arange(len(lab)), dd.mean_trend_slope, color=[STATUS_COLORS[s] for s in dd.status], edgecolor="black", linewidth=0.3, height=0.72)
        ax.set_xlabel("Mean Sen's slope of the Gi*\nz-score within 1.5 km (per year)", fontsize=BASE - 1.5); ax.set_yticks(np.arange(len(lab))); ax.set_yticklabels(lab, fontsize=7, linespacing=float(os.environ.get("FIG12_LS", "1.15"))); ax.tick_params(axis="x", labelsize=BASE - 1.5); ax.spines[["top", "right"]].set_visible(False); panel_label(ax, letter, box=False, x=0.0, y=1.03)
    fig.legend(handles=[Patch(facecolor=STATUS_COLORS[k], edgecolor="black", label=STATUS_LABELS[k]) for k in ["NHS+IHS", "Other Hot Spot"]], loc="lower center", bbox_to_anchor=(0.5, (0.945 * H0 + DH - SH) / H), ncol=2, frameon=False, fontsize=BASE - 1)
    pw_pick = pw[pw.county_id != og.iloc[0].county_id] if (pw.county_id != og.iloc[0].county_id).any() else pw
    info = {}
    for k, (d, letter, x0) in enumerate([(og, "c", 0.085), (pw_pick, "d", 0.585)]):
        row = d.iloc[0]; ax = fig.add_axes([x0, fy(0.215), 0.40, fy(0.283)]); cax = fig.add_axes([x0 + 0.02, fy(0.135), 0.36, fy(0.014)])
        info[letter] = dict(name=row.fac_name, county=row.county_id, cap=float(row.cap) if row.layer == "power" else None, cats=site_map(ax, row, letter, cax=cax))
        if SAT == "naip": NAIP_SITES[f"Figure 12{letter}"] = dict(facility=row.fac_name, county=row.county_id, lon=float(row.lon), lat=float(row.lat), half_km=2.3, **mapstyle.NAIP_LOG[-1])
    save(fig, f"{FIG}/fig12.png"); numbers["fig12_sites"] = info; numbers["fig12_top_oilgas"] = og.head(3)[["fac_name", "county_id", "mean_trend_slope"]].round(4).values.tolist(); numbers["fig12_top_power"] = pw.head(3)[["fac_name", "county_id", "cap", "mean_trend_slope"]].round(4).values.tolist()


# ------------------------------------------------------------------ Figures 13, 14, 15
def fig13_14_15():
    P = f"{EX}/projection"; pts = []
    for s in sorted(glob.glob(f"{P}/*_proj.zarr")):
        g = zarr.open(s, "r"); nh = g["strict_newly_hot_2044"][:].astype(bool); lat, lon = g["lat"][:], g["lon"][:]; ii, jj = np.where(nh)
        if len(ii): pts.append(pd.DataFrame(dict(lon=lon[jj], lat=lat[ii])))
    pts = pd.concat(pts, ignore_index=True)
    fig = plt.figure(figsize=(W, GULF_H)); ax = fig.add_axes([0.07, 0.12, 0.92, 0.86]); gulf_axes(fig, ax=ax); ax.scatter(pts.lon, pts.lat, s=1.8, c="#d7191c", marker="o", linewidths=0, zorder=3, rasterized=True)
    ax.legend(handles=[Line2D([0], [0], marker="o", color="w", markerfacecolor="#d7191c", markersize=7, label="Projected new hotspot pixels by 2044")], loc="lower center", bbox_to_anchor=(0.56, 0.02), frameon=True, fontsize=BASE - 1)
    save(fig, f"{FIG}/fig13.png"); nh = pd.read_csv(f"{P}/newly_hot_by_state.csv", index_col=0); numbers["fig13_strict_newly_hot_2044_km2"] = nh.strict_newly_hot_2044_km2.round(1).to_dict(); numbers["fig13_pixels"] = int(len(pts))
    pop = pd.read_csv(f"{P}/population_newly_hot_2044_by_county.csv").set_index("county")
    fig = plt.figure(figsize=(W, GULF_H + 3.0)); gs = fig.add_gridspec(2, 1, height_ratios=[GULF_H, 3.0], hspace=0.35)
    ax = fig.add_subplot(gs[0]); choropleth(ax, pop.population_newly_hot_2044, cmap="PuRd", label="Residents within 1 km"); state_box(ax, pop.groupby("state").population_newly_hot_2044.sum().to_dict(), "residents", loc=(0.30, 0.07)); panel_label(ax, "a")
    top = pop.sort_values("population_newly_hot_2044", ascending=False).head(10).iloc[::-1]; ax = fig.add_subplot(gs[1])
    ax.barh([county_name(c) for c in top.index], top.population_newly_hot_2044 / 1000, color=[STATE_COLORS[s] for s in top.state], edgecolor="black", linewidth=0.3, height=0.7)
    ax.set_xlabel("Residents within 1 km of projected new hotspots (thousands)"); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(axis="y", labelsize=BASE - 1); panel_label(ax, "b", box=False, x=0.0, y=1.08)
    ax.legend(handles=[Patch(facecolor=STATE_COLORS[s], edgecolor="black", label=STATE_NAMES[s]) for s in STATES if s in set(top.state)], frameon=False, loc="lower right", fontsize=BASE - 1)
    save(fig, f"{FIG}/fig14.png"); numbers["fig14_total"] = int(round(pop.population_newly_hot_2044.sum())); numbers["fig14_top5"] = top.iloc[::-1].head(5).population_newly_hot_2044.round().to_dict()
    fe = pd.read_csv(f"{P}/facilities_newly_exposed_2044.csv"); fe = fe[fe.newly_exposed_2044]; fac = pd.read_csv(f"{EX}/energy/facility_exposure_all.csv")
    pick = fe[fe.fac_name.str.contains("WESTHOLLOW", case=False)]; row = fac[(fac.fac_name == pick.iloc[0].fac_name) & (fac.county_id == pick.iloc[0].county_id)].iloc[0]
    g = zarr.open(f"{P}/{row.county_id}_proj.zarr", "r"); nh = g["strict_newly_hot_2044"][:]; lat, lon = g["lat"][:], g["lon"][:]; res = abs(lat[1] - lat[0])
    fig, ax = plt.subplots(figsize=(W, 6.3)); site_axes(ax, row.lon, row.lat, half_km=2.3); satellite(ax, *ax.get_xlim(), *ax.get_ylim(), source=SAT)
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim(); ii, jj = np.where(nh); n_in = 0
    for i, j in zip(ii, jj):
        if y0 - res <= lat[i] <= y1 + res and x0 - res <= lon[j] <= x1 + res:
            ax.add_patch(Rectangle((lon[j] - res / 2, lat[i] - res / 2), res, res, facecolor="#d7191c", edgecolor="white", linewidth=0.3, alpha=0.55, zorder=3))
            if ((lon[j] - row.lon) * np.cos(np.deg2rad(row.lat)) * 111320) ** 2 + ((lat[i] - row.lat) * 111320) ** 2 <= 1500 ** 2: n_in += 1
    buffer_ellipse(ax, row.lon, row.lat, 1500, edgecolor="#00e5ff", linestyle="--", linewidth=1.8, zorder=5, path_effects=HALO(1.8)); ax.plot(row.lon, row.lat, marker="*", color="yellow", markeredgecolor="black", markersize=16, zorder=6)
    ax.legend(handles=[Patch(facecolor="#d7191c", alpha=0.6, edgecolor="white", label="Projected new hotspot pixel by 2044"), Line2D([0], [0], color="#00e5ff", linestyle="--", linewidth=1.8, label="1.5 km facility buffer", path_effects=HALO(1.8)), Line2D([0], [0], marker="*", color="w", markerfacecolor="yellow", markeredgecolor="black", markersize=12, label="Reported facility location")], loc="lower left", fontsize=BASE - 1, frameon=True, framealpha=0.9)
    if SAT == "naip": NAIP_SITES["Figure 15"] = dict(facility=row.fac_name, county=row.county_id, lon=float(row.lon), lat=float(row.lat), half_km=2.3, **mapstyle.NAIP_LOG[-1])
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); save(fig, f"{FIG}/fig15.png"); numbers["fig15_facility"] = [row.fac_name, row.county_id, n_in]
    numbers["fig15_newly_exposed_facilities"] = fe[["layer", "fac_name", "county_id"]].values.tolist()


def fig16():
    """Figure 16 (paper Results, Sensitivity analysis and validation): (a) significantly rising and falling area by state, GWP against the
    JRC Landsat monthly history on the same pixels and years; (b) mean Sentinel-2 water fraction on GWP water and non-water dates by
    stratum, with the one-sided Wilcoxon p-value."""
    nb = pd.read_csv(f"{O}/supplement/S7_jrc_monthly_net_balance_by_state.csv"); summ = pd.read_csv(f"{O}/supplement/S8_s2_paired_summary_by_stratum.csv")
    STRATA = ["NI_DEV", "NI_NAT", "DIM_DEV", "DIM_NAT", "OTH_DEV", "OTH_NAT"]; SROW = {"NI_DEV": "N+I developed", "NI_NAT": "N+I natural", "DIM_DEV": "Dim. developed", "DIM_NAT": "Dim. natural", "OTH_DEV": "Other developed", "OTH_NAT": "Other natural"}
    fig = plt.figure(figsize=(W, 3.7)); gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], wspace=0.36)
    # (a) net balance by state, two records on the same pixels
    ax = fig.add_subplot(gs[0, 0]); states = ["TX", "LA", "MS", "AL", "FL"]; x = np.arange(len(states)); w = 0.2
    g = nb[nb.record == "GWP 2003-2021 same pixels"].set_index("state").reindex(states); j = nb[nb.record == "JRC monthly 2003-2021"].set_index("state").reindex(states)
    bars = [(x - 1.5 * w, g.sig_up_km2, "#b2182b", None, "GWP, rising"), (x - 0.5 * w, j.sig_up_km2, "#b2182b", "////", "JRC, rising"),
            (x + 0.5 * w, g.sig_dn_km2, "#2166ac", None, "GWP, falling"), (x + 1.5 * w, j.sig_dn_km2, "#2166ac", "////", "JRC, falling")]
    for xx, v, c, h, lab in bars:
        ax.bar(xx, v, w, color=c, hatch=h, edgecolor="white" if h else c, linewidth=0.4, label=lab)
        for xi, vi in zip(xx, v): ax.text(xi, vi + 40, f"{vi:,.0f}", ha="center", va="bottom", fontsize=BASE - 3.5, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels([STATE_NAMES[s] for s in states], rotation=30, ha="right", fontsize=BASE - 1); ax.set_ylabel("Area with a significant trend (km²)"); ax.set_ylim(0, 1.3 * max(g.sig_up_km2.max(), g.sig_dn_km2.max(), j.sig_up_km2.max(), j.sig_dn_km2.max()))
    ax.spines[["top", "right"]].set_visible(False); panel_label(ax, "a", box=False, x=0.0, y=1.06)
    legend_below(ax, [Patch(facecolor=c, hatch=h, edgecolor="white" if h else c, label=lab) for _, _, c, h, lab in bars], ncol=2, y=-0.34, fontsize=BASE - 1.5)
    # (b) paired Sentinel-2 water fraction: GWP water dates against non-water dates, by stratum, with the Wilcoxon p-value
    from scipy.stats import wilcoxon
    d = pd.read_csv(f"{O}/validation_imagery/paired_verdicts_by_pixel.csv").dropna(subset=["water_mean", "dry_mean"])
    STRATA = ["NI_NAT", "DIM_NAT", "OTH_NAT", "NI_DEV", "DIM_DEV", "OTH_DEV"]; SROW = {"NI_NAT": "N+I\nnatural", "DIM_NAT": "Dim.\nnatural", "OTH_NAT": "Other\nnatural", "NI_DEV": "N+I\ndev.", "DIM_DEV": "Dim.\ndev.", "OTH_DEV": "Other\ndev."}
    def ptxt(p): return "p < 0.001" if p < 0.001 else f"p = {p:.2f}" if p >= 0.01 else f"p = {p:.3f}"
    ax = fig.add_subplot(gs[0, 1]); x = np.arange(len(STRATA)); w = 0.36; rows = []
    for s_ in STRATA:
        gg = d[d.stratum == s_]; rows.append((100 * gg.water_mean.mean(), 100 * gg.dry_mean.mean(), 100 * (gg.water_mean - gg.dry_mean).mean(), wilcoxon(gg.water_mean, gg.dry_mean, alternative="greater").pvalue, len(gg)))
    ax.bar(x - w / 2, [r[0] for r in rows], w, color="#2166ac"); ax.bar(x + w / 2, [r[1] for r in rows], w, color="#bdbdbd")
    for xi, r in zip(x, rows): ax.text(xi + (0.12 if xi == 0 else 0), max(r[0], r[1]) + 2, f"{r[2]:+.1f} pp\n{ptxt(r[3])}", ha="center", va="bottom", fontsize=BASE - 3)
    ax.axvline(2.5, color="#999999", lw=0.6, ls="--"); ax.set_xticks(x); ax.set_xticklabels([SROW[s_] + f"\nn={r[4]}" for s_, r in zip(STRATA, rows)], fontsize=BASE - 2.5)
    ax.set_ylabel("Mean Sentinel-2 water fraction\nof the footprint (%)"); ax.set_ylim(0, 70); ax.spines[["top", "right"]].set_visible(False); panel_label(ax, "b", box=False, x=0.0, y=1.06)
    legend_below(ax, [Patch(facecolor="#2166ac", label="GWP water dates"), Patch(facecolor="#bdbdbd", label="GWP non-water dates")], ncol=1, y=-0.30, fontsize=BASE - 1.5)
    numbers["fig16_paired"] = {s_: [round(r[2], 2), round(r[3], 4), r[4]] for s_, r in zip(STRATA, rows)}
    save(fig, f"{FIG}/fig16.png"); numbers["fig16_gwp_tx"] = [float(g.sig_up_km2["TX"]), float(g.sig_dn_km2["TX"])]; numbers["fig16_jrc_tx"] = [float(j.sig_up_km2["TX"]), float(j.sig_dn_km2["TX"])]

FIGS = {3: fig3, 4: fig4, 5: fig5, 6: fig6, 7: fig7, 8: fig8, 9: fig9, 10: fig10_11, 12: fig12, 13: fig13_14_15, 16: fig16}
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*", type=int); a = ap.parse_args()
    for k, fn in FIGS.items():
        if a.only and k not in a.only: continue
        try: fn(); print("figure", k, "done", flush=True)
        except Exception as e:
            import traceback; traceback.print_exc(); print("figure", k, "FAILED", repr(e), flush=True)
    NUM = f"{FIG}/figure_numbers.json"   # numbers quoted in the captions
    old = json.load(open(NUM)) if os.path.exists(NUM) else {}
    old.update({k: v for k, v in numbers.items()}); json.dump(old, open(NUM, "w"), indent=1, default=str)
    if NAIP_SITES: json.dump(NAIP_SITES, open(f"{FIG}/naip_sources.json", "w"), indent=1, default=str)

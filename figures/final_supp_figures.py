"""Supplementary Figures 1 to 11, written as <root>/final/supplement/FigSn-k.png (internal file names, e.g. FigS1-1.png =
Supplementary Figure 1; the mapping is in supp_figure_files.py and RUN_ORDER.md).
Same style as the main figures: printed width 6.5 in, 9 pt text, panel letters, no titles.
Usage: python final_supp_figures.py [s1 s1s s2 s4 s7 s8 s9]   (default: all)"""
import glob, os, json
import numpy as np, pandas as pd, zarr, geopandas as gpd
import matplotlib.image as mpimg
from matplotlib.colors import TwoSlopeNorm, Normalize, ListedColormap
from matplotlib.cm import ScalarMappable
from mapstyle import *
from supp_figure_files import FIGURE_MAP

W = 6.5; GULF_H = 3.05; SUP = f"{O}/supplement"; VAL = f"{O}/validation_imagery"; AF = f"{O}/annual_frequency"; numbers = {}
STRATA = ["NI_DEV", "NI_NAT", "DIM_DEV", "DIM_NAT", "OTH_DEV", "OTH_NAT"]
SLAB = {"NI_DEV": "New/Intens.\ndeveloped", "NI_NAT": "New/Intens.\nnatural", "DIM_DEV": "Diminishing\ndeveloped", "DIM_NAT": "Diminishing\nnatural", "OTH_DEV": "Other hot\ndeveloped", "OTH_NAT": "Other hot\nnatural"}
SROW = {"NI_DEV": "N+I developed", "NI_NAT": "N+I natural", "DIM_DEV": "Dim. developed", "DIM_NAT": "Dim. natural", "OTH_DEV": "Other developed", "OTH_NAT": "Other natural"}
def out(old):
    """Output path of a figure by its internal number (supp_figure_files.py); figures not in the supplement go to a side folder."""
    if old in FIGURE_MAP: return f"{SFIG}/{FIGURE_MAP[old][2]}"
    os.makedirs(f"{SFIG}/dropped", exist_ok=True); return f"{SFIG}/dropped/old{old}.png"
def study_mask():
    return assemble(lambda cid: (lambda g: (g["mask"][:].astype(np.float32), g["lat"][:], g["lon"][:], g["mask"][:].astype(bool)))(zarr.open(f"{EHA}/{cid}_eha.zarr", "r")), fill=0) > 0


# ------------------------------------------------------------------ Supplementary Figure 1 reliability map, Supplementary Figure 2 by state and year
def s1_reliability():
    g = zarr.open(f"{O}/reliability/reliability_pixel_trend.zarr", "r"); mean = g["mean"][:]; lat, lon = g["lat"][:], g["lon"][:]
    assert mean.shape == (NY, NX), (mean.shape, NY, NX)
    sm = study_mask(); show = np.where(sm & np.isfinite(mean), mean, np.nan); ii, jj = np.where(np.isfinite(show))
    # DLR codes land pixels that were never classified as water as 101 (no reliability value): draw them in grey so they are not read as gaps
    rel = zarr.open(f"{R}/obs_layers/annual_reliability.zarr", "r")["reliability"]; never = np.all(rel[:20] == 101, axis=0) & sm & ~np.isfinite(mean); i2, j2 = np.where(never)
    fig = plt.figure(figsize=(W, GULF_H + 0.75)); ax = fig.add_axes([0.07, 0.22, 0.86, 0.76]); basemap(ax)
    ax.scatter(LON[j2], LAT[i2], c="#c8c8c8", s=1.6, linewidths=0, zorder=2.5, rasterized=True)
    im = ax.scatter(LON[jj], LAT[ii], c=show[ii, jj], cmap="viridis", vmin=0, vmax=100, s=1.6, linewidths=0, zorder=3, rasterized=True); counties.boundary.plot(ax=ax, edgecolor=EDGE, linewidth=0.3, zorder=2)
    cb = plt.colorbar(im, ax=ax, fraction=0.025, pad=0.01, shrink=0.8); cb.set_label("Days with an actual MODIS observation (%)"); cb.ax.tick_params(labelsize=BASE - 1)
    legend_below(ax, [Patch(facecolor="#c8c8c8", label="Never classified as water in the GWP record (no reliability value in the DLR layers)")], ncol=1, y=-0.22)
    north_arrow(ax, x=0.965, y=0.86, size=0.08); scale_bar(ax, 100, x=0.05, y=0.10); save(fig, out(1)); numbers["S1-1_never_water_px"] = int(never.sum()); numbers["S1-1_valued_px"] = int(len(ii))
    sy = pd.read_csv(f"{SUP}/S1_reliability_by_state_year.csv"); fig, ax = plt.subplots(figsize=(W, 3.0))
    for st in STATES:
        d = sy[sy.state == st]; ax.plot(d.year, d["mean"], marker="o", ms=3, lw=1.2, color=STATE_COLORS[st], label=STATE_NAMES[st])
    ax.set_xlabel("Year"); ax.set_ylabel("Days with an actual MODIS\nobservation (% of the year)"); ax.set_ylim(0, 60); ax.set_xticks(range(2003, 2023, 2)); ax.spines[["top", "right"]].set_visible(False)
    legend_below(ax, [Line2D([0], [0], color=STATE_COLORS[s], marker="o", ms=4, lw=1.2, label=STATE_NAMES[s]) for s in STATES], ncol=5, y=-0.20); save(fig, out(2))


# ------------------------------------------------------------------ Supplementary Figure 10 Sentinel-1
def s1_sentinel1():
    chk = pd.read_csv(f"{VAL}/s1_checks.csv"); pair = pd.read_csv(f"{VAL}/s1_paired_by_pixel.csv"); pdb = pd.read_csv(f"{VAL}/s1_paired_db_by_pixel.csv")
    fig = plt.figure(figsize=(W, 6.6)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.45, wspace=0.35)
    ax = fig.add_subplot(gs[0, 0])
    for lc, c, m in [("NAT", "#1b7837", "o"), ("DEV", "#762a83", "s")]:
        g = pair[pair.lc == lc]; ax.scatter(100 * g.dry_dates, 100 * g.water_dates, s=9, c=c, marker=m, alpha=0.6, linewidths=0, label=f"{'natural' if lc == 'NAT' else 'developed'} (n={len(g)}, mean {100*g['diff'].mean():+.1f} pp)")
    ax.plot([0, 100], [0, 100], "k-", lw=0.7); ax.set_xlabel("Sentinel-1 water fraction,\nGWP non-water dates (%)"); ax.set_ylabel("Sentinel-1 water fraction,\nGWP water dates (%)"); ax.legend(fontsize=BASE - 3, frameon=False, loc="upper left"); ax.set_xlim(-2, 102); ax.set_ylim(-2, 102); panel_label(ax, "a", box=False, x=0.86, y=0.10)
    ax = fig.add_subplot(gs[0, 1]); data = [pdb[pdb.stratum == s].ddb.values for s in STRATA]
    bp = ax.boxplot(data, positions=np.arange(len(STRATA)), widths=0.6, showfliers=False, patch_artist=True, medianprops=dict(color="k"))
    for b, s in zip(bp["boxes"], STRATA): b.set_facecolor("#c2a5cf" if s.endswith("DEV") else "#a6dba0")
    for k, s in enumerate(STRATA): g = pdb[pdb.stratum == s]; ax.text(k, 4.0 + (1.4 if k % 2 else 0), f"{100*(g.ddb<0).mean():.0f}% lower\n{g.ddb.mean():+.2f} dB", ha="center", va="bottom", fontsize=BASE - 3.5)
    ax.axhline(0, color="k", lw=0.7); ax.set_xticks(np.arange(len(STRATA))); ax.set_xticklabels([SROW[s] for s in STRATA], fontsize=BASE - 3, rotation=35, ha="right"); ax.set_ylabel("Median VV, water dates\nminus non-water dates (dB)"); ax.set_ylim(-7.5, 7.4); panel_label(ax, "b", box=False, x=0.0, y=1.06)
    ax = fig.add_subplot(gs[1, :]); w = chk[(chk.kind == "water") & chk.gwp_observed.isin([0, 1])]
    vals = [(100 * (w[w.gwp_observed == o].s1_water_frac >= 0.1).mean(), w[w.gwp_observed == o].s1_median_db.mean(), len(w[w.gwp_observed == o])) for o in [1, 0]]
    x = np.arange(2); ax.bar(x - 0.18, [v[0] for v in vals], 0.34, color="#2166ac", label="GWP water dates with Sentinel-1-derived water in at least 10% of the footprint (%)"); ax2 = ax.twinx(); ax2.bar(x + 0.18, [-v[1] for v in vals], 0.34, color="#b2182b", label="mean VV backscatter (-dB)")
    for k, v in enumerate(vals): ax.text(k - 0.18, v[0] + 1, f"{v[0]:.0f}%", ha="center", fontsize=BASE - 1); ax2.text(k + 0.18, -v[1] + 0.15, f"{v[1]:.1f} dB", ha="center", fontsize=BASE - 1)
    ax.set_xticks(x); ax.set_xticklabels([f"GWP water dates with an actual\nMODIS observation (n={vals[0][2]:,})", f"GWP water dates that were\ngap-filled (n={vals[1][2]:,})"], fontsize=BASE - 1); ax.set_ylim(0, 70); ax2.set_ylim(0, 16)
    ax.set_ylabel("Share of GWP water dates (%)"); ax2.set_ylabel("Mean VV backscatter (-dB)"); panel_label(ax, "c", box=False, x=0.95, y=0.95)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, fontsize=BASE - 2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    save(fig, out(12))


# ------------------------------------------------------------------ Supplementary Figure 3 anomaly map, Supplementary Figure 4 daily series
def s2_defect():
    grid = np.full((NY, NX), np.nan, np.float32)
    for s in sorted(glob.glob(f"{AF}/*_annual_freq.zarr")):
        g = zarr.open(s, "r"); f = g["freq"][:]; years = g["years"][:]; land = g["land"][:].astype(bool); lat, lon = g["lat"][:], g["lon"][:]
        clim = np.nanmean(f[years <= 2022], axis=0); cur = f[years == 2023][0]
        with np.errstate(invalid="ignore", divide="ignore"): rel = np.where(land & (clim >= 5), 100 * (cur / clim - 1), np.nan)
        r0 = int(np.argmin(np.abs(LAT - lat[0]))); c0 = int(np.argmin(np.abs(LON - lon[0]))); sub = grid[r0:r0 + rel.shape[0], c0:c0 + rel.shape[1]]; ok = np.isfinite(rel) & ~np.isfinite(sub); sub[ok] = rel[ok]
    fig = plt.figure(figsize=(W, GULF_H + 0.6)); ax = fig.add_axes([0.07, 0.2, 0.86, 0.78]); basemap(ax)
    im = ax.imshow(grid, extent=EXTENT, cmap="RdBu", norm=TwoSlopeNorm(vcenter=0, vmin=-100, vmax=100), interpolation="nearest", zorder=2); counties.boundary.plot(ax=ax, edgecolor=EDGE, linewidth=0.3, zorder=3)
    lat_line = np.linspace(EXTENT[2], EXTENT[3], 200); ax.plot(-80.0 / np.cos(np.deg2rad(lat_line)), lat_line, "k--", lw=1.0, zorder=4); ax.plot([EXTENT[0], EXTENT[1]], [30, 30], "k:", lw=1.0, zorder=4)
    cb = plt.colorbar(im, ax=ax, fraction=0.025, pad=0.01, shrink=0.8); cb.set_label("2023 water days relative to\nthe 2003-2022 mean (%)"); cb.ax.tick_params(labelsize=BASE - 1)
    north_arrow(ax, x=0.965, y=0.86, size=0.08); scale_bar(ax, 100, x=0.05, y=0.10)
    legend_below(ax, [Line2D([0], [0], color="k", linestyle="--", lw=1, label="MODIS tile boundary h09 | h10"), Line2D([0], [0], color="k", linestyle=":", lw=1, label="MODIS tile boundary v05 | v06")], ncol=2, y=-0.14); save(fig, out(3))
    d = pd.read_csv(f"{O}/sensitivity/daily_water_fraction_by_state.csv", parse_dates=["date"]).set_index("date")
    d.loc["2021-06-02"] = np.nan  # the one day missing from the product: a gap, not zero
    clim = d.loc["2003":"2022"].groupby([d.loc["2003":"2022"].index.month, d.loc["2003":"2022"].index.day]).mean()
    fig, axes = plt.subplots(5, 1, figsize=(W, 7.2), sharex=True); fig.subplots_adjust(hspace=0.25)
    for ax, st, letter in zip(axes, ["LA", "FL", "TX", "MS", "AL"], "abcde"):
        x = d.loc["2021":"2024"]; cl = np.array([clim.loc[(t.month, t.day), st] if (t.month, t.day) in clim.index else np.nan for t in x.index])
        ax.plot(x.index, cl, color="#d6604d", lw=0.9, label="2003-2022 day-of-year mean"); ax.plot(x.index, x[st], color="#2166ac", lw=0.9, label="daily share, 2021-2024")
        ax.set_ylabel(f"{STATE_NAMES[st]}\n(% of land pixels)", fontsize=BASE - 1); ax.spines[["top", "right"]].set_visible(False); panel_label(ax, letter, box=False, x=0.005, y=0.95)
    axes[-1].set_xlabel("Date"); legend_below(axes[-1], [Line2D([0], [0], color="#2166ac", lw=1.2, label="Daily share of land pixels classified as water, 2021-2024"), Line2D([0], [0], color="#d6604d", lw=1.2, label="2003-2022 day-of-year mean")], ncol=2, y=-0.42)
    save(fig, out(4))


# ------------------------------------------------------------------ state series (not in the paper), Supplementary Figure 5 slope map, Supplementary Figure 6 slope signs
def s4_slopes():
    sm = pd.read_csv(f"{SUP}/S4_state_mean_frequency_timeseries.csv"); fig, ax = plt.subplots(figsize=(W, 3.0))
    for st in STATES:
        y = sm[st].values.astype(float); yrs = sm.year.values; ax.plot(yrs[yrs != 2023], y[yrs != 2023], marker="o", ms=3, lw=1.2, color=STATE_COLORS[st], label=STATE_NAMES[st]); ax.plot(yrs[yrs == 2023], y[yrs == 2023], marker="o", ms=4, mfc="white", mec=STATE_COLORS[st], lw=0)
    ax.set_xlabel("Year"); ax.set_ylabel("Mean annual inundation\nfrequency (% of days)"); ax.set_xticks(range(2003, 2025, 2)); ax.tick_params(axis="x", labelsize=BASE - 2); ax.spines[["top", "right"]].set_visible(False)
    legend_below(ax, [Line2D([0], [0], color=STATE_COLORS[s], marker="o", ms=4, lw=1.2, label=STATE_NAMES[s]) for s in STATES] + [Line2D([0], [0], marker="o", ms=4, mfc="white", mec="black", lw=0, label="2023 (excluded)")], ncol=6, y=-0.22, fontsize=BASE - 2); save(fig, out(5))
    pts = []
    for s in sorted(glob.glob(f"{PT}/*_trend.zarr")):
        g = zarr.open(s, "r"); sl = g["slope"][:]; ever = g["ever_inundated"][:].astype(bool); sig = g["sig_yw"][:].astype(bool); lat, lon = g["lat"][:], g["lon"][:]; ii, jj = np.where(ever & (sl != 0))
        if len(ii): pts.append(pd.DataFrame(dict(lon=lon[jj], lat=lat[ii], slope=sl[ii, jj], sig=sig[ii, jj])))
    pts = pd.concat(pts, ignore_index=True); vmax = 0.3; norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    fig, axes = plt.subplots(2, 1, figsize=(W, 2 * GULF_H + 0.6)); fig.subplots_adjust(hspace=0.28)
    for ax, sel, letter in [(axes[0], np.ones(len(pts), bool), "a"), (axes[1], pts.sig.values, "b")]:
        basemap(ax); d = pts[sel].iloc[np.argsort(np.abs(pts[sel].slope.values))]  # strongest on top
        ax.scatter(d.lon, d.lat, c=d.slope, cmap="RdBu_r", norm=norm, s=0.9, linewidths=0, zorder=3, rasterized=True); counties.boundary.plot(ax=ax, edgecolor=EDGE, linewidth=0.3, zorder=2)
        north_arrow(ax, x=0.965, y=0.86, size=0.08); scale_bar(ax, 100, x=0.05, y=0.10); panel_label(ax, letter)
        cb = plt.colorbar(ScalarMappable(norm=norm, cmap="RdBu_r"), ax=ax, fraction=0.025, pad=0.01, shrink=0.8, extend="both"); cb.set_label("Sen's slope (percentage\npoints per year)"); cb.ax.tick_params(labelsize=BASE - 1)
    save(fig, out(6)); numbers["S4-2_n_pixels"] = int(len(pts)); numbers["S4-2_n_sig"] = int(pts.sig.sum())
    st = pd.read_csv(f"{SUP}/S4_slope_distribution_by_state.csv"); ca = pd.read_csv(f"{SUP}/S4_slope_distribution_by_category.csv")
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.2), gridspec_kw=dict(width_ratios=[1, 1.3], wspace=0.5))
    for ax, d, labs, letter in [(axes[0], st[st.value.isin(STATES)].set_index("value").reindex(STATES), [STATE_NAMES[s] for s in STATES], "a"), (axes[1], ca[ca.value.isin(CHANGING + ["Persistent Hot Spot"])].set_index("value").reindex(CHANGING + ["Persistent Hot Spot"]), [CAT_SHORT[c].replace(" Hotspot", "") for c in CHANGING + ["Persistent Hot Spot"]], "b")]:
        y = np.arange(len(d)); pos = 100 * d.share_positive; neg = 100 * d.share_negative; zero = 100 - pos - neg
        ax.barh(y, pos, color="#b2182b", label="positive"); ax.barh(y, zero, left=pos, color="#d9d9d9", label="zero"); ax.barh(y, neg, left=pos + zero, color="#2166ac", label="negative")
        ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=BASE - 1.5); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("Share of ever-inundated pixels (%)"); ax.spines[["top", "right"]].set_visible(False); panel_label(ax, letter, box=False, x=0.88, y=1.03)
    legend_below(axes[1], [Patch(facecolor="#b2182b", label="Sen's slope positive"), Patch(facecolor="#d9d9d9", label="zero"), Patch(facecolor="#2166ac", label="negative")], ncol=3, y=-0.25); save(fig, out(7))


# ------------------------------------------------------------------ Supplementary Figure 7 JRC agreement
def s7_jrc(variant, old):
    J = f"{O}/sensitivity/jrc{variant}"; a = pd.read_csv(f"{J}/jrc{variant}_vs_gwp_by_state.csv"); b = pd.read_csv(f"{J}/gwp_vs_jrc{variant}_by_state.csv"); c = pd.read_csv(f"{J}/jrc{variant}_vs_categories_by_state.csv")
    states = ["TX", "LA", "MS", "AL", "FL", "Gulf"]; names = dict(STATE_NAMES, Gulf="All")
    fig = plt.figure(figsize=(W, 6.8)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.0], hspace=1.0, wspace=0.35)
    for k, (d, col, lab, letter) in enumerate([(a, "sig_increase", "GWP significant increase", "a"), (b, "jrc_sig_increase", "JRC significant increase", "b")]):
        ax = fig.add_subplot(gs[0, k]); x = np.arange(len(states)); w = 0.38
        for j, (val, c_, lab2) in enumerate([(col, "#b2182b", lab), (col.replace("increase", "decrease"), "#2166ac", lab.replace("increase", "decrease"))]):
            dd = d[d.value == val].set_index("state").reindex(states); ax.bar(x + (j - 0.5) * w, 100 * dd.share_same_sign, w, color=c_, label=lab2)
            for xi, (v, n) in enumerate(zip(dd.share_same_sign, dd.n_both_nonzero)): ax.text(xi + (j - 0.5) * w, 100 * v + 1, f"{int(n):,}", ha="center", va="bottom", fontsize=BASE - 4, rotation=90)
        ax.set_xticks(x); ax.set_xticklabels([names[s] for s in states], rotation=35, ha="right", fontsize=BASE - 1.5); ax.set_ylim(0, 118); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel("Same sign of slope (%)"); ax.spines[["top", "right"]].set_visible(False); panel_label(ax, letter, box=False, x=0.0, y=1.08)
        ax.legend(fontsize=BASE - 2.5, loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=1, frameon=False)
    ax = fig.add_subplot(gs[1, :]); cats = CHANGING + ["Persistent Hot Spot"]; d = c[c.state == "Gulf"].set_index("value").reindex(cats); y = np.arange(len(cats)); pos = 100 * d.share_jrc_pos; neg = 100 * d.share_jrc_neg; zero = 100 - pos - neg
    ax.barh(y, pos, color="#b2182b", label="JRC slope positive"); ax.barh(y, zero, left=pos, color="#d9d9d9", label="JRC slope zero"); ax.barh(y, neg, left=pos + zero, color="#2166ac", label="JRC slope negative")
    for yi, n in enumerate(d.n_px): ax.text(101, yi, f"n = {int(n):,}", va="center", fontsize=BASE - 2.5)
    ax.set_yticks(y); ax.set_yticklabels([CAT_SHORT[s].replace(" Hotspot", "") for s in cats]); ax.invert_yaxis(); ax.set_xlim(0, 122); ax.set_xlabel("Share of pixels (%)"); ax.spines[["top", "right"]].set_visible(False); panel_label(ax, "c", box=False, x=0.0, y=1.04)
    legend_below(ax, None if False else [Patch(facecolor="#b2182b", label="JRC slope positive"), Patch(facecolor="#d9d9d9", label="JRC slope zero"), Patch(facecolor="#2166ac", label="JRC slope negative")], ncol=3, y=-0.22); save(fig, out(old))


# ------------------------------------------------------------------ Supplementary Figure 8 Sentinel-2, Supplementary Figure 9 NAIP
def s8_validation():
    per = pd.read_csv(f"{VAL}/paired_verdicts_by_pixel.csv"); s2 = pd.read_csv(f"{VAL}/s2_checks.csv"); clear = s2[(s2.kind == "water") & s2.mndwi_water_frac.notna()]
    pr = per.dropna(subset=["water_mean", "dry_mean"]).copy(); pr["ddiff"] = 100 * (pr.water_mean - pr.dry_mean)
    ORDER = ["NI_NAT", "DIM_NAT", "OTH_NAT", "NI_DEV", "DIM_DEV", "OTH_DEV"]
    fig = plt.figure(figsize=(W, 8.0)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.35], hspace=0.38, wspace=0.45)
    # (a) paired water fraction of every pixel
    ax = fig.add_subplot(gs[0, 0])
    for lc, c, m in [("NAT", "#1b7837", "o"), ("DEV", "#762a83", "s")]:
        g = pr[pr.lc == lc]; ax.scatter(100 * g.dry_mean, 100 * g.water_mean, s=9, c=c, marker=m, alpha=0.6, linewidths=0, label=f"{'natural' if lc == 'NAT' else 'developed'} land (n={len(g)})")
    ax.plot([0, 100], [0, 100], "k-", lw=0.7); ax.set_xlabel("MNDWI water fraction on\nGWP non-water dates (%)"); ax.set_ylabel("MNDWI water fraction on\nGWP water dates (%)"); ax.legend(fontsize=BASE - 2.5, frameon=False, loc="lower right"); ax.set_xlim(-2, 102); ax.set_ylim(-2, 102); panel_label(ax, "a", box=False, x=0.0, y=1.06)
    # (b) per-pixel difference by stratum
    ax = fig.add_subplot(gs[0, 1]); data = [pr[pr.stratum == st]["ddiff"].values for st in ORDER]
    bp = ax.boxplot(data, positions=np.arange(len(ORDER)), widths=0.6, showfliers=False, patch_artist=True, medianprops=dict(color="black", lw=1.1))
    for patch, st in zip(bp["boxes"], ORDER): patch.set_facecolor("#9ecae1" if st.endswith("NAT") else "#e0e0e0")
    for k, st in enumerate(ORDER): v = pr[pr.stratum == st]["ddiff"]; ax.text(k, np.percentile(v, 75) + 2.5, f"{100*(v > 0).mean():.0f}% > 0", ha="center", va="bottom", fontsize=BASE - 3.5)
    ax.axhline(0, color="black", lw=0.8); ax.axvline(2.5, color="#999999", lw=0.6, ls="--"); ax.set_xticks(np.arange(len(ORDER))); ax.set_xticklabels([SROW[st] for st in ORDER], fontsize=BASE - 3, rotation=35, ha="right")
    ax.set_ylabel("Water fraction, GWP water dates\nminus non-water dates (percentage points)"); ax.spines[["top", "right"]].set_visible(False); panel_label(ax, "b", box=False, x=0.0, y=1.06)
    ax.legend(handles=[Patch(facecolor="#9ecae1", label="natural land"), Patch(facecolor="#e0e0e0", label="developed land")], fontsize=BASE - 2.5, frameon=False, loc="upper left")
    # (c) example footprints: for every stratum (columns) the pixel with the largest, the median and the smallest paired difference (rows), on the clearest GWP water date
    rows, cols = 3, len(ORDER); ig = gs[1, :].subgridspec(rows, cols + 1, wspace=0.04, hspace=0.42, width_ratios=[0.42] + [1] * cols); top_ax = None
    RLAB = ["largest\ndifference", "median\ndifference", "smallest\ndifference"]
    for r_ in range(rows):
        lab = fig.add_subplot(ig[r_, 0]); lab.set_axis_off(); lab.text(0.95, 0.5, RLAB[r_], ha="right", va="center", fontsize=BASE - 2.5, transform=lab.transAxes)
    for c_, st in enumerate(ORDER):
        g = pr[pr.stratum == st].sort_values("ddiff", ascending=False); picks = [g.iloc[0], g.iloc[len(g) // 2], g.iloc[-1]]
        for r_, rr in enumerate(picks):
            cc = clear[(clear.county == rr.county) & (clear.i == rr.i) & (clear.j == rr.j)].sort_values("clear_share", ascending=False)
            t = next((f"{VAL}/thumbs/{rr.county}_{rr.i}_{rr.j}_water_{d_}.png" for d_ in cc.gwp_date if os.path.exists(f"{VAL}/thumbs/{rr.county}_{rr.i}_{rr.j}_water_{d_}.png")), None)
            a = fig.add_subplot(ig[r_, c_ + 1]); a.set_axis_off(); top_ax = top_ax or a
            if t: img = mpimg.imread(t); h, w_ = img.shape[:2]; a.imshow(img[int(0.09 * h):, :])
            head = (SLAB[st] + "\n") if r_ == 0 else ""
            a.set_title(f"{head}{abs(rr.lat):.3f}°N, {abs(rr.lon):.3f}°W\n{rr['ddiff']:+.0f} pp", fontsize=BASE - 3.5, pad=2)
    fig.canvas.draw(); bb = top_ax.get_position(); fig.text(0.02, bb.y1 + 0.045, "(c)", fontsize=BASE + 2, fontweight="bold", ha="left", va="bottom")
    save(fig, out(11)); numbers["S8-1_examples"] = rows * cols
    # ---- Supplementary Figure 9 NAIP
    naip = pd.read_csv(f"{VAL}/naip_checks.csv").merge(per[["county", "i", "j", "lon", "lat"]], on=["county", "i", "j"], how="left"); ns = pd.read_csv(f"{VAL}/naip_summary_by_stratum.csv", index_col=0)
    fig = plt.figure(figsize=(W, 10.4)); gs = fig.add_gridspec(2, 1, height_ratios=[1, 3.5], hspace=0.30)
    ax = fig.add_subplot(gs[0]); d = ns.reindex(STRATA); x = np.arange(len(STRATA)); w_ = 0.26
    ax.bar(x - w_, 100 * d.share_ge_5pct, w_, color="#4393c3", label="water in at least 5% of the footprint"); ax.bar(x, 100 * d.share_ge_20pct, w_, color="#2166ac", label="water in at least 20%"); ax.bar(x + w_, 100 * d.share_zero, w_, color="#b2182b", label="no water (below 1%)")
    for k, st in enumerate(STRATA): ax.text(k, 100 * d.loc[st, "share_ge_5pct"] + 2, f"n={int(d.loc[st, 'n'])}", ha="center", fontsize=BASE - 3)
    ax.set_xticks(x); ax.set_xticklabels([SLAB[st] for st in STRATA], fontsize=BASE - 2); ax.set_ylim(0, 100); ax.set_ylabel("Share of sampled pixels (%)"); ax.spines[["top", "right"]].set_visible(False); panel_label(ax, "a", box=False, x=0.0, y=1.08)
    ax.legend(fontsize=BASE - 2.5, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.30))
    rows, cols = len(STRATA), 6; ig = gs[1].subgridspec(rows, cols, wspace=0.02, hspace=0.34, width_ratios=[0.55, 1, 1, 1, 1, 1]); top_ax = None
    for r, st in enumerate(STRATA):
        g = naip[naip.stratum == st].dropna(subset=["naip_water_frac"]).sort_values("naip_water_frac"); picks = [g.iloc[int(q * (len(g) - 1))] for q in [0.02, 0.25, 0.5, 0.75, 0.97]]
        lab = fig.add_subplot(ig[r, 0]); lab.set_axis_off(); lab.text(0.92, 0.5, SLAB[st], ha="right", va="center", fontsize=BASE - 2, transform=lab.transAxes)
        for c, rr in enumerate(picks):
            a = fig.add_subplot(ig[r, c + 1]); t = f"{VAL}/thumbs/{rr.county}_{rr.i}_{rr.j}_naip.png"
            if os.path.exists(t): img = mpimg.imread(t); h, w2 = img.shape[:2]; a.imshow(img[int(0.09 * h):, :])
            a.set_axis_off(); a.set_title(f"{abs(rr.lat):.3f}°N, {abs(rr.lon):.3f}°W\nwater {100*rr.naip_water_frac:.0f}% ({str(rr.naip_date)[:4]})", fontsize=BASE - 3.5, pad=1); top_ax = top_ax or a
    fig.canvas.draw(); bb = top_ax.get_position(); fig.text(0.02, bb.y1 + 0.015, "(b)", fontsize=BASE + 2, fontweight="bold", ha="left", va="bottom"); save(fig, out(13))


# ------------------------------------------------------------------ Supplementary Figure 11 both-worsened tracts
def s9_both():
    tr = gpd.read_file(f"{EX}/svi_temporal/both_worsened_tracts_v2.gpkg"); tr["share_pct"] = tr.share_both.fillna(0) * 100
    fig = plt.figure(figsize=(W, GULF_H + 0.2)); ax = fig.add_axes([0.07, 0.12, 0.86, 0.86]); basemap(ax)
    tr[tr.n_hot.fillna(0) > 0].plot(ax=ax, facecolor="#ffffff", edgecolor="#999999", linewidth=0.1, zorder=2); sub = tr[tr.n_both.fillna(0) > 0]; norm = Normalize(0, 100)
    sub.plot(ax=ax, column="share_pct", cmap="Reds", edgecolor="#777777", linewidth=0.15, norm=norm, zorder=3)
    cb = plt.colorbar(ScalarMappable(norm=norm, cmap="Reds"), ax=ax, fraction=0.025, pad=0.01, shrink=0.8); cb.set_label("Hotspot area with rising\ninundation and rising SVI\n(% of tract hotspot area)", fontsize=BASE - 1); cb.ax.tick_params(labelsize=BASE - 1)
    north_arrow(ax, x=0.965, y=0.86, size=0.08); scale_bar(ax, 100, x=0.05, y=0.10); save(fig, out(10)); numbers["S9-1_tracts_flagged"] = int(len(sub)); numbers["S9-1_tracts_with_hotspots"] = int((tr.n_hot.fillna(0) > 0).sum())


if __name__ == "__main__":
    import sys
    todo = sys.argv[1:] or ["s1", "s1s", "s2", "s4", "s7", "s8", "s9"]
    for name, fn in [("s1", s1_reliability), ("s1s", s1_sentinel1), ("s2", s2_defect), ("s4", s4_slopes), ("s7", lambda: s7_jrc("_monthly", 8)), ("s8", s8_validation), ("s9", s9_both)]:
        if name not in todo: continue
        try: fn(); print(name, "done", flush=True)
        except Exception as e:
            import traceback; traceback.print_exc(); print(name, "FAILED", repr(e), flush=True)
    json.dump(numbers, open(f"{FINAL}/work/supp_figure_numbers.json", "w"), indent=1, default=str)

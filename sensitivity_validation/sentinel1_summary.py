"""Sentinel-1 agreement summary for the image-validation sample (reads outputs_v2/validation_imagery/s1_checks.csv).
Each check: a GWP water date or non-water ('dry') date at a sampled hotspot pixel, the nearest Sentinel-1 RTC scene within one day,
the share of 10 m cells in the 250 m footprint with VV below -16 dB (s1_water_frac), and whether the GWP day was an actual MODIS
observation (gwp_observed = 1) or a gap-filled day (0). Outputs: s1_summary_by_stratum.csv, s1_summary_by_observed.csv, s1_paired_by_pixel.csv"""
import numpy as np, pandas as pd, sys
import os
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))
O = f"{GULF_ROOT}/outputs_v2/validation_imagery"; THR = float(sys.argv[1]) if len(sys.argv) > 1 else 0.10
d = pd.read_csv(f"{O}/s1_checks.csv"); d = d[d.s1_water_frac.notna()]; d["radar_water"] = d.s1_water_frac >= THR
d["agree"] = np.where(d.kind == "water", d.radar_water, ~d.radar_water)
def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; dd = 1 + z * z / n; c = (p + z * z / (2 * n)) / dd; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / dd; return (c - h, c + h)
def pixel_boot(g, draws=5000, seed=20261020):
    """95% percentile bootstrap of the agreement share that resamples PIXELS (with all checks of each resampled pixel),
    because the checks of one pixel are not independent; the Wilson interval above treats every scene check as independent."""
    per = g.groupby(["county", "i", "j"]).agree.agg(["sum", "size"]); k = per["sum"].to_numpy(float); m = per["size"].to_numpy(float); P = len(per)
    if P == 0: return (0, np.nan, np.nan)
    rng = np.random.default_rng(seed); idx = rng.integers(0, P, size=(draws, P))
    est = k[idx].sum(1) / m[idx].sum(1); lo, hi = np.percentile(est, [2.5, 97.5]); return (P, lo, hi)
rows = []
for keys, g in d.groupby(["kind", "gwp_observed"]):
    k = int(g.agree.sum()); n = len(g); lo, hi = wilson(k, n); npx, blo, bhi = pixel_boot(g)   # pixel bootstrap; Wilson interval kept for comparison
    rows.append(dict(kind=keys[0], gwp_observed=int(keys[1]), n_checks=n, n_pixels=g.groupby(["county", "i", "j"]).ngroups, mean_s1_water_frac=g.s1_water_frac.mean(), median_s1_water_frac=g.s1_water_frac.median(), share_radar_water=g.radar_water.mean(), agreement=k / n, ci_low=lo, ci_high=hi,
                     ci_low_pixel=blo, ci_high_pixel=bhi))
for kind, g in d.groupby("kind"):
    k = int(g.agree.sum()); n = len(g); lo, hi = wilson(k, n); npx, blo, bhi = pixel_boot(g)
    rows.append(dict(kind=kind, gwp_observed=-1, n_checks=n, n_pixels=g.groupby(["county", "i", "j"]).ngroups, mean_s1_water_frac=g.s1_water_frac.mean(), median_s1_water_frac=g.s1_water_frac.median(), share_radar_water=g.radar_water.mean(), agreement=k / n, ci_low=lo, ci_high=hi,
                     ci_low_pixel=blo, ci_high_pixel=bhi))
obs = pd.DataFrame(rows).round(3); obs.to_csv(f"{O}/s1_summary_by_observed.csv", index=False)
rows = []
for (st, kind, ob), g in d.groupby(["stratum", "kind", "gwp_observed"]):
    k = int(g.agree.sum()); n = len(g); lo, hi = wilson(k, n); npx, blo, bhi = pixel_boot(g)   # pixel bootstrap + n_pixels
    rows.append(dict(stratum=st, kind=kind, gwp_observed=int(ob), n_checks=n, mean_s1_water_frac=g.s1_water_frac.mean(), share_radar_water=g.radar_water.mean(), agreement=k / n, ci_low=lo, ci_high=hi,
                     n_pixels=npx, ci_low_pixel=blo, ci_high_pixel=bhi))
strat = pd.DataFrame(rows).round(3); strat.to_csv(f"{O}/s1_summary_by_stratum.csv", index=False)
# paired per pixel: mean radar water fraction on GWP water dates minus on GWP dry dates
w = d[d.kind == "water"].groupby(["county", "i", "j", "stratum", "lc"]).s1_water_frac.mean().rename("water_dates"); dr = d[d.kind == "dry"].groupby(["county", "i", "j", "stratum", "lc"]).s1_water_frac.mean().rename("dry_dates")
pair = pd.concat([w, dr], axis=1).dropna().reset_index(); pair["diff"] = pair.water_dates - pair.dry_dates; pair.to_csv(f"{O}/s1_paired_by_pixel.csv", index=False)
print(f"threshold {THR}: {len(d)} checks at {d.groupby(['county','i','j']).ngroups} pixels; observed-flag share among water checks {d[d.kind=='water'].gwp_observed.mean():.2f}")
print("\nby kind and observation flag (gwp_observed -1 = all):"); print(obs.to_string(index=False))
print("\npaired per pixel (water-date minus dry-date radar water fraction):")
ps = pair.groupby("stratum").apply(lambda g: pd.Series(dict(n_px=len(g), mean_water_dates=g.water_dates.mean(), mean_dry_dates=g.dry_dates.mean(), mean_diff=g["diff"].mean(), share_diff_positive=(g["diff"] > 0).mean(), share_diff_negative=(g["diff"] < 0).mean()))).round(3)
alll = pd.Series(dict(n_px=len(pair), mean_water_dates=pair.water_dates.mean(), mean_dry_dates=pair.dry_dates.mean(), mean_diff=pair["diff"].mean(), share_diff_positive=(pair["diff"] > 0).mean(), share_diff_negative=(pair["diff"] < 0).mean()), name="ALL").round(3)
ps = pd.concat([ps, alll.to_frame().T]); ps.to_csv(f"{O}/s1_paired_by_stratum.csv"); print(ps.to_string())
for lc in ["DEV", "NAT"]:
    g = pair[pair.lc == lc]; print(f"{lc}: n={len(g)} mean diff {g['diff'].mean():+.3f}, diff>0 in {(g['diff']>0).mean():.0%}")
# paired backscatter: median VV (dB) over the footprint on GWP water dates minus on dry dates (negative = darker, wetter, on water dates)
wd = d[d.kind == "water"].groupby(["county", "i", "j", "stratum", "lc"]).s1_median_db.mean().rename("db_water"); dd = d[d.kind == "dry"].groupby(["county", "i", "j", "stratum", "lc"]).s1_median_db.mean().rename("db_dry")
pdb = pd.concat([wd, dd], axis=1).dropna().reset_index(); pdb["ddb"] = pdb.db_water - pdb.db_dry; pdb.to_csv(f"{O}/s1_paired_db_by_pixel.csv", index=False)
print("\npaired median VV backscatter (dB), water dates minus dry dates:")
q = pdb.groupby("stratum").apply(lambda g: pd.Series(dict(n_px=len(g), db_water=g.db_water.mean(), db_dry=g.db_dry.mean(), mean_ddb=g.ddb.mean(), median_ddb=g.ddb.median(), share_darker_on_water_dates=(g.ddb < 0).mean(), share_darker_by_1dB=(g.ddb < -1).mean()))).round(2)
qa = pd.Series(dict(n_px=len(pdb), db_water=pdb.db_water.mean(), db_dry=pdb.db_dry.mean(), mean_ddb=pdb.ddb.mean(), median_ddb=pdb.ddb.median(), share_darker_on_water_dates=(pdb.ddb < 0).mean(), share_darker_by_1dB=(pdb.ddb < -1).mean()), name="ALL").round(2)
q = pd.concat([q, qa.to_frame().T]); q.to_csv(f"{O}/s1_paired_db_by_stratum.csv"); print(q.to_string())
for lc in ["DEV", "NAT"]:
    g = pdb[pdb.lc == lc]; print(f"{lc}: n={len(g)} mean ddb {g.ddb.mean():+.2f} dB, darker on water dates in {(g.ddb<0).mean():.0%}")
# observed versus gap-filled water dates: radar water fraction and backscatter
w = d[d.kind == "water"]; print("\nwater-date checks by observation flag:"); print(w.groupby("gwp_observed").agg(n=("s1_water_frac", "size"), mean_frac=("s1_water_frac", "mean"), share_ge_thr=("radar_water", "mean"), mean_db=("s1_median_db", "mean")).round(3).to_string())

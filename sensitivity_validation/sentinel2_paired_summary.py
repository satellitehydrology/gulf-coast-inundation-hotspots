"""Paired summary of the image validation (Sentinel-2 and NAIP) for the 480 sampled ever-inundated hotspot pixels.
For each pixel: mean MNDWI water fraction of the 250 m footprint on clear Sentinel-2 scenes within one day of GWP water dates
(up to 4) and of GWP non-water dates (up to 2). Verdicts:
  'water seen on water dates'      max water-date fraction >= 0.10 and exceeds the dry-date mean by >= 0.05 (or no dry check available and max >= 0.10)
  'water on both kinds of date'    max water-date fraction >= 0.10 but dry dates show as much (permanent water or dark surface inside the footprint)
  'no water seen'                  all water-date fractions < 0.02 with at least two water checks
  'ambiguous'                      everything else
Outputs in outputs_v2/validation_imagery/: paired_verdicts_by_pixel.csv, paired_summary_by_stratum.csv"""
import numpy as np, pandas as pd, os
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))
O = f"{GULF_ROOT}/outputs_v2/validation_imagery"
samp = pd.read_csv(f"{O}/sample.csv"); s2 = pd.read_csv(f"{O}/s2_checks.csv"); s2 = s2[s2.get("mndwi_water_frac", pd.Series(dtype=float)).notna()] if "mndwi_water_frac" in s2 else s2.iloc[0:0]
key = ["county", "i", "j"]
w = s2[s2.kind == "water"].groupby(key).agg(n_water_checks=("mndwi_water_frac", "size"), water_max=("mndwi_water_frac", "max"), water_mean=("mndwi_water_frac", "mean"), scl_water_max=("scl_water_frac", "max"))
dr = s2[s2.kind == "dry"].groupby(key).agg(n_dry_checks=("mndwi_water_frac", "size"), dry_mean=("mndwi_water_frac", "mean"), dry_max=("mndwi_water_frac", "max"))
per = samp.merge(w, on=key, how="left").merge(dr, on=key, how="left")
if os.path.exists(f"{O}/naip_checks.csv"):
    naip = pd.read_csv(f"{O}/naip_checks.csv"); per = per.merge(naip[key + [c for c in ["naip_date", "naip_water_frac", "naip_dark_frac"] if c in naip]], on=key, how="left")
def verdict(r):
    if pd.isna(r.n_water_checks): return "not checked"
    has_dry = not pd.isna(r.n_dry_checks)
    if r.water_max >= 0.10 and ((has_dry and r.water_max - r.dry_mean >= 0.05) or not has_dry): return "water seen on water dates"
    if r.water_max >= 0.10: return "water on both kinds of date"
    if r.water_max < 0.02 and r.n_water_checks >= 2: return "no water seen"
    return "ambiguous"
per["verdict"] = per.apply(verdict, axis=1); per["diff_water_minus_dry"] = per.water_mean - per.dry_mean
per.to_csv(f"{O}/paired_verdicts_by_pixel.csv", index=False)
def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return (c - h, c + h)
rows = []
groups = [(st, per[per.stratum == st]) for st in sorted(per.stratum.unique())] + [(f"ALL_{lc}", per[per.lc == lc]) for lc in ["DEV", "NAT"]] + [("ALL", per)]
for name, g in groups:
    g = g[g.verdict != "not checked"]; n = len(g)
    if n == 0: continue
    vc = g.verdict.value_counts(); nw = int(vc.get("no water seen", 0)); lo, hi = wilson(nw, n); pr = g.dropna(subset=["diff_water_minus_dry"])
    rows.append(dict(stratum=name, n_checked=n, water_seen=int(vc.get("water seen on water dates", 0)), water_both=int(vc.get("water on both kinds of date", 0)), no_water=nw, ambiguous=int(vc.get("ambiguous", 0)),
                     no_water_rate=nw / n, no_water_ci_low=lo, no_water_ci_high=hi, n_paired=len(pr), mean_diff=pr.diff_water_minus_dry.mean(), share_diff_pos=(pr.diff_water_minus_dry > 0).mean() if len(pr) else np.nan,
                     mean_water_dates=pr.water_mean.mean(), mean_dry_dates=pr.dry_mean.mean(), naip_water_mean=g.naip_water_frac.mean() if "naip_water_frac" in g else np.nan))
out = pd.DataFrame(rows).round(3); out.to_csv(f"{O}/paired_summary_by_stratum.csv", index=False); print(out.to_string(index=False))

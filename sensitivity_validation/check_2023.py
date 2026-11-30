"""Is 2023 a real drought year or a product anomaly? Daily and monthly water-pixel counts over land by state,
2003-2024, from the rebuilt cubes; monthly anomalies of 2023 and 2024 relative to the 2003-2022 monthly climatology.
Outputs: <root>/outputs_v2/sensitivity/daily_water_fraction_by_state.csv, monthly_anomaly_2021_2024.csv (Supplementary Table 6),
         fig_daily_water_fraction_2021_2024.png
"""
import glob, os, numpy as np, pandas as pd, zarr
from concurrent.futures import ProcessPoolExecutor, as_completed
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
# Root folder of the input data and outputs (layout in README.md). Set GULF_HOTSPOT_ROOT, otherwise <repository>/data_root is used.
GULF_ROOT = os.environ.get("GULF_HOTSPOT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_root"))

R = GULF_ROOT; NEW = f"{R}/data/by_county_v2"; AF = f"{R}/outputs_v2/annual_frequency"; OUT = f"{R}/outputs_v2/sensitivity"
plt.rcParams["font.family"] = "serif"; plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]


def one(cid):
    g = zarr.open(f"{NEW}/{cid}.zarr", "r"); land = zarr.open(f"{AF}/{cid}_annual_freq.zarr", "r")["land"][:].astype(bool)
    w = g["water"]; n = w.shape[0]; cnt = np.zeros(n, np.int64); valid = np.zeros(n, np.int64)
    for i in range(0, n, 366):
        blk = w[i:i + 366][:, land]; cnt[i:i + 366] = (blk == 1).sum(1); valid[i:i + 366] = (blk != 255).sum(1)
    return cid.rsplit("_", 1)[1], cnt, valid, int(land.sum())


if __name__ == "__main__":
    cids = sorted(os.path.basename(p).replace(".zarr", "") for p in glob.glob(f"{NEW}/*.zarr"))
    times = pd.to_datetime(zarr.open(f"{NEW}/{cids[0]}.zarr", "r")["time"][:])
    acc = {}
    with ProcessPoolExecutor(12) as ex:
        for f in as_completed([ex.submit(one, c) for c in cids]):
            st, cnt, valid, nl = f.result(); a = acc.setdefault(st, [np.zeros(len(times)), np.zeros(len(times)), 0]); a[0] += cnt; a[1] += valid; a[2] += nl
    df = pd.DataFrame({st: acc[st][0] / np.maximum(acc[st][1], 1) * 100 for st in acc}, index=times); df.index.name = "date"
    df.round(4).to_csv(f"{OUT}/daily_water_fraction_by_state.csv")
    m = df.resample("MS").mean(); m["year"] = m.index.year; m["month"] = m.index.month
    clim = m[m.year <= 2022].groupby("month")[list(acc)].mean()
    rows = []
    for yr in [2021, 2022, 2023, 2024]:
        for mo in range(1, 13):
            r = m[(m.year == yr) & (m.month == mo)]
            if len(r):
                rows.append(dict(year=yr, month=mo, **{st: 100 * (r[st].iloc[0] / clim.loc[mo, st] - 1) for st in acc}))
    an = pd.DataFrame(rows); an.round(1).to_csv(f"{OUT}/monthly_anomaly_2021_2024.csv", index=False)
    print("monthly water-fraction anomaly vs 2003-2022 climatology (%), by state"); print(an.pivot(index=["year", "month"], columns=[], values=["LA", "FL", "TX", "MS", "AL"]).round(0).to_string())
    fig, axes = plt.subplots(5, 1, figsize=(11, 10), dpi=180, sharex=True)
    for ax, st in zip(axes, ["LA", "FL", "TX", "MS", "AL"]):
        d = df.loc["2021":"2024", st]; ax.plot(d.index, d.values, lw=0.7, color="#2166ac"); ax.set_ylabel(f"{st}\nwater (% of land px)")
        c = df[df.index.year <= 2022][st].groupby(df[df.index.year <= 2022].index.dayofyear).mean()
        ax.plot(d.index, c.reindex(d.index.dayofyear).values, lw=0.7, color="#b2182b", alpha=0.7)
    axes[-1].set_xlabel("Date"); axes[0].set_title("Daily share of land pixels classified water (blue) and 2003 to 2022 day-of-year mean (red)")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_daily_water_fraction_2021_2024.png", bbox_inches="tight"); plt.close(fig)
    # yearly summary
    y = df.groupby(df.index.year).mean(); print("\nannual mean water fraction (% of land pixels) by state"); print(y.round(2).to_string())

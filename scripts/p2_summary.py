"""Problem 2 summary: one table and one comparison figure from results/results.csv.

Re-run after adding any new Problem 2 method; it picks up every method logged so far.
Writes results/p2_summary.csv and results/figures/p2_compare_<setup>.png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from pvproj.data import ROOT
from pvproj.results import KEY, RESULTS_CSV

FIG = ROOT / "results" / "figures"
df = pd.read_csv(RESULTS_CSV)
df = df[df["problem"] == "p2"].sort_values("time").drop_duplicates(KEY, keep="last")

# mean and std over seeds for each (setup, method)
g = df.groupby(["setup", "method"])[["rmse", "mae", "nrmse"]]
table = g.mean().add_suffix("_mean").join(g.std(ddof=0).add_suffix("_std")).join(g.size().rename("n_seeds"))
table = table.reset_index().sort_values(["setup", "rmse_mean"])
table.to_csv(ROOT / "results" / "p2_summary.csv", index=False)
print(table.round(3).to_string(index=False))

# one figure per evaluation set: all test rows, and steps 1-10 (where persistence is defined)
for subset, title in [("", "all test rows"), ("/steps1-10", "test steps 1-10 (10:30-15:00)")]:
    sub = table[table["setup"].str.endswith(subset) if subset else ~table["setup"].str.contains("/steps")]
    sub = sub[sub["setup"].str.startswith("same_city/")]
    cities = sorted(sub["setup"].str.split("/").str[1].unique())
    fig, axes = plt.subplots(1, len(cities), figsize=(5 * len(cities), 4), squeeze=False)
    for ax, c in zip(axes[0], cities):
        s = sub[sub["setup"].str.split("/").str[1] == c].sort_values("rmse_mean", ascending=False)
        bars = ax.barh(s["method"], s["rmse_mean"], xerr=s["rmse_std"], capsize=3)
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in s["rmse_mean"]], padding=4)
        ax.set_xlabel("Test RMSE (kW), mean ± std over 3 seeds")
        ax.set_title(c.replace("_", " "))
        ax.set_xlim(0, s["rmse_mean"].max() * 1.25)
    fig.suptitle(f"Problem 2 same-city regression, {title}")
    fig.tight_layout()
    fig.savefig(FIG / f"p2_compare{subset.replace('/', '_')}.png", dpi=200)
    plt.close(fig)

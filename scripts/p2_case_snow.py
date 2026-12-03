"""Problem 2 failure case: snow on the panels in Amherst.

High surface albedo (> 0.5) means snow on the ground, and probably on the panels too. Then the sky
can be clear (GHI = clear-sky GHI) while the array produces nothing. Weather features can't see the
panels, so every model over-predicts. This script measures how much of the test error comes from
snow rows and draws the 2020-10-30/31 storm.

Needs: p2_xgboost.py run first (it saves the seed-0 test predictions).
Run:   .venv\\Scripts\\python scripts/p2_case_snow.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pvproj.data import ROOT, load
from pvproj.metrics import rmse

FIG = ROOT / "results" / "figures"
SNOW_ALBEDO = 0.5

raw = load("amherst", "3yr")[["timestamp", "albedo", "ghi", "cs_ghi"]]
rows = []
for feat in ("nolag", "lag"):
    p = pd.read_parquet(ROOT / "results" / f"p2_pred_xgboost_amherst_3yr_{feat}.parquet").merge(raw, on="timestamp")
    snow = p["albedo"] > SNOW_ALBEDO
    sq = (p["power"] - p["pred"]) ** 2
    rows.append({"features": feat, "test_rows": len(p), "snow_rows": int(snow.sum()),
                 "snow_days": p.loc[snow, "timestamp"].dt.date.nunique(),
                 "rmse_all": rmse(p["power"], p["pred"]),
                 "rmse_snow_rows": rmse(p.loc[snow, "power"], p.loc[snow, "pred"]),
                 "rmse_without_snow": rmse(p.loc[~snow, "power"], p.loc[~snow, "pred"]),
                 "share_of_sq_error_from_snow": sq[snow].sum() / sq.sum()})
table = pd.DataFrame(rows)
table.to_csv(ROOT / "results" / "p2_case_snow_amherst.csv", index=False)
print(table.round(3).to_string(index=False))

# the storm: 2020-10-29 to 2020-11-01, lag model
p = pd.read_parquet(ROOT / "results" / "p2_pred_xgboost_amherst_3yr_lag.parquet").merge(raw, on="timestamp")
w = p[(p["timestamp"] >= "2020-10-29") & (p["timestamp"] < "2020-11-02")].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(10, 4.5))
snow = w["albedo"] > SNOW_ALBEDO
ax.fill_between(w.index, 0, 1, where=snow, transform=ax.get_xaxis_transform(), color="lightblue",
                alpha=0.5, step="mid", label=f"albedo > {SNOW_ALBEDO} (snow)")
ax.plot(w["power"], marker=".", color="k", label="true power")
ax.plot(w["pred"], marker=".", color="tab:orange", label="XGBoost (lag) prediction")
ax.set_ylabel("Power (kW)")
ax2 = ax.twinx()
ax2.plot(w["ghi"], ls="--", color="tab:blue", alpha=0.7, label="GHI")
ax2.set_ylabel("GHI (W/m²)")
days = w["timestamp"].dt.strftime("%b %d")
ax.set_xticks(range(0, len(w), 11), days.iloc[::11])
for b in range(11, len(w), 11):
    ax.axvline(b - 0.5, color="lightgray", lw=0.8)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
ax.set_title("Amherst, Oct 30-31 2020: clear sky, but the panels are snow-covered until midday")
fig.tight_layout(); fig.savefig(FIG / "p2_case_snow_amherst.png", dpi=200); plt.close(fig)

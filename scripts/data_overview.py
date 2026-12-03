"""Data description for the report: summary table per sheet + exploratory figures.

Writes results/data_summary.csv and results/figures/data_*.png. No models, no test-set tuning:
it only describes the data and the splits.

Run:  .venv\\Scripts\\python scripts/data_overview.py
"""
import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pvproj.data import CITIES, ROOT, SHEETS, load
from pvproj.features import SKY_CLASSES, add_features, regression_features, sky_label
from pvproj.splits import get_split

FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
NAMES = {"amherst": "Amherst", "davis": "Davis", "huron": "Huron",
         "santa_barbara": "Santa Barbara", "la_jolla": "La Jolla"}

# ---------- 1. summary table, one row per sheet ----------
rows = []
for (city, span) in SHEETS:
    df = add_features(load(city, span))
    split = get_split(city, span)
    sky = sky_label(df).value_counts(normalize=True)
    d = df["date"]
    rows.append({
        "city": city, "span": span, "rows": len(df), "days": d.nunique(),
        "first_day": str(d.min())[:10], "last_day": str(d.max())[:10],
        "power_mean_kw": df["power"].mean(), "power_max_kw": df["power"].max(),
        "imputed_rows": int(df["power_imputed"].sum()),
        "train_days": df["date"].iloc[split.train].nunique(),
        "val_days": df["date"].iloc[split.val].nunique(),
        "test_days": df["date"].iloc[split.test].nunique(),
        "test_first_day": str(df["date"].iloc[split.test].min())[:10],
        **{f"sky_{SKY_CLASSES[k]}": sky.get(k, 0.0) for k in range(3)},
        "corr_power_ghi": df["power"].corr(df["ghi"]),
    })
summary = pd.DataFrame(rows)
summary.to_csv(ROOT / "results" / "data_summary.csv", index=False)
print(summary.round(3).to_string())

# The 3-year sheets are used for every city (Amherst only has a 3-year sheet).
data = {c: add_features(load(c, "3yr")) for c in CITIES}

# ---------- 2. power distribution per city: the scale differs a lot ----------
fig, ax = plt.subplots(figsize=(7, 4))
ax.boxplot([data[c]["power"].dropna() for c in CITIES], showfliers=False)
ax.set_xticks(range(1, len(CITIES) + 1), [NAMES[c] for c in CITIES])
ax.set_ylabel("Output power (kW)")
ax.set_title("Output power scale differs by city (3-year sheets, 10:00-15:00)")
fig.tight_layout(); fig.savefig(FIG / "data_power_by_city.png", dpi=200); plt.close(fig)

# ---------- 3. average daily profile, normalized by each city's max ----------
fig, ax = plt.subplots(figsize=(7, 4))
for c in CITIES:
    df = data[c]
    t = df["hour"] + df["minute"] / 60
    prof = df.groupby(t)["power"].mean() / df["power"].max()
    ax.plot(prof.index, prof.values, marker="o", label=NAMES[c])
ax.set_xlabel("Local solar time (h)"); ax.set_ylabel("Mean power / city max")
ax.set_title("Average daily profile: 11 readings per day, peak near solar noon")
ax.legend(); fig.tight_layout(); fig.savefig(FIG / "data_daily_profile.png", dpi=200); plt.close(fig)

# ---------- 4. seasonality: monthly mean power, normalized ----------
fig, ax = plt.subplots(figsize=(7, 4))
for c in CITIES:
    df = data[c]
    m = df.groupby("month")["power"].mean() / df["power"].max()
    ax.plot(m.index, m.values, marker="o", label=NAMES[c])
ax.set_xticks(range(1, 13)); ax.set_xlabel("Month"); ax.set_ylabel("Mean power / city max")
ax.set_title("Seasonality: monthly mean output")
ax.legend(); fig.tight_layout(); fig.savefig(FIG / "data_seasonality.png", dpi=200); plt.close(fig)

# ---------- 5. power vs GHI: the main physical driver ----------
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
for ax, c in zip(axes, ["davis", "amherst"]):
    df = data[c]
    ax.scatter(df["ghi"], df["power"], s=2, alpha=0.3)
    r = df["power"].corr(df["ghi"])
    ax.set_title(f"{NAMES[c]}: Pearson r = {r:.2f}")
    ax.set_xlabel("GHI (W/m²)"); ax.set_ylabel("Output power (kW)")
fig.suptitle("Output power vs global horizontal irradiance")
fig.tight_layout(); fig.savefig(FIG / "data_power_vs_ghi.png", dpi=200); plt.close(fig)

# ---------- 6. sky-condition class balance (Problem 1a labels) ----------
shares = pd.DataFrame({NAMES[c]: sky_label(data[c]).value_counts(normalize=True).sort_index()
                       for c in CITIES}).T
shares.columns = SKY_CLASSES
ax = shares.plot(kind="bar", stacked=True, figsize=(7, 4), rot=0)
ax.set_ylabel("Share of rows"); ax.set_title("Sky-condition classes are imbalanced (clear dominates)")
ax.legend(loc="lower right"); plt.tight_layout(); plt.savefig(FIG / "data_sky_classes.png", dpi=200); plt.close()

# ---------- 7. correlation of each numeric feature with power ----------
feats = [f for f in regression_features(lags=True) if not f.startswith("cloud_")]
corr = pd.DataFrame({NAMES[c]: data[c][feats].corrwith(data[c]["power"]) for c in ["davis", "amherst"]})
corr = corr.sort_values("Davis")
ax = corr.plot(kind="barh", figsize=(7, 7))
ax.set_xlabel("Pearson correlation with output power")
ax.set_title("Feature correlation with power")
plt.tight_layout(); plt.savefig(FIG / "data_feature_corr.png", dpi=200); plt.close()

# ---------- 8. split timeline: train / val / test by date ----------
fig, ax = plt.subplots(figsize=(9, 3.5))
colors = {"train": "tab:blue", "val": "tab:orange", "test": "tab:green"}
for i, c in enumerate(CITIES):
    df, split = data[c], get_split(c, "3yr")
    for part in ("train", "val", "test"):
        d = df["date"].iloc[getattr(split, part)]
        ax.barh(i, d.max() - d.min(), left=d.min(), color=colors[part],
                label=part if i == 0 else None)
ax.set_yticks(range(len(CITIES)), [NAMES[c] for c in CITIES])
ax.set_title("Chronological splits by whole days: train 72% / val 8% / test 20%")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
fig.tight_layout(); fig.savefig(FIG / "data_splits.png", dpi=200); plt.close(fig)
print("figures written to", FIG)

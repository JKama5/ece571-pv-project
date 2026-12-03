"""Problem 2: 3-year vs 6-year ablation, plus a training-history curve (1 to 5 years).

For each city with both sheets (Davis, Huron, Santa Barbara, La Jolla), every model is tested on
the SAME period: the last 20% of the 3-year sheet's days (2016-05-27 to 2016-12-31). Only the
amount of history before that period changes (splits.ablation_split):
- 3yr: trains on 2014-01-01 up to the test period (~2.4 years incl. validation),
- 6yr: trains on 2011-01-01 up to the test period (~5.4 years).
Validation = the last 10% of the training days in both cases.

The history curve goes further: the 6yr sheet's days are cut to the last N years before the test
period, N = 1..5, for XGBoost lag. It shows whether the 3yr-vs-6yr difference is a trend.

Hyperparameters are the ones chosen on Davis 3yr validation; not re-tuned.

Run:  .venv\\Scripts\\python scripts/p2_ablation.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pvproj.data import ROOT, load
from pvproj.features import add_features, regression_features
from pvproj.metrics import regression_report
from pvproj.models import make_xgb, mlp_predict, to_matrix, to_tensor, train_mlp
from pvproj.results import log_result
from pvproj.seeds import SEEDS, set_seed
from pvproj.splits import Split, ablation_split

FIG = ROOT / "results" / "figures"
CITIES = ["davis", "huron", "santa_barbara", "la_jolla"]
XGB = dict(max_depth=5, learning_rate=0.1)
MLP = dict(hidden=64, layers=2, lr=3e-3)
FEATS_LAG, FEATS_NOLAG = regression_features(lags=True), regression_features(lags=False)


def fit_and_score(df, split, setup, seeds=SEEDS, methods=("ridge", "xgboost_lag", "mlp_lag"), extra=None,
                  lag_feats=FEATS_LAG):
    """Train each method on split.train (early stopping on split.val), score on split.test, log every seed."""
    train, val, test = (df.iloc[getattr(split, k)] for k in ("train", "val", "test"))
    test = test[~test["power_imputed"]]
    out = {}
    for seed in seeds:
        set_seed(seed)
        preds = {}
        if "ridge" in methods:
            ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
            preds["ridge"] = ridge.fit(train[FEATS_NOLAG], train["power"]).predict(test[FEATS_NOLAG])
        if "xgboost_lag" in methods:
            xgb = make_xgb(seed, **XGB).fit(train[lag_feats], train["power"],
                                            eval_set=[(val[lag_feats], val["power"])], verbose=False)
            preds["xgboost_lag"] = xgb.predict(test[lag_feats])
        if "mlp_lag" in methods:
            xs = StandardScaler().fit(to_matrix(train, lag_feats))
            ys = StandardScaler().fit(train[["power"]])
            X = {k: to_tensor(xs.transform(to_matrix(p, lag_feats))) for k, p in
                 (("train", train), ("val", val), ("test", test))}
            y = {k: to_tensor(ys.transform(p[["power"]]).ravel()) for k, p in (("train", train), ("val", val))}
            mlp, _ = train_mlp(seed, **MLP, Xtr=X["train"], ytr=y["train"], Xva=X["val"], yva=y["val"])
            preds["mlp_lag"] = ys.inverse_transform(mlp_predict(mlp, X["test"]).reshape(-1, 1)).ravel()
        for name, p in preds.items():
            m = regression_report(test["power"], p)
            log_result("p2", setup, name, seed, m, train_days=int(train["date"].nunique()),
                       train_start=str(train["date"].min())[:10], **(extra or {}))
            out.setdefault(name, []).append(m["rmse"])
    return out, test


# ---------- 1. 3yr vs 6yr, same test period ----------
rows = []
for city in CITIES:
    df6, df3 = add_features(load(city, "6yr")), add_features(load(city, "3yr"))
    for use, df in (("3yr", df3), ("6yr", df6)):
        split = ablation_split(df6, df3, use)
        out, test = fit_and_score(df, split, f"ablation/{city}_{use}")
        for name, r in out.items():
            rows.append({"city": city, "history": use, "method": name, "rmse_mean": np.mean(r),
                         "rmse_std": np.std(r), "train_days": len(np.unique(df["date"].iloc[split.train])),
                         "test_first": str(test["date"].min())[:10], "test_last": str(test["date"].max())[:10]})
        print(city, use, {k: round(np.mean(v), 2) for k, v in out.items()})
abl = pd.DataFrame(rows)
abl.to_csv(ROOT / "results" / "p2_ablation_summary.csv", index=False)

# figure: paired bars, 3yr vs 6yr, per city and method
fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=False)
for ax, method in zip(axes, ["ridge", "xgboost_lag", "mlp_lag"]):
    s = abl[abl["method"] == method].pivot(index="city", columns="history", values="rmse_mean").loc[CITIES]
    e = abl[abl["method"] == method].pivot(index="city", columns="history", values="rmse_std").loc[CITIES]
    s.plot(kind="bar", yerr=e, ax=ax, rot=0, capsize=2, color=["#9ecae1", "#3182bd"])
    ax.set_title(method); ax.set_xlabel(""); ax.set_ylabel("Test RMSE (kW)")
    ax.set_xticklabels([c.replace("_", " ") for c in CITIES], fontsize=8)
fig.suptitle("3-year vs 6-year training history, same test period (2016-05-27 to 2016-12-31)")
fig.tight_layout(); fig.savefig(FIG / "p2_ablation_3yr_vs_6yr.png", dpi=200); plt.close(fig)

# ---------- 2. history curve: last N years of the 6yr sheet, XGBoost lag ----------
curve = []
for city in CITIES:
    df6, df3 = add_features(load(city, "6yr")), add_features(load(city, "3yr"))
    full = ablation_split(df6, df3, "6yr")
    trainval_days = np.sort(df6["date"].iloc[np.concatenate([full.train, full.val])].unique())
    test_start = df6["date"].iloc[full.test].min()
    for n in (1, 2, 3, 4, 5):
        days = trainval_days[trainval_days >= test_start - pd.DateOffset(years=n)]
        n_val = int(round(len(days) * 0.1))
        pos = lambda d: np.flatnonzero(df6["date"].isin(d).to_numpy())
        split = Split(pos(days[:-n_val]), pos(days[-n_val:]), full.test)
        out, _ = fit_and_score(df6, split, f"history/{city}_{n}y", methods=("xgboost_lag",), extra={"years": n})
        curve.append({"city": city, "years": n, "rmse_mean": np.mean(out["xgboost_lag"]),
                      "rmse_std": np.std(out["xgboost_lag"])})
        print(city, n, "years:", round(np.mean(out["xgboost_lag"]), 2))
curve = pd.DataFrame(curve)
curve.to_csv(ROOT / "results" / "p2_history_curve.csv", index=False)

fig, ax = plt.subplots(figsize=(7, 4))
for city in CITIES:
    c = curve[curve["city"] == city]
    base = c["rmse_mean"].iloc[0]
    ax.errorbar(c["years"], c["rmse_mean"] / base, yerr=c["rmse_std"] / base, marker="o", capsize=2,
                label=f"{city.replace('_', ' ')} (1 yr: {base:.2f} kW)")
ax.axhline(1, color="gray", lw=0.8)
ax.set_xlabel("Years of training history before the test period"); ax.set_xticks([1, 2, 3, 4, 5])
ax.set_ylabel("Test RMSE relative to 1 year")
ax.set_title("More history: XGBoost lag, same test period (2016-05-27 to 2016-12-31)")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG / "p2_history_curve.png", dpi=200); plt.close(fig)
print(abl.round(3).to_string(index=False))

# ---------- 3. why Santa Barbara gets WORSE with more history: cloud-type codes change in 2016 ----------
# In 2016 the NSRDB cloud-type code 0 ("clear") drops and code 1 ("probably clear") jumps in every city,
# while the clear-sky index (actual cloudiness) does not change: a change in how clouds are labeled,
# not in the weather. All test periods here fall in 2016, so older years teach the old meaning.
shares = []
for city in CITIES:
    df = load(city, "6yr")
    t = pd.crosstab(df["year"], df["cloud_type"], normalize="index")
    for year in t.index:
        shares.append({"city": city, "year": year, "code0_clear": t.loc[year, 0],
                       "code1_probably_clear": t.loc[year, 1] if 1 in t else 0.0,
                       "csi_mean": add_features(df[df["year"] == year])["csi"].mean()})
shares = pd.DataFrame(shares)
shares.to_csv(ROOT / "results" / "p2_cloud_code_shift.csv", index=False)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for city in CITIES:
    s = shares[shares["city"] == city]
    axes[0].plot(s["year"], s["code0_clear"], marker="o", label=city.replace("_", " "))
    axes[1].plot(s["year"], s["code1_probably_clear"], marker="o", label=city.replace("_", " "))
axes[0].set_title("Share of rows with cloud type 0 (clear)"); axes[1].set_title("Share with cloud type 1 (probably clear)")
for ax in axes:
    ax.set_xlabel("Year"); ax.set_ylim(0, 0.85)
axes[0].legend(fontsize=8)
fig.suptitle("Cloud-type labels shift in 2016 while the clear-sky index stays flat")
fig.tight_layout(); fig.savefig(FIG / "p2_cloud_code_shift.png", dpi=200); plt.close(fig)

# same 3yr-vs-6yr comparison for XGBoost lag WITHOUT the cloud-type one-hot columns
no_cloud = [f for f in FEATS_LAG if not f.startswith("cloud_")]
rows = []
for city in CITIES:
    df6, df3 = add_features(load(city, "6yr")), add_features(load(city, "3yr"))
    for use, df in (("3yr", df3), ("6yr", df6)):
        out, _ = fit_and_score(df, ablation_split(df6, df3, use), f"ablation_nocloud/{city}_{use}",
                               methods=("xgboost_lag",), extra={"features": "lag_without_cloud_type"},
                               lag_feats=no_cloud)
        rows.append({"city": city, "history": use, "rmse_mean": np.mean(out["xgboost_lag"]),
                     "rmse_std": np.std(out["xgboost_lag"])})
nocloud = pd.DataFrame(rows)
nocloud.to_csv(ROOT / "results" / "p2_ablation_nocloud.csv", index=False)
both = abl[abl["method"] == "xgboost_lag"].assign(features="with cloud type")[["city", "history", "rmse_mean", "rmse_std", "features"]]
both = pd.concat([both, nocloud.assign(features="without cloud type")])
fig, axes = plt.subplots(1, len(CITIES), figsize=(14, 3.8))
for ax, city in zip(axes, CITIES):
    s = both[both["city"] == city].pivot(index="features", columns="history", values="rmse_mean")
    e = both[both["city"] == city].pivot(index="features", columns="history", values="rmse_std")
    s.plot(kind="bar", yerr=e, ax=ax, rot=0, capsize=2, color=["#9ecae1", "#3182bd"], legend=(city == CITIES[0]))
    ax.set_title(city.replace("_", " ")); ax.set_xlabel(""); ax.tick_params(axis="x", labelsize=8)
axes[0].set_ylabel("Test RMSE (kW)")
fig.suptitle("XGBoost lag, 3yr vs 6yr: dropping cloud type removes Santa Barbara's 6yr penalty")
fig.tight_layout(); fig.savefig(FIG / "p2_ablation_nocloud.png", dpi=200); plt.close(fig)
print(both.round(3).to_string(index=False))

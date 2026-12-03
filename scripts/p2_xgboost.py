"""Problem 2: XGBoost (gradient-boosted trees) on the same-city split.

XGBoost builds trees one at a time; each new tree is fit to the errors the previous trees still
make, and its prediction is added to the total (scaled down by the learning rate). Trees split
on feature thresholds, so no scaling is needed and missing values (the 10:00 lags) are handled
natively: each split learns which side NaN rows go to.

Two feature sets, so it can be compared to both baselines:
- "nolag": weather + engineered features, the same inputs as ridge.
- "lag":   the same plus power at t-1 and t-2, so it can be compared to persistence.

Tuning: a small grid over tree depth and learning rate, scored on VALIDATION with seed 0. The
number of trees is set by early stopping on validation (stop when 100 more trees don't help).
The chosen setting is then trained with every seed and scored once on test.

Run:  .venv\\Scripts\\python scripts/p2_xgboost.py davis
Writes: results/results.csv rows, results/p2_xgb_tuning_<city>.csv, results/figures/p2_xgb_*.png
"""
import itertools
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from xgboost import XGBRegressor

from pvproj.data import ROOT, load
from pvproj.features import add_features, regression_features
from pvproj.metrics import regression_report
from pvproj.results import log_result
from pvproj.seeds import SEEDS, set_seed
from pvproj.splits import get_split

city = sys.argv[1] if len(sys.argv) > 1 else "davis"
span = sys.argv[2] if len(sys.argv) > 2 else "3yr"
setup = f"same_city/{city}_{span}"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"  # XGBoost can train its trees on the GPU

df = add_features(load(city, span))
split = get_split(city, span)
train, val, test = df.iloc[split.train], df.iloc[split.val], df.iloc[split.test]
test = test[~test["power_imputed"]]  # never score against interpolated targets
GRID = {"max_depth": [3, 5, 7], "learning_rate": [0.03, 0.1]}


def make_model(seed: int, max_depth: int, learning_rate: float) -> XGBRegressor:
    return XGBRegressor(
        n_estimators=3000,         # upper limit; early stopping picks the real number
        max_depth=max_depth,       # how many splits deep each tree can go
        learning_rate=learning_rate,
        subsample=0.8,             # each tree sees a random 80% of rows ...
        colsample_bytree=0.8,      # ... and 80% of features: less overfitting, and seeds now matter
        early_stopping_rounds=100,
        eval_metric="rmse",
        random_state=seed,
        device=device,
    )


for feat_name in ("nolag", "lag"):
    feats = regression_features(lags=(feat_name == "lag"))
    fit_sets = [(train[feats], train["power"]), (val[feats], val["power"])]  # last one drives early stopping

    # ---- 1. tune on validation (seed 0) ----
    tuning = []
    for depth, lr in itertools.product(GRID["max_depth"], GRID["learning_rate"]):
        set_seed(0)
        model = make_model(0, depth, lr).fit(train[feats], train["power"], eval_set=fit_sets, verbose=False)
        val_rmse = regression_report(val["power"], model.predict(val[feats]))["rmse"]
        tuning.append({"features": feat_name, "max_depth": depth, "learning_rate": lr,
                       "n_trees": model.best_iteration + 1, "val_rmse": val_rmse})
        print(f"{feat_name} depth={depth} lr={lr}: val RMSE {val_rmse:.2f} ({model.best_iteration + 1} trees)")
    tuning = pd.DataFrame(tuning)
    best = tuning.loc[tuning["val_rmse"].idxmin()]
    depth, lr = int(best["max_depth"]), float(best["learning_rate"])
    print(f"--> {feat_name}: chosen depth={depth}, lr={lr}")

    # ---- 2. train every seed with the chosen setting; score on test once ----
    for seed in SEEDS:
        set_seed(seed)
        model = make_model(seed, depth, lr).fit(train[feats], train["power"], eval_set=fit_sets, verbose=False)
        pred = model.predict(test[feats])
        m = regression_report(test["power"], pred)
        m["val_rmse"] = regression_report(val["power"], model.predict(val[feats]))["rmse"]
        params = dict(features=feat_name, max_depth=depth, learning_rate=lr,
                      n_trees=model.best_iteration + 1, device=device)
        log_result("p2", setup, f"xgboost_{feat_name}", seed, m, **params)
        print(f"xgboost_{feat_name} seed {seed}: {m}")
        if feat_name == "lag":
            # same rows as persistence (10:00 has no lag), for a like-for-like comparison
            has_lag = test["power_lag1"].notna().to_numpy()
            m10 = regression_report(test["power"][has_lag], pred[has_lag])
            log_result("p2", setup + "/steps1-10", f"xgboost_{feat_name}", seed, m10, **params)
        if seed == 0:
            keep_model, keep_pred = model, pred

    # ---- 3. figures (seed 0 model) ----
    tag = f"{city}_{span}_{feat_name}"
    tuning.to_csv(ROOT / "results" / f"p2_xgb_tuning_{city}_{span}_{feat_name}.csv", index=False)

    # 3a. learning curve: RMSE vs number of trees, train and validation
    ev = keep_model.evals_result()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ev["validation_0"]["rmse"], label="train")
    ax.plot(ev["validation_1"]["rmse"], label="validation")
    ax.axvline(keep_model.best_iteration, color="gray", ls="--",
               label=f"early stop: {keep_model.best_iteration + 1} trees")
    ax.set_yscale("log"); ax.set_xlabel("Number of trees"); ax.set_ylabel("RMSE (kW, log scale)")
    ax.set_title(f"XGBoost learning curve, {city} {span}, {feat_name} (depth {depth}, lr {lr})")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG / f"p2_xgb_learning_curve_{tag}.png", dpi=200); plt.close(fig)

    # 3b. predicted vs true on the test set
    y = test["power"].to_numpy()
    r = regression_report(y, keep_pred)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y, keep_pred, s=3, alpha=0.3)
    lim = [0, max(y.max(), keep_pred.max()) * 1.05]
    ax.plot(lim, lim, color="k", lw=1, label="perfect prediction")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("True power (kW)"); ax.set_ylabel("Predicted power (kW)")
    ax.set_title(f"XGBoost {feat_name}, {city} test\nRMSE {r['rmse']:.2f} kW, MAE {r['mae']:.2f} kW")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG / f"p2_xgb_pred_vs_true_{tag}.png", dpi=200); plt.close(fig)

    # 3c. feature importance (gain: average loss reduction from splits on that feature)
    imp = pd.Series(keep_model.get_booster().get_score(importance_type="gain")).sort_values()
    imp = imp / imp.sum()
    fig, ax = plt.subplots(figsize=(6, 6))
    imp.tail(15).plot(kind="barh", ax=ax)
    ax.set_xlabel("Share of total gain"); ax.set_title(f"XGBoost feature importance, {city}, {feat_name}")
    fig.tight_layout(); fig.savefig(FIG / f"p2_xgb_importance_{tag}.png", dpi=200); plt.close(fig)
    imp.to_csv(ROOT / "results" / f"p2_xgb_importance_{tag}.csv", header=["gain_share"])

    # 3d. test error by time of day (step 0 = 10:00 ... 10 = 15:00)
    err = pd.DataFrame({"step": test["step"].to_numpy(), "sq": (y - keep_pred) ** 2})
    by_step = np.sqrt(err.groupby("step")["sq"].mean())
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([f"{10 + s // 2}:{'30' if s % 2 else '00'}" for s in by_step.index], by_step.values)
    ax.set_ylabel("Test RMSE (kW)"); ax.set_title(f"XGBoost {feat_name} error by time of day, {city}")
    fig.tight_layout(); fig.savefig(FIG / f"p2_xgb_rmse_by_hour_{tag}.png", dpi=200); plt.close(fig)

    # 3e. two test weeks, truth vs prediction: the sunniest and the cloudiest by mean clear-sky index
    t = test.assign(pred=keep_pred)
    t["week"] = t["timestamp"].dt.to_period("W")
    weekly_csi = t.groupby("week")["csi"].mean()
    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    for ax, (label, wk) in zip(axes, [("sunniest", weekly_csi.idxmax()), ("cloudiest", weekly_csi.idxmin())]):
        w = t[t["week"] == wk].reset_index(drop=True)
        ax.plot(w["power"], marker=".", label="true")
        ax.plot(w["pred"], marker=".", label="XGBoost")
        ax.set_title(f"{label} test week ({wk}); gaps between days are nights")
        ax.set_ylabel("Power (kW)")
        for b in range(11, len(w), 11):
            ax.axvline(b - 0.5, color="lightgray", lw=0.8)
    axes[0].legend(); axes[1].set_xlabel("Reading (11 per day)")
    fig.tight_layout(); fig.savefig(FIG / f"p2_xgb_weeks_{tag}.png", dpi=200); plt.close(fig)

    # save seed-0 test predictions for later comparison figures
    pd.DataFrame({"timestamp": test["timestamp"], "power": y, "pred": keep_pred}).to_parquet(
        ROOT / "results" / f"p2_pred_xgboost_{tag}.parquet")

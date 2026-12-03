"""Problem 2 cross-city (zero-shot): train on Davis 6yr, test on cities the model never saw.

Arrays differ in size (Davis peaks at 263 kW, the others at 72-132 kW), so the target is
normalized per city: power / capacity, where capacity = the max power in that city's TRAINING
period (a stand-in for the array's rated size, which an operator would know). The power lags get
the same scaling. Predictions are multiplied back by the target city's capacity, so errors are in kW.

Variants (all trained on Davis 6yr only, early stopping on Davis validation):
- feature scaling "source": inputs standardized with Davis training statistics.
- feature scaling "per_city": each city's inputs standardized with its own training-period
  statistics (uses the target's weather only, never its power, so it is still zero-shot).
- "raw_kw": XGBoost with no capacity normalization, to show why it is needed.
References on each target's own test rows:
- persistence (power 30 minutes ago),
- same-city XGBoost lag trained on the target's own training data (the in-domain ceiling).

Hyperparameters are the ones chosen on Davis 3yr validation (p2_xgboost.py / p2_mlp.py), not
re-tuned on any target.

Run:  .venv\\Scripts\\python scripts/p2_cross_city.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from pvproj.data import ROOT, load
from pvproj.features import add_features, regression_features
from pvproj.metrics import regression_report
from pvproj.models import make_xgb, mlp_predict, to_matrix, to_tensor, train_mlp
from pvproj.results import log_result
from pvproj.seeds import SEEDS
from pvproj.splits import get_split

FIG = ROOT / "results" / "figures"
SOURCE = ("davis", "6yr")
TARGETS = [("huron", "6yr"), ("santa_barbara", "6yr"), ("la_jolla", "6yr"), ("amherst", "3yr")]
XGB = dict(max_depth=5, learning_rate=0.1)    # Davis lag choice
MLP = dict(hidden=64, layers=2, lr=3e-3)      # Davis lag choice
LAGS = ["power_lag1", "power_lag2"]


def prepare(city, span):
    """Load a sheet, split it, and add capacity-normalized power and lags."""
    df = add_features(load(city, span))
    split = get_split(city, span)
    cap = df["power"].iloc[split.train].max()
    for c in ["power"] + LAGS:
        df[c + "_n"] = df[c] / cap
    parts = {k: df.iloc[getattr(split, k)] for k in ("train", "val", "test")}
    parts["test"] = parts["test"][~parts["test"]["power_imputed"]]
    return parts, cap


def feature_frame(part, feats, normalized):
    """Inputs; with normalized=True the lag columns are replaced by their capacity-normalized versions."""
    X = part[feats].copy()
    if normalized:
        for c in LAGS:
            if c in X:
                X[c] = part[c + "_n"]
    return X


data = {SOURCE: prepare(*SOURCE)} | {t: prepare(*t) for t in TARGETS}
src, src_cap = data[SOURCE]
print(f"capacity (max training power, kW): " + ", ".join(f"{c} {cap:.1f}" for (c, _), (_, cap) in data.items()))


def log(target, method, seed, pred_kw, extra=None, steps1_10=False):
    city, span = target
    parts, _ = data[target]
    test = parts["test"]
    setup = f"cross_city/davis_6yr->{city}_{span}"
    m = regression_report(test["power"], pred_kw)
    log_result("p2", setup, method, seed, m, **(extra or {}))
    if steps1_10:
        has = test["power_lag1"].notna().to_numpy()
        log_result("p2", setup + "/steps1-10", method, seed,
                   regression_report(test["power"][has], pred_kw[has]), **(extra or {}))
    return m


preds = {}  # (target, method) -> seed-0 prediction in kW, for figures

for feat_name in ("nolag", "lag"):
    feats = regression_features(lags=(feat_name == "lag"))

    for scaling in ("source", "per_city"):
        # one scaler per city: Davis's for every city ("source"), or each city's own ("per_city")
        def scaler_for(key):
            parts = data[SOURCE if scaling == "source" else key][0]
            return StandardScaler().fit(feature_frame(parts["train"], feats, True))

        sx = scaler_for(SOURCE)
        Xs = {k: sx.transform(feature_frame(src[k], feats, True)) for k in ("train", "val")}

        for seed in SEEDS:
            # ---- XGBoost on standardized inputs, normalized target ----
            xgb = make_xgb(seed, **XGB).fit(Xs["train"], src["train"]["power_n"],
                                            eval_set=[(Xs["val"], src["val"]["power_n"])], verbose=False)
            # ---- MLP: same inputs; target normalized, then standardized ----
            ys = StandardScaler().fit(src["train"][["power_n"]])
            mlp, _ = train_mlp(seed, **MLP,
                               Xtr=to_tensor(np.nan_to_num(Xs["train"])),
                               ytr=to_tensor(ys.transform(src["train"][["power_n"]]).ravel()),
                               Xva=to_tensor(np.nan_to_num(Xs["val"])),
                               yva=to_tensor(ys.transform(src["val"][["power_n"]]).ravel()))
            for target in TARGETS:
                parts, cap = data[target]
                Xt = scaler_for(target).transform(feature_frame(parts["test"], feats, True))
                extra = dict(features=feat_name, scaling=scaling, source_cap=src_cap, target_cap=cap)
                p_xgb = xgb.predict(Xt) * cap
                p_mlp = ys.inverse_transform(mlp_predict(mlp, to_tensor(np.nan_to_num(Xt))).reshape(-1, 1)).ravel() * cap
                for name, p in [(f"xgboost_{feat_name}/{scaling}", p_xgb), (f"mlp_{feat_name}/{scaling}", p_mlp)]:
                    m = log(target, name, seed, p, extra, steps1_10=(feat_name == "lag"))
                    if seed == 0:
                        preds[(target, name)] = p
                        print(f"{target[0]:14s} {name:28s} RMSE {m['rmse']:6.2f}  nRMSE {m['nrmse']:.3f}")
# NOTE on MLP inputs: np.nan_to_num sets the standardized NaN lags at 10:00 to 0 (= the training mean
# after scaling). to_matrix's lag_missing column isn't used here, to keep the XGBoost and MLP inputs identical.

# ---- raw kW, no capacity normalization (XGBoost lag, source scaling not needed for trees) ----
feats = regression_features(lags=True)
for seed in SEEDS:
    xgb = make_xgb(seed, **XGB).fit(src["train"][feats], src["train"]["power"],
                                    eval_set=[(src["val"][feats], src["val"]["power"])], verbose=False)
    for target in TARGETS:
        p = xgb.predict(data[target][0]["test"][feats])
        m = log(target, "xgboost_lag/raw_kw", seed, p, dict(features="lag", scaling="none"))
        if seed == 0:
            preds[(target, "xgboost_lag/raw_kw")] = p
            print(f"{target[0]:14s} {'xgboost_lag/raw_kw':28s} RMSE {m['rmse']:6.2f}  nRMSE {m['nrmse']:.3f}")

# ---- references on each target: persistence and the same-city model ----
for target in TARGETS:
    parts, cap = data[target]
    test = parts["test"]
    has = test["power_lag1"].notna()
    m = regression_report(test.loc[has, "power"], test.loc[has, "power_lag1"])
    log_result("p2", f"cross_city/davis_6yr->{target[0]}_{target[1]}/steps1-10", "persistence", 0, m)
    for seed in SEEDS:
        xgb = make_xgb(seed, **XGB).fit(parts["train"][feats], parts["train"]["power"],
                                        eval_set=[(parts["val"][feats], parts["val"]["power"])], verbose=False)
        p = xgb.predict(test[feats])
        m = log(target, "same_city_xgboost_lag", seed, p, dict(features="lag"), steps1_10=True)
        if seed == 0:
            preds[(target, "same_city_xgboost_lag")] = p
            print(f"{target[0]:14s} {'same_city_xgboost_lag':28s} RMSE {m['rmse']:6.2f}  nRMSE {m['nrmse']:.3f}")

# ---- figures ----
res = pd.read_csv(ROOT / "results" / "results.csv")
res = res[res["setup"].str.startswith("cross_city/") & ~res["setup"].str.contains("steps")]
res = res.sort_values("time").drop_duplicates(["setup", "method", "seed"], keep="last")
summ = res.groupby(["setup", "method"])["nrmse"].agg(["mean", "std"]).reset_index()
summ["target"] = summ["setup"].str.split(">").str[1]
summ.to_csv(ROOT / "results" / "p2_cross_city_summary.csv", index=False)

# 1. nRMSE per target: same-city ceiling vs zero-shot variants
# raw_kw (nRMSE ~1.2) is left out here so it doesn't squash the other bars; figure 2 shows it
show = ["same_city_xgboost_lag", "xgboost_lag/source", "mlp_lag/source", "xgboost_lag/per_city",
        "mlp_lag/per_city", "xgboost_nolag/source", "mlp_nolag/source"]
pivot = summ.pivot(index="target", columns="method", values="mean")[show]
err = summ.pivot(index="target", columns="method", values="std")[show]
ax = pivot.plot(kind="bar", yerr=err, figsize=(10, 4.5), rot=0, capsize=2)
ax.set_ylabel("Test nRMSE (lower is better)"); ax.set_xlabel("")
ax.set_title("Cross-city zero-shot: trained on Davis 6yr only, tested on unseen cities")
ax.legend(fontsize=7, ncol=2); plt.tight_layout(); plt.savefig(FIG / "p2_cross_city_nrmse.png", dpi=200); plt.close()

# 2. why capacity normalization matters: raw-kW vs normalized predictions for Huron, one week
target = ("huron", "6yr")
test = data[target][0]["test"].reset_index(drop=True)
wk = test["timestamp"].dt.to_period("W")
w = wk == wk.iloc[len(test) // 2]
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(test.loc[w, "power"].to_numpy(), "k.-", label="true Huron power")
ax.plot(preds[(target, "xgboost_lag/raw_kw")][w.to_numpy()], ".-", label="Davis model, raw kW")
ax.plot(preds[(target, "xgboost_lag/per_city")][w.to_numpy()], ".-", label="Davis model, capacity-normalized")
ax.set_ylabel("Power (kW)"); ax.set_xlabel(f"Reading (11 per day), week of {wk[w].iloc[0]}")
ax.set_title("Zero-shot to Huron: without per-city normalization the Davis model predicts Davis-sized output")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG / "p2_cross_city_normalization_huron.png", dpi=200); plt.close(fig)

# 3. predicted vs true for every target, best zero-shot variant (XGBoost lag, per_city)
fig, axes = plt.subplots(1, len(TARGETS), figsize=(4 * len(TARGETS), 4))
for ax, target in zip(axes, TARGETS):
    y = data[target][0]["test"]["power"].to_numpy()
    p = preds[(target, "xgboost_lag/per_city")]
    r = regression_report(y, p)
    ax.scatter(y, p, s=2, alpha=0.3)
    lim = [0, max(y.max(), p.max()) * 1.05]
    ax.plot(lim, lim, "k", lw=1); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_title(f"{target[0]}: RMSE {r['rmse']:.1f} kW, nRMSE {r['nrmse']:.3f}", fontsize=9)
    ax.set_xlabel("True power (kW)")
axes[0].set_ylabel("Predicted power (kW)")
fig.suptitle("Zero-shot XGBoost (lag, per-city scaling) trained on Davis 6yr")
fig.tight_layout(); fig.savefig(FIG / "p2_cross_city_pred_vs_true.png", dpi=200); plt.close(fig)
print(summ.round(3).to_string(index=False))

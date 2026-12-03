"""Problem 2: random forest (lecture W06) and k-nearest-neighbors regression (lecture W04).

Random forest: many deep decision trees, each grown on a bootstrap sample of the training rows and
choosing each split from a random subset of features; the prediction is the average over trees
(bagging). Averaging cancels much of a single tree's variance. Compare with XGBoost, which adds
trees in sequence instead of averaging independent ones.

k-NN regression: predict the average power of the k training rows closest to the input (Euclidean
distance on standardized features). No training beyond storing the rows. With ~38 features the
curse of dimensionality (W04) is a concern, which the k sweep shows.

Both need NaN-free inputs, so the 10:00 lags are filled with 0 plus a lag_missing column
(models.to_matrix). Hyperparameters are chosen on validation; scaling is fit on training rows.

Run:  .venv\\Scripts\\python scripts/p2_rf_knn.py davis
"""
import itertools
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pvproj.data import ROOT, load
from pvproj.features import add_features, regression_features
from pvproj.metrics import regression_report
from pvproj.models import to_matrix
from pvproj.results import log_result
from pvproj.seeds import SEEDS, set_seed
from pvproj.splits import get_split

city = sys.argv[1] if len(sys.argv) > 1 else "davis"
span = sys.argv[2] if len(sys.argv) > 2 else "3yr"
setup = f"same_city/{city}_{span}"
FIG = ROOT / "results" / "figures"

df = add_features(load(city, span))
split = get_split(city, span)
train, val, test = df.iloc[split.train], df.iloc[split.val], df.iloc[split.test]
test = test[~test["power_imputed"]]
RF_GRID = {"max_features": [0.33, 0.6, 1.0], "min_samples_leaf": [1, 5]}
KNN_K = [1, 3, 5, 10, 20, 40, 80, 160, 320]

knn_curves = {}
for feat_name in ("nolag", "lag"):
    feats = regression_features(lags=(feat_name == "lag"))
    Xtr, Xva, Xte = (to_matrix(p, feats) for p in (train, val, test))
    ytr = train["power"].to_numpy()
    has_lag = test["power_lag1"].notna().to_numpy()

    def log_all(method, seed, pred, **params):
        m = regression_report(test["power"], pred)
        m["val_rmse"] = params.pop("val_rmse")
        log_result("p2", setup, method, seed, m, features=feat_name, **params)
        if feat_name == "lag":
            log_result("p2", setup + "/steps1-10", method, seed,
                       regression_report(test["power"][has_lag], pred[has_lag]), features=feat_name, **params)
        return m

    # ---- random forest: tune on validation (seed 0), then 3 seeds ----
    tuning = []
    for mf, leaf in itertools.product(RF_GRID["max_features"], RF_GRID["min_samples_leaf"]):
        rf = RandomForestRegressor(n_estimators=300, max_features=mf, min_samples_leaf=leaf,
                                   n_jobs=-1, random_state=0).fit(Xtr, ytr)
        tuning.append({"max_features": mf, "min_samples_leaf": leaf,
                       "val_rmse": regression_report(val["power"], rf.predict(Xva))["rmse"]})
    tuning = pd.DataFrame(tuning)
    tuning.to_csv(ROOT / "results" / f"p2_rf_tuning_{city}_{span}_{feat_name}.csv", index=False)
    b = tuning.loc[tuning["val_rmse"].idxmin()]
    mf, leaf = float(b["max_features"]), int(b["min_samples_leaf"])
    for seed in SEEDS:
        set_seed(seed)
        rf = RandomForestRegressor(n_estimators=300, max_features=mf, min_samples_leaf=leaf, oob_score=True,
                                   n_jobs=-1, random_state=seed).fit(Xtr, ytr)
        m = log_all(f"random_forest_{feat_name}", seed, rf.predict(Xte),
                    val_rmse=regression_report(val["power"], rf.predict(Xva))["rmse"],
                    max_features=mf, min_samples_leaf=leaf, n_estimators=300, oob_r2=rf.oob_score_)
        print(f"random_forest_{feat_name} seed {seed}: RMSE {m['rmse']:.2f} (max_features {mf}, leaf {leaf}, OOB R² {rf.oob_score_:.3f})")

    # ---- k-NN: sweep k on validation; deterministic, so one "seed" ----
    curve = []
    for k in KNN_K:
        for weights in ("uniform", "distance"):
            knn = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=k, weights=weights)).fit(Xtr, ytr)
            curve.append({"k": k, "weights": weights,
                          "train_rmse": regression_report(ytr, knn.predict(Xtr))["rmse"],
                          "val_rmse": regression_report(val["power"], knn.predict(Xva))["rmse"]})
    curve = pd.DataFrame(curve)
    curve.to_csv(ROOT / "results" / f"p2_knn_sweep_{city}_{span}_{feat_name}.csv", index=False)
    knn_curves[feat_name] = curve
    b = curve.loc[curve["val_rmse"].idxmin()]
    k, weights = int(b["k"]), b["weights"]
    knn = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=k, weights=weights)).fit(Xtr, ytr)
    for seed in SEEDS:  # identical every seed; logged 3 times so it fits the mean ± std tables
        m = log_all(f"knn_{feat_name}", seed, knn.predict(Xte), val_rmse=b["val_rmse"], k=k, weights=weights)
    print(f"knn_{feat_name}: k={k} ({weights}), RMSE {m['rmse']:.2f}")

# figure: k-NN train and validation RMSE vs k (bias-variance trade-off, W04)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, (feat_name, curve) in zip(axes, knn_curves.items()):
    for weights, ls in (("uniform", "-"), ("distance", "--")):
        c = curve[curve["weights"] == weights]
        ax.plot(c["k"], c["val_rmse"], marker="o", ls=ls, label=f"validation, {weights}")
        if weights == "uniform":
            ax.plot(c["k"], c["train_rmse"], marker=".", ls=":", color="gray", label="train, uniform")
    ax.set_xscale("log"); ax.set_xticks(KNN_K, [str(k) for k in KNN_K])
    ax.set_xlabel("k (neighbors)"); ax.set_ylabel("RMSE (kW)"); ax.set_title(f"{feat_name} features")
    ax.legend(fontsize=8)
best_k = {f: int(c.loc[c["val_rmse"].idxmin(), "k"]) for f, c in knn_curves.items()}
fig.suptitle(f"k-NN regression, {city} {span}: k=1 memorizes the training set (train RMSE 0); "
             f"best validation k = {best_k['nolag']} (nolag), {best_k['lag']} (lag)")
fig.tight_layout(); fig.savefig(FIG / f"p2_knn_k_sweep_{city}_{span}.png", dpi=200); plt.close(fig)

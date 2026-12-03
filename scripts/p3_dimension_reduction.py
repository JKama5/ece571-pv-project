"""Problem 3: dimension reduction, then use the reduced features for Problems 1 and 2.

Reducers (all UNSUPERVISED: they never see the label or power at time t; fit on TRAINING rows only):
- PCA (W10): project onto the d directions of largest variance (eigenvectors of the covariance).
- Kernel PCA (W10): PCA in an implicit RBF feature space, so it can follow curved structure.
  Fit on a 3,000-row random subsample of the training rows (the kernel matrix is n x n).
- Autoencoder (W13, PyTorch on the GPU): encoder in -> 64 -> 32 -> d, decoder d -> 32 -> 64 -> in,
  trained to reproduce its input (MSE). The d-unit bottleneck is the reduced representation.

What gets reduced (standardized with training statistics first):
- sky task:  the strict sky features (29; no GHI / clear-sky GHI / k / DHI / DNI, so no leak).
- power task: the Problem 2 inputs with lags (37 incl. the lag_missing flag).

Deliverables (spec section 5.3):
- intrinsic: PCA explained-variance curve; held-out (test-row) reconstruction MSE vs d for all three;
  trustworthiness of 2-D maps.
- downstream: d = 2 / 5 / 10 -> a linear model and XGBoost, vs the same models on raw features.
  Sky: logistic regression / XGBoost classifier (balanced accuracy). Power: ridge / XGBoost (RMSE).
  Downstream hyperparameters are the ones chosen earlier (not re-tuned on reduced features).
- 2-D maps and figures: scripts/p3_figures.py (reads the CSVs this script writes).

Run:  .venv\\Scripts\\python scripts/p3_dimension_reduction.py davis
"""
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from pvproj.data import ROOT, load
from pvproj.features import SKY_CLASSES, add_features, regression_features, sky_features, sky_label
from pvproj.metrics import classification_report, regression_report
from pvproj.models import DEVICE, make_xgb, to_matrix
from pvproj.reduce import fit_reducer
from pvproj.results import log_result
from pvproj.seeds import SEEDS, set_seed
from pvproj.splits import get_split

city = sys.argv[1] if len(sys.argv) > 1 else "davis"
span = sys.argv[2] if len(sys.argv) > 2 else "3yr"
tag = f"{city}_{span}"
FIG = ROOT / "results" / "figures"
DS = [2, 5, 10]                       # d values fed downstream (spec)
D_CURVE = [1, 2, 3, 5, 7, 10, 15, 20]  # d values for the reconstruction curve

df = add_features(load(city, span))
split = get_split(city, span)
train, val, test = df.iloc[split.train], df.iloc[split.val], df.iloc[split.test]
test = test[~test["power_imputed"]]
parts = {"train": train, "val": val, "test": test}

TASKS = {"sky": sky_features(strict=True), "power": regression_features(lags=True)}


# ---------- downstream models ----------
def downstream(task, X, y, seed):
    """Fit the linear model and XGBoost on (reduced or raw) inputs; return {method: metrics}."""
    out = {}
    sx = StandardScaler().fit(X["train"])
    S = {k: sx.transform(v) for k, v in X.items()}
    if task == "sky":
        lin = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000).fit(S["train"], y["train"])
        out["logreg"] = classification_report(y["test"], lin.predict(S["test"]), labels=[0, 1, 2])
        xgb = XGBClassifier(n_estimators=2000, max_depth=3, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                            early_stopping_rounds=100, eval_metric="mlogloss", random_state=seed, device=DEVICE)
        xgb.fit(X["train"], y["train"], sample_weight=compute_sample_weight("balanced", y["train"]),
                eval_set=[(X["val"], y["val"])], verbose=False)
        out["xgboost"] = classification_report(y["test"], xgb.predict(X["test"]), labels=[0, 1, 2])
    else:
        lin = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(S["train"], y["train"])
        out["ridge"] = regression_report(y["test"], lin.predict(S["test"]))
        xgb = make_xgb(seed, max_depth=5, learning_rate=0.1).fit(X["train"], y["train"],
                                                                eval_set=[(X["val"], y["val"])], verbose=False)
        out["xgboost"] = regression_report(y["test"], xgb.predict(X["test"]))
    return out


rows, intrinsic, evr_curves, maps = [], [], {}, {}
for task, feats in TASKS.items():
    raw = {k: to_matrix(p, feats) for k, p in parts.items()}
    scaler = StandardScaler().fit(raw["train"])
    Z = {k: scaler.transform(v) for k, v in raw.items()}
    y = {k: (sky_label(p).to_numpy() if task == "sky" else p["power"].to_numpy()) for k, p in parts.items()}
    print(f"\n=== {task}: {Z['train'].shape[1]} input dimensions")

    # PCA explained-variance curve (all components) for the elbow
    full = PCA().fit(Z["train"])
    evr_curves[task] = np.cumsum(full.explained_variance_ratio_)
    for frac in (0.8, 0.9, 0.95):
        print(f"  PCA: {int(np.searchsorted(evr_curves[task], frac)) + 1} components reach {frac:.0%} of the variance")

    # raw-feature reference, every seed
    for seed in SEEDS:
        for meth, m in downstream(task, raw, y, seed).items():
            log_result("p3", f"{task}/{tag}/raw", meth, seed, m, d=Z["train"].shape[1])
            rows.append({"task": task, "reducer": "raw", "d": Z["train"].shape[1], "method": meth, "seed": seed, **m})

    # reducers: reconstruction curve (seed 0) and downstream at d = 2, 5, 10 (every seed)
    for kind in ("pca", "kpca", "ae"):
        for d in sorted(set(D_CURVE) | set(DS)):
            if d >= Z["train"].shape[1]:
                continue
            seeds = SEEDS if d in DS else [0]
            for seed in seeds:
                t0 = time.perf_counter()
                enc, rec_mse = fit_reducer(kind, d, Z, seed)
                secs = time.perf_counter() - t0
                if seed == 0:
                    intrinsic.append({"task": task, "reducer": kind, "d": d, "recon_mse": rec_mse,
                                      "explained_var": float(evr_curves[task][d - 1]) if kind == "pca" else np.nan,
                                      "fit_seconds": secs})
                    log_result("p3", f"intrinsic/{task}/{tag}/{kind}_d{d}", kind, 0,
                               {"recon_mse": rec_mse, "explained_var": intrinsic[-1]["explained_var"]})
                    if d == 2:
                        maps[(task, kind)] = enc["test"]
                if d in DS:
                    for meth, m in downstream(task, enc, y, seed).items():
                        log_result("p3", f"{task}/{tag}/{kind}_d{d}", meth, seed, m, recon_mse=rec_mse)
                        rows.append({"task": task, "reducer": kind, "d": d, "method": meth, "seed": seed, **m})
            if d in DS:
                r = [x for x in rows if x["task"] == task and x["reducer"] == kind and x["d"] == d]
                key = "balanced_acc" if task == "sky" else "rmse"
                print(f"  {kind:5s} d={d:2d}: recon MSE {[i for i in intrinsic if i['task'] == task and i['reducer'] == kind and i['d'] == d][0]['recon_mse']:.3f}  "
                      + "  ".join(f"{meth} {key} {np.mean([x[key] for x in r if x['method'] == meth]):.3f}"
                                  for meth in sorted({x['method'] for x in r})))

res = pd.DataFrame(rows).drop(columns=["confusion"], errors="ignore")
res.to_csv(ROOT / "results" / f"p3_runs_{tag}.csv", index=False)
intr = pd.DataFrame(intrinsic)
intr.to_csv(ROOT / "results" / f"p3_intrinsic_{tag}.csv", index=False)

pd.DataFrame({t: pd.Series(c) for t, c in evr_curves.items()}).to_csv(ROOT / "results" / f"p3_pca_evr_{tag}.csv", index_label="n_components_minus_1")
print(intr.round(4).to_string(index=False))
print("figures and 2-D maps: run scripts/p3_figures.py", city)

"""Problem 1: classification. Two labels, seven classifiers, one confusion matrix per model.

Labels (features.py):
- sky:    overcast (k < 0.4) / partly cloudy (0.4-0.85) / clear (>= 0.85), k = GHI / clear-sky GHI.
          GHI, clear-sky GHI and k are never inputs. Three feature sets:
            strict          also drops DHI and DNI (GHI ~ DNI*cos(zenith) + DHI rebuilds the label)
            loose           keeps DHI and DNI, to show how much they leak
            strict_nocloud  strict minus the cloud-type columns (their labels shift in 2016; see Problem 2)
- regime: Low / Medium / High power, cut at the terciles of the city's TRAINING power.
            nolag           weather only
            lag             weather + power at t-1, t-2

Classifiers and the lecture each comes from:
  logistic regression (W03), k-NN (W04), RBF SVM (W05), random forest (W06),
  Gaussian naive Bayes (W07), XGBoost (boosted trees), MLP on the GPU (W13).
Each is tuned on VALIDATION balanced accuracy (seed 0), then trained with every seed and scored
once on test. Classes are imbalanced (clear dominates), so models use class weights where they
support them, and the headline metric is balanced accuracy (mean per-class recall).

Run:  .venv\\Scripts\\python scripts/p1_classification.py davis
"""
import itertools
import json
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
from torch import nn
from xgboost import XGBClassifier

from pvproj.data import ROOT, load
from pvproj.features import (SKY_CLASSES, add_features, regime_label, regime_thresholds,
                             regression_features, sky_features, sky_label)
from pvproj.metrics import classification_report
from pvproj.models import DEVICE, fit_torch, predict_torch, to_matrix, to_tensor
from pvproj.results import log_result
from pvproj.seeds import SEEDS, set_seed
from pvproj.splits import get_split

city = sys.argv[1] if len(sys.argv) > 1 else "davis"
span = sys.argv[2] if len(sys.argv) > 2 else "3yr"
FIG = ROOT / "results" / "figures"
REGIME_CLASSES = ["low", "medium", "high"]

df = add_features(load(city, span))
split = get_split(city, span)
train, val, test = df.iloc[split.train], df.iloc[split.val], df.iloc[split.test]
test = test[~test["power_imputed"]]
cuts = regime_thresholds(train["power"])  # tercile cut points from TRAINING rows only
print(f"{city}: regime cut points {cuts[0]:.1f} / {cuts[1]:.1f} kW, device {DEVICE}")

strict = sky_features(strict=True)
TASKS = {
    ("sky", "strict"): (strict, sky_label, SKY_CLASSES),
    ("sky", "loose"): (sky_features(strict=False), sky_label, SKY_CLASSES),
    ("sky", "strict_nocloud"): ([f for f in strict if not f.startswith("cloud_")], sky_label, SKY_CLASSES),
    ("regime", "nolag"): (regression_features(lags=False), lambda d: regime_label(d["power"], cuts), REGIME_CLASSES),
    ("regime", "lag"): (regression_features(lags=True), lambda d: regime_label(d["power"], cuts), REGIME_CLASSES),
}


# ---------- the seven classifiers: (grid, builder(seed, **params)) ----------
def mlp_builder(seed, hidden, lr):
    return ("mlp", seed, hidden, lr)  # trained separately below (PyTorch)


MODELS = {
    "logreg": ({"C": [0.01, 0.1, 1, 10]},
               lambda seed, C: make_pipeline(StandardScaler(), LogisticRegression(
                   C=C, class_weight="balanced", max_iter=3000))),
    "knn": ({"k": [5, 15, 45, 135]},
            lambda seed, k: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k, weights="distance"))),
    "svm_rbf": ({"C": [0.3, 3, 30]},
                lambda seed, C: make_pipeline(StandardScaler(), SVC(C=C, gamma="scale", class_weight="balanced",
                                                                    random_state=seed))),
    "random_forest": ({"max_features": [0.33, 0.6], "min_samples_leaf": [1, 5]},
                      lambda seed, max_features, min_samples_leaf: RandomForestClassifier(
                          n_estimators=300, max_features=max_features, min_samples_leaf=min_samples_leaf,
                          class_weight="balanced_subsample", n_jobs=-1, random_state=seed)),
    "naive_bayes": ({"var_smoothing": [1e-9, 1e-6, 1e-3]},
                    lambda seed, var_smoothing: make_pipeline(StandardScaler(), GaussianNB(var_smoothing=var_smoothing))),
    "xgboost": ({"max_depth": [3, 5], "learning_rate": [0.1]},
                lambda seed, max_depth, learning_rate: XGBClassifier(
                    n_estimators=2000, max_depth=max_depth, learning_rate=learning_rate, subsample=0.8,
                    colsample_bytree=0.8, early_stopping_rounds=100, eval_metric="mlogloss",
                    random_state=seed, device=DEVICE)),
    "mlp": ({"hidden": [64, 128], "lr": [1e-3, 3e-3]}, mlp_builder),
}
DETERMINISTIC = {"logreg", "knn", "naive_bayes"}  # same result every seed


class MLPClassifier(nn.Module):
    def __init__(self, n_in, hidden, n_classes=3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(hidden, n_classes))  # 3 logits; softmax is inside the loss

    def forward(self, x):
        return self.net(x)


def fit_predict(name, model, X, y, w_classes):
    """Fit on train (early stopping on val where the model has it); return predicted test and val labels."""
    if name == "mlp":
        _, seed, hidden, lr = model
        set_seed(seed)
        sx = StandardScaler().fit(X["train"])
        T = {k: to_tensor(sx.transform(v)) for k, v in X.items()}
        yt = {k: torch.tensor(np.asarray(v), dtype=torch.long, device=DEVICE) for k, v in y.items() if k != "test"}
        net = MLPClassifier(X["train"].shape[1], hidden).to(DEVICE)
        # class-weighted cross-entropy: errors on rare classes cost more (same idea as class_weight="balanced")
        loss = nn.CrossEntropyLoss(weight=torch.tensor(w_classes, dtype=torch.float32, device=DEVICE))
        net, _ = fit_torch(net, (T["train"],), yt["train"], (T["val"],), yt["val"], lr, seed, loss_fn=loss)
        return predict_torch(net, (T["test"],)).argmax(1), predict_torch(net, (T["val"],)).argmax(1)
    if name == "xgboost":
        model.fit(X["train"], y["train"], sample_weight=compute_sample_weight("balanced", y["train"]),
                  eval_set=[(X["val"], y["val"])], verbose=False)
    else:
        model.fit(X["train"], y["train"])
    return model.predict(X["test"]), model.predict(X["val"])


summary = []
for (task, featset), (feats, labeler, classes) in TASKS.items():
    setup = f"{task}/{city}_{span}/{featset}"
    X = {k: to_matrix(p, feats) for k, p in (("train", train), ("val", val), ("test", test))}
    y = {k: labeler(p).to_numpy() for k, p in (("train", train), ("val", val), ("test", test))}
    w_classes = compute_class_weight("balanced", classes=np.arange(3), y=y["train"])
    shares = np.bincount(y["test"], minlength=3) / len(y["test"])
    print(f"\n=== {setup}: {len(feats)} features, test class shares " +
          ", ".join(f"{c} {s:.0%}" for c, s in zip(classes, shares)))

    for name, (grid, builder) in MODELS.items():
        # ---- tune on validation balanced accuracy, seed 0 ----
        best, best_params = -1, None
        for values in itertools.product(*grid.values()):
            params = dict(zip(grid.keys(), values))
            _, pv = fit_predict(name, builder(0, **params), X, y, w_classes)
            score = classification_report(y["val"], pv, labels=[0, 1, 2])["balanced_acc"]
            if score > best:
                best, best_params = score, params
        # ---- every seed, scored once on test ----
        for seed in SEEDS:
            t0 = time.perf_counter()
            pt, pv = fit_predict(name, builder(seed, **best_params), X, y, w_classes)
            m = classification_report(y["test"], pt, labels=[0, 1, 2])
            m["val_balanced_acc"] = classification_report(y["val"], pv, labels=[0, 1, 2])["balanced_acc"]
            m["per_class_recall"] = (np.diag(np.array(m["confusion"])) /
                                     np.maximum(np.array(m["confusion"]).sum(1), 1)).round(4).tolist()
            log_result("p1", setup, name, seed, m, seconds=round(time.perf_counter() - t0, 1), **best_params)
            summary.append({"task": task, "features": featset, "method": name, "seed": seed, **m})
            if name in DETERMINISTIC and seed == SEEDS[0]:
                # deterministic: log the same numbers for the other seeds so every table has 3 rows
                for s in SEEDS[1:]:
                    log_result("p1", setup, name, s, m, **best_params)
                    summary.append({"task": task, "features": featset, "method": name, "seed": s, **m})
                break
        r = [row for row in summary if row["task"] == task and row["features"] == featset and row["method"] == name]
        print(f"  {name:14s} {best_params}  test balanced acc {np.mean([x['balanced_acc'] for x in r]):.3f}"
              f"  macro-F1 {np.mean([x['macro_f1'] for x in r]):.3f}")

res = pd.DataFrame(summary)
res.drop(columns=["confusion", "per_class_recall"]).to_csv(ROOT / "results" / f"p1_runs_{city}_{span}.csv", index=False)

# ---------- figures ----------
tag = f"{city}_{span}"
agg = res.groupby(["task", "features", "method"])[["balanced_acc", "macro_f1", "accuracy"]].agg(["mean", "std"])
agg.round(4).to_csv(ROOT / "results" / f"p1_summary_{tag}.csv")

# 1. balanced accuracy of every method on every task / feature set
order = list(MODELS)
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, task in zip(axes, ("sky", "regime")):
    sets = [f for (t, f) in TASKS if t == task]
    width = 0.8 / len(sets)
    for j, fs in enumerate(sets):
        m = [agg.loc[(task, fs, meth), ("balanced_acc", "mean")] for meth in order]
        e = [agg.loc[(task, fs, meth), ("balanced_acc", "std")] for meth in order]
        ax.bar(np.arange(len(order)) + (j - (len(sets) - 1) / 2) * width, m, width, yerr=e, capsize=2, label=fs)
    ax.set_xticks(range(len(order)), order, rotation=25, fontsize=8)
    ax.set_ylim(0.3, 1.0); ax.axhline(1 / 3, color="gray", ls=":", lw=1)
    ax.set_ylabel("Test balanced accuracy"); ax.set_title(f"{task} classes"); ax.legend(fontsize=8)
fig.suptitle(f"Problem 1, {city} {span}: balanced accuracy by classifier (mean ± std, 3 seeds; dotted = chance)")
fig.tight_layout(); fig.savefig(FIG / f"p1_balanced_acc_{tag}.png", dpi=200); plt.close(fig)

# 2. confusion matrices (row-normalized = recall per true class) for the best method per task / feature set
for (task, fs), (_, _, classes) in TASKS.items():
    sub = agg.loc[(task, fs)]
    best = sub[("balanced_acc", "mean")].idxmax()
    cm = np.array(res[(res["task"] == task) & (res["features"] == fs) & (res["method"] == best)
                      & (res["seed"] == 0)]["confusion"].iloc[0])
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cmn[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=8,
                    color="white" if cmn[i, j] > 0.6 else "black")
    ax.set_xticks(range(3), classes, fontsize=8); ax.set_yticks(range(3), classes, fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"{city} {task} ({fs}), {best}\nbalanced acc {sub.loc[best, ('balanced_acc', 'mean')]:.3f}", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / f"p1_confusion_{task}_{fs}_{tag}.png", dpi=200); plt.close(fig)

# 3. per-class recall for every method, sky strict and regime lag
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, (task, fs, classes) in zip(axes, [("sky", "strict", SKY_CLASSES), ("regime", "lag", REGIME_CLASSES)]):
    rec = np.array([np.mean(np.stack(res[(res["task"] == task) & (res["features"] == fs)
                                         & (res["method"] == meth)]["per_class_recall"].map(np.array)), axis=0)
                    for meth in order])
    for c in range(3):
        ax.bar(np.arange(len(order)) + (c - 1) * 0.27, rec[:, c], 0.27, label=classes[c])
    ax.set_xticks(range(len(order)), order, rotation=25, fontsize=8); ax.set_ylim(0, 1)
    ax.set_ylabel("Test recall"); ax.set_title(f"{task} ({fs})"); ax.legend(fontsize=8)
fig.suptitle(f"Per-class recall, {city} {span}: which classes are hardest")
fig.tight_layout(); fig.savefig(FIG / f"p1_per_class_recall_{tag}.png", dpi=200); plt.close(fig)
print(agg.round(3).to_string())

"""Problem 2: a multilayer perceptron (MLP) in PyTorch, on the same-city split. Runs on the GPU.

An MLP is a stack of fully connected layers: each layer computes ReLU(W x + b), and the last layer
outputs one number, the predicted power. Training = gradient descent on the mean squared error.

Differences from XGBoost that the script has to handle:
- Neural nets can't take NaN inputs. The 10:00 lags are NaN, so they're filled with 0 and a 0/1
  column "lag_missing" tells the network which rows that is.
- Inputs AND the target are standardized (fit on train only). Gradient descent works much better
  when every number is on a similar scale. Predictions are converted back to kW before scoring.
- No built-in early stopping: the loop below scores validation after every epoch, keeps the best
  weights, and stops after PATIENCE epochs without improvement.

The model, the training loop and the device line live in src/pvproj/models.py, shared with later scripts.

Run:  .venv\\Scripts\\python scripts/p2_mlp.py davis
"""
import itertools
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from pvproj.data import ROOT, load
from pvproj.features import add_features, regression_features
from pvproj.metrics import regression_report
from pvproj.models import DEVICE as device, mlp_predict, to_matrix, train_mlp
from pvproj.results import log_result
from pvproj.seeds import SEEDS, set_seed
from pvproj.splits import get_split

city = sys.argv[1] if len(sys.argv) > 1 else "davis"
span = sys.argv[2] if len(sys.argv) > 2 else "3yr"
setup = f"same_city/{city}_{span}"
FIG = ROOT / "results" / "figures"
print("device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")

MAX_EPOCHS, PATIENCE, BATCH = 500, 30, 256
GRID = {"hidden": [64, 128], "layers": [2, 3], "lr": [1e-3, 3e-3]}

df = add_features(load(city, span))
split = get_split(city, span)
train, val, test = df.iloc[split.train], df.iloc[split.val], df.iloc[split.test]
test = test[~test["power_imputed"]]  # never score against interpolated targets


def predict_kw(model, X, y_scaler):
    """Model output converted from standardized units back to kW."""
    return y_scaler.inverse_transform(mlp_predict(model, X).reshape(-1, 1)).ravel()


for feat_name in ("nolag", "lag"):
    feats = regression_features(lags=(feat_name == "lag"))
    x_scaler = StandardScaler().fit(to_matrix(train, feats))  # fit on TRAIN only
    y_scaler = StandardScaler().fit(train[["power"]])
    T = lambda a: torch.tensor(a, dtype=torch.float32, device=device)  # whole split lives on the GPU
    Xtr, Xva, Xte = (T(x_scaler.transform(to_matrix(p, feats))) for p in (train, val, test))
    ytr, yva = (T(y_scaler.transform(p[["power"]]).ravel()) for p in (train, val))

    # ---- 1. tune on validation (seed 0) ----
    tuning = []
    for hidden, layers, lr in itertools.product(GRID["hidden"], GRID["layers"], GRID["lr"]):
        model, hist = train_mlp(0, hidden, layers, lr, Xtr, ytr, Xva, yva, MAX_EPOCHS, PATIENCE, BATCH)
        val_rmse = regression_report(val["power"], predict_kw(model, Xva, y_scaler))["rmse"]
        tuning.append({"features": feat_name, "hidden": hidden, "layers": layers, "lr": lr,
                       "best_epoch": hist["best_epoch"], "val_rmse": val_rmse})
        print(f"{feat_name} hidden={hidden} layers={layers} lr={lr}: val RMSE {val_rmse:.2f} "
              f"(best epoch {hist['best_epoch']})")
    tuning = pd.DataFrame(tuning)
    tuning.to_csv(ROOT / "results" / f"p2_mlp_tuning_{city}_{span}_{feat_name}.csv", index=False)
    b = tuning.loc[tuning["val_rmse"].idxmin()]
    hidden, layers, lr = int(b["hidden"]), int(b["layers"]), float(b["lr"])
    print(f"--> {feat_name}: chosen hidden={hidden}, layers={layers}, lr={lr}")

    # ---- 2. every seed with the chosen setting; score on test once ----
    for seed in SEEDS:
        t0 = time.perf_counter()
        model, hist = train_mlp(seed, hidden, layers, lr, Xtr, ytr, Xva, yva, MAX_EPOCHS, PATIENCE, BATCH)
        secs = time.perf_counter() - t0
        pred = predict_kw(model, Xte, y_scaler)
        m = regression_report(test["power"], pred)
        m["val_rmse"] = regression_report(val["power"], predict_kw(model, Xva, y_scaler))["rmse"]
        n_params = sum(p.numel() for p in model.parameters())
        params = dict(features=feat_name, hidden=hidden, layers=layers, lr=lr, dropout=0.1, batch=BATCH,
                      best_epoch=hist["best_epoch"], epochs_run=len(hist["val"]), n_params=n_params,
                      train_seconds=round(secs, 1), device=device)
        log_result("p2", setup, f"mlp_{feat_name}", seed, m, **params)
        print(f"mlp_{feat_name} seed {seed}: {m}  ({len(hist['val'])} epochs, {secs:.1f}s, {n_params} params)")
        if feat_name == "lag":
            has_lag = test["power_lag1"].notna().to_numpy()
            log_result("p2", setup + "/steps1-10", f"mlp_{feat_name}", seed,
                       regression_report(test["power"][has_lag], pred[has_lag]), **params)
        if seed == 0:
            keep_hist, keep_pred = hist, pred

    # ---- 3. figures (seed 0) ----
    tag = f"{city}_{span}_{feat_name}"
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(keep_hist["train"], label="train (dropout on)")
    ax.plot(keep_hist["val"], label="validation")
    ax.axvline(keep_hist["best_epoch"], color="gray", ls="--", label=f"best epoch {keep_hist['best_epoch']}")
    ax.set_yscale("log"); ax.set_xlabel("Epoch"); ax.set_ylabel("MSE (standardized power, log scale)")
    ax.set_title(f"MLP learning curve, {city} {span}, {feat_name} ({layers}x{hidden}, lr {lr})")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG / f"p2_mlp_learning_curve_{tag}.png", dpi=200); plt.close(fig)

    y = test["power"].to_numpy()
    r = regression_report(y, keep_pred)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y, keep_pred, s=3, alpha=0.3)
    lim = [min(0, keep_pred.min()), max(y.max(), keep_pred.max()) * 1.05]
    ax.plot(lim, lim, color="k", lw=1, label="perfect prediction")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("True power (kW)"); ax.set_ylabel("Predicted power (kW)")
    ax.set_title(f"MLP {feat_name}, {city} test\nRMSE {r['rmse']:.2f} kW, MAE {r['mae']:.2f} kW")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG / f"p2_mlp_pred_vs_true_{tag}.png", dpi=200); plt.close(fig)

    pd.DataFrame({"timestamp": test["timestamp"], "power": y, "pred": keep_pred}).to_parquet(
        ROOT / "results" / f"p2_pred_mlp_{tag}.parquet")

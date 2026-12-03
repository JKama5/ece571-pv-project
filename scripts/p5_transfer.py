"""Problem 5: transfer learning from a data-rich source city to data-poor targets.

SOURCE = Davis 6yr (1,579 training days). TARGETS = Amherst 3yr (the spec's main target), plus
Huron, Santa Barbara and La Jolla 3yr as extra targets. The target "has" only k labeled readings,
k in {10, 50, 100, 500, 1000}, drawn at random from its training split (seeded); its test split is
scored in full. With so few labels there is no target validation set, so target-side training
uses fixed settings chosen in advance (stated below), never tuned on target test rows.

Power is normalized per city by capacity (= max training power, a stand-in for the array's rated
size, as in p2_cross_city.py), lags too; inputs are standardized with DAVIS training statistics
(the better choice in p2_cross_city.py). Predictions are scaled back to the target's kW.

Baselines (spec):
  zero_shot_xgboost / zero_shot_mlp   Davis models applied to the target unchanged
  few_shot_ridge / _xgboost / _mlp    trained on the k target samples only (MLP: 300 epochs, lr 1e-3)
Transfer methods:
  recal_linear      a * (Davis prediction) + b, fit by least squares on the k samples
  recal_seasonal    a * pred + b + pred * (c * cos(day of year) + d * sin(day of year)): a gain that
                    varies with the season, which is what a different panel tilt would need (ridge)
  finetune_head     Davis MLP, only the last layer retrained on the k samples (200 epochs, lr 1e-3)
  finetune_all      Davis MLP, every layer retrained on the k samples (100 epochs, lr 3e-4)
  pooled_xgboost    XGBoost on Davis training rows + the k target rows, the target rows weighted so
                    they carry 20% of the total weight (instance transfer)
Reference: same_city_xgboost = trained on the target's FULL training split (the ceiling).

Deliverables (spec 5.5): target RMSE for zero-shot, few-shot and transfer in one table; transfer gain
at k = 10 / 50 / 100; what transferred (recalibration slopes, zero-shot bias by month).

Run:  .venv\\Scripts\\python scripts/p5_transfer.py
"""
import copy

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.preprocessing import StandardScaler
from torch import nn

from pvproj.data import ROOT, load
from pvproj.features import add_features, regression_features
from pvproj.metrics import regression_report
from pvproj.models import MLP, DEVICE, make_xgb, predict_torch, to_matrix, to_tensor, train_mlp
from pvproj.results import log_result
from pvproj.seeds import SEEDS, set_seed
from pvproj.splits import get_split

FIG = ROOT / "results" / "figures"
SOURCE = ("davis", "6yr")
TARGETS = [("amherst", "3yr"), ("huron", "3yr"), ("santa_barbara", "3yr"), ("la_jolla", "3yr")]
KS = [10, 50, 100, 500, 1000]
FEATS = regression_features(lags=True)
LAGS = ["power_lag1", "power_lag2"]
XGB = dict(max_depth=5, learning_rate=0.1)
MLP_CFG = dict(hidden=64, layers=2, lr=3e-3)


def prepare(city, span):
    df = add_features(load(city, span))
    split = get_split(city, span)
    cap = df["power"].iloc[split.train].max()
    df["y"] = df["power"] / cap
    for c in LAGS:
        df[c] = df[c] / cap  # lags in capacity units too
    parts = {k: df.iloc[getattr(split, k)] for k in ("train", "val", "test")}
    parts["test"] = parts["test"][~parts["test"]["power_imputed"]]
    return parts, cap


src, src_cap = prepare(*SOURCE)
xs = StandardScaler().fit(to_matrix(src["train"], FEATS))          # Davis statistics for every city
ys = StandardScaler().fit(src["train"][["y"]])
X = lambda part: xs.transform(to_matrix(part, FEATS)).astype(np.float32)
Xs = {k: X(v) for k, v in src.items() if k != "test"}
yz = lambda part: ys.transform(part[["y"]]).ravel()


def mlp_pred(net, Xm):
    return ys.inverse_transform(predict_torch(net, (to_tensor(Xm),)).reshape(-1, 1)).ravel()


def finetune(base, Xk, yk, seed, head_only, epochs=None, lr=None):
    """Train a copy of `base` on the k target samples for a fixed number of epochs (no validation set)."""
    net = copy.deepcopy(base)
    for p in net.parameters():
        p.requires_grad = not head_only
    if head_only:
        for p in net.net[-1].parameters():  # the final Linear layer
            p.requires_grad = True
    if epochs is None:
        epochs, lr = (200, 1e-3) if head_only else (100, 3e-4)
    Xt, yt = to_tensor(Xk), to_tensor(ys.transform(yk.reshape(-1, 1)).ravel())
    # no target validation set: train for a fixed number of epochs (patience = epochs disables early stopping)
    opt_params = [p for p in net.parameters() if p.requires_grad]
    net.train()
    opt = torch.optim.Adam(opt_params, lr=lr)
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    for _ in range(epochs):
        order = torch.randperm(len(yt), device=DEVICE, generator=gen)
        for i in range(0, len(yt), 64):
            idx = order[i:i + 64]
            loss = nn.functional.mse_loss(net(Xt[idx]), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    return net


rows, slopes, keep = [], [], {}


def record(target, k, method, seed, pred_n, cap, test):
    m = regression_report(test["power"], pred_n * cap)
    log_result("p5", f"davis_6yr->{target[0]}_{target[1]}/k{k}", method, seed, m, k=k)
    rows.append({"target": target[0], "k": k, "method": method, "seed": seed, **m})
    return m


for seed in SEEDS:
    # ---------- source models, trained once per seed on Davis 6yr ----------
    set_seed(seed)
    src_xgb = make_xgb(seed, **XGB).fit(Xs["train"], src["train"]["y"],
                                        eval_set=[(Xs["val"], src["val"]["y"])], verbose=False)
    src_mlp, _ = train_mlp(seed, **MLP_CFG, Xtr=to_tensor(Xs["train"]), ytr=to_tensor(yz(src["train"])),
                           Xva=to_tensor(Xs["val"]), yva=to_tensor(yz(src["val"])))

    for target in TARGETS:
        tgt, cap = prepare(*target)
        Xt_train, Xt_test = X(tgt["train"]), X(tgt["test"])
        test = tgt["test"]
        z_xgb_tr, z_xgb_te = src_xgb.predict(Xt_train), src_xgb.predict(Xt_test)   # zero-shot, normalized
        z_mlp_te = mlp_pred(src_mlp, Xt_test)
        doy = lambda part: 2 * np.pi * part["timestamp"].dt.dayofyear.to_numpy() / 365.25

        # k-independent: zero-shot and the full-data ceiling (logged under every k for easy tables)
        same = make_xgb(seed, **XGB).fit(Xt_train, tgt["train"]["y"],
                                         eval_set=[(X(tgt["val"]), tgt["val"]["y"])], verbose=False).predict(Xt_test)
        for k in KS:
            record(target, k, "zero_shot_xgboost", seed, z_xgb_te, cap, test)
            record(target, k, "zero_shot_mlp", seed, z_mlp_te, cap, test)
            record(target, k, "same_city_xgboost", seed, same, cap, test)

            rng = np.random.default_rng(seed * 100 + k)
            pick = rng.choice(len(tgt["train"]), k, replace=False)
            Xk, yk = Xt_train[pick], tgt["train"]["y"].to_numpy()[pick]
            part_k = tgt["train"].iloc[pick]

            # ---- few-shot baselines: target samples only ----
            record(target, k, "few_shot_ridge", seed,
                   RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(Xk, yk).predict(Xt_test), cap, test)
            fx = make_xgb(seed, max_depth=3, learning_rate=0.1).set_params(n_estimators=200, early_stopping_rounds=None)
            record(target, k, "few_shot_xgboost", seed, fx.fit(Xk, yk, verbose=False).predict(Xt_test), cap, test)
            set_seed(seed)
            scratch = MLP(Xk.shape[1], 64, 2).to(DEVICE)
            record(target, k, "few_shot_mlp", seed, mlp_pred(finetune(scratch, Xk, yk, seed, head_only=False, epochs=300, lr=1e-3), Xt_test),
                   cap, test)

            # ---- transfer: recalibrate the Davis model's output ----
            lin = LinearRegression().fit(z_xgb_tr[pick].reshape(-1, 1), yk)
            record(target, k, "recal_linear", seed, lin.predict(z_xgb_te.reshape(-1, 1)), cap, test)
            slopes.append({"target": target[0], "k": k, "seed": seed, "slope": lin.coef_[0], "intercept": lin.intercept_})

            def seasonal(z, part):
                d = doy(part)
                return np.column_stack([z, z * np.cos(d), z * np.sin(d)])
            sea = RidgeCV(alphas=np.logspace(-4, 2, 13)).fit(seasonal(z_xgb_tr[pick], part_k), yk)
            record(target, k, "recal_seasonal", seed, sea.predict(seasonal(z_xgb_te, test)), cap, test)

            # ---- transfer: fine-tune the Davis MLP ----
            record(target, k, "finetune_head", seed, mlp_pred(finetune(src_mlp, Xk, yk, seed, True), Xt_test), cap, test)
            ft_all = mlp_pred(finetune(src_mlp, Xk, yk, seed, False), Xt_test)
            record(target, k, "finetune_all", seed, ft_all, cap, test)

            # ---- transfer: pooled instance weighting ----
            w = np.concatenate([np.ones(len(Xs["train"])), np.full(k, 0.2 * len(Xs["train"]) / k / 0.8)])
            pooled = make_xgb(seed, **XGB).fit(np.vstack([Xs["train"], Xk]),
                                               np.concatenate([src["train"]["y"].to_numpy(), yk]), sample_weight=w,
                                               eval_set=[(Xs["val"], src["val"]["y"])], verbose=False)
            record(target, k, "pooled_xgboost", seed, pooled.predict(Xt_test), cap, test)

            if seed == 0 and k == 50:
                keep[target[0]] = {"zero_shot": z_xgb_te, "recal_seasonal": sea.predict(seasonal(z_xgb_te, test)),
                                   "finetune_all": ft_all, "test": test, "cap": cap}
        print(f"seed {seed} {target[0]} done")

res = pd.DataFrame(rows)
res.to_csv(ROOT / "results" / "p5_runs.csv", index=False)
pd.DataFrame(slopes).to_csv(ROOT / "results" / "p5_recal_slopes.csv", index=False)
summ = res.groupby(["target", "k", "method"])[["rmse", "nrmse"]].agg(["mean", "std"]).round(4)
summ.to_csv(ROOT / "results" / "p5_summary.csv")

# transfer gain (spec 5.5): best transfer method vs few-shot baseline and vs zero-shot, per k; positive = helped
TRANSFER = ["recal_linear", "recal_seasonal", "finetune_head", "finetune_all", "pooled_xgboost"]
FEW = ["few_shot_ridge", "few_shot_xgboost", "few_shot_mlp"]
mean = res.groupby(["target", "k", "method"])["rmse"].mean().unstack("method")
gain = pd.DataFrame({
    "best_transfer": mean[TRANSFER].idxmin(axis=1), "best_transfer_rmse": mean[TRANSFER].min(axis=1),
    "best_few_shot": mean[FEW].idxmin(axis=1), "best_few_shot_rmse": mean[FEW].min(axis=1),
    "zero_shot_rmse": mean["zero_shot_xgboost"], "same_city_rmse": mean["same_city_xgboost"]})
gain["gain_vs_few_shot_kw"] = gain["best_few_shot_rmse"] - gain["best_transfer_rmse"]
gain["gain_vs_zero_shot_kw"] = gain["zero_shot_rmse"] - gain["best_transfer_rmse"]
gain.round(3).to_csv(ROOT / "results" / "p5_gain.csv")
print(gain.round(2).to_string())

# ---------- figures ----------
# 1. RMSE vs k for each target
styles = {"zero_shot_xgboost": ("k", "--", ""), "same_city_xgboost": ("gray", ":", ""),
          "few_shot_ridge": ("tab:olive", "--", "o"), "few_shot_xgboost": ("tab:brown", "--", "o"),
          "few_shot_mlp": ("tab:pink", "--", "o"), "recal_linear": ("tab:blue", "-", "s"),
          "recal_seasonal": ("tab:green", "-", "s"), "finetune_head": ("tab:orange", "-", "^"),
          "finetune_all": ("tab:red", "-", "^"), "pooled_xgboost": ("tab:purple", "-", "D")}
fig, axes = plt.subplots(1, len(TARGETS), figsize=(5 * len(TARGETS), 4.5))
for ax, (city, _) in zip(axes, TARGETS):
    sub = res[res["target"] == city]
    for method, (c, ls, mk) in styles.items():
        s = sub[sub["method"] == method].groupby("k")["rmse"].agg(["mean", "std"])
        ax.errorbar(s.index, s["mean"], yerr=s["std"], color=c, ls=ls, marker=mk or None, capsize=2,
                    label=method, lw=1.5 if mk else 1.2)
    ax.set_xscale("log"); ax.set_xticks(KS, [str(k) for k in KS]); ax.set_xlabel("k labeled target readings")
    ax.set_title(city.replace("_", " ")); ax.set_ylabel("Test RMSE (kW)")
    lo = sub[sub["method"] == "same_city_xgboost"]["rmse"].mean()
    ax.set_ylim(lo * 0.8, sub[sub["method"].isin(["zero_shot_xgboost", "recal_linear", "finetune_all"])]["rmse"].max() * 1.6)
axes[0].legend(fontsize=7)
fig.suptitle("Problem 5: transfer from Davis 6yr. Dashed = no transfer (zero-shot black, few-shot), solid = transfer, dotted = full target data")
fig.tight_layout(); fig.savefig(FIG / "p5_rmse_vs_k.png", dpi=200); plt.close(fig)

# 2. what transferred: zero-shot bias by month (normalized), and after seasonal recalibration (k = 50)
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for city, d in keep.items():
    t = d["test"]
    for ax, key in zip(axes, ("zero_shot", "recal_seasonal")):
        b = pd.Series(d[key] - t["y"].to_numpy()).groupby(t["timestamp"].dt.month.to_numpy()).mean()
        ax.plot(b.index, b.values, marker="o", label=city.replace("_", " "))
for ax, title in zip(axes, ("Zero-shot Davis model", "After seasonal recalibration (k = 50)")):
    ax.axhline(0, color="k", lw=0.8); ax.set_xlabel("Month (test period)"); ax.set_title(title)
axes[0].set_ylabel("Mean error (prediction - truth) / capacity"); axes[0].legend(fontsize=8)
fig.suptitle("What did not transfer: the Davis model's seasonal bias on tilted arrays (test months only)")
fig.tight_layout(); fig.savefig(FIG / "p5_bias_by_month.png", dpi=200); plt.close(fig)

# 3. Amherst test week: truth vs zero-shot vs transfer (k = 50, seed 0)
d = keep["amherst"]
t = d["test"].reset_index(drop=True)
wk = t["timestamp"].dt.to_period("W")
w = (wk == wk.iloc[len(t) // 3]).to_numpy()
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(t.loc[w, "power"].to_numpy(), "k.-", label="true")
for key in ("zero_shot", "recal_seasonal", "finetune_all"):
    ax.plot(d[key][w] * d["cap"], ".-", label=key)
for b in range(11, w.sum(), 11):
    ax.axvline(b - 0.5, color="lightgray", lw=0.8)
ax.set_ylabel("Power (kW)"); ax.set_xlabel(f"Reading (11 per day), week of {wk[w].iloc[0]}")
ax.set_title("Amherst test week: Davis model zero-shot vs after transfer with 50 Amherst labels")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG / "p5_week_amherst.png", dpi=200); plt.close(fig)

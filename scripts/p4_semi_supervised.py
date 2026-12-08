"""Problem 4: semi-supervised learning (lecture W12). Only a fraction p of training labels is kept.

For each p in {5, 10, 30, 50, 100}% and each seed, a random p of the training rows keeps its label;
the rest become unlabeled (their features are still available). Validation is cut to the same
fraction, because a deployment that is short of labels is short of validation labels too.
The test set is always the full, fully labeled test split.

Two base tasks, each with supervised-only baselines (trained on the same labeled rows) and
semi-supervised (SSL) methods that also use the unlabeled rows:

power regression (Problem 2 inputs with lags; RMSE). A withheld label is a missing power reading, so the
lags that would come from it are hidden too (hide_lags); the test set keeps its real lags:
  sup_xgboost       XGBoost on labeled rows only
  selftrain_xgboost self-training: fit, predict the unlabeled rows with 5 subsampled models, add the
                    50% with the lowest disagreement as pseudo-labels, refit; 3 rounds
  labelprop_knn     harmonic label propagation (W12) on a 10-NN graph of all training rows, labeled
                    values clamped; test rows predicted from their 10 nearest training rows
  sup_mlp           MLP (37 -> 64 -> 32 -> 1) on labeled rows only
  ae_pretrain_mlp   the same MLP whose first two layers are first trained as an autoencoder's encoder
                    on ALL training rows (no labels needed), then fine-tuned on the labeled rows

sky classification (strict sky features; balanced accuracy):
  sup_logreg, sup_xgboost      supervised-only baselines
  selftrain_xgboost            sklearn SelfTrainingClassifier (adds predictions above 0.9 probability)
  labelspread_knn              label spreading on a 10-NN graph (W12 graph-based methods)
  cotrain_logreg               co-training (W12): view A = humidity / temperature / pressure / wind,
                               view B = cloud type / sun geometry / time; each view's classifier labels
                               its 200 most confident unlabeled rows for the shared pool, 10 rounds

Deliverables (spec 5.4): label-efficiency curve (metric vs p, SSL vs supervised), gain over
supervised-only at each p, and the area under each curve (AUC, trapezoid over p).

Run:  .venv\\Scripts\\python scripts/p4_semi_supervised.py davis
"""
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, kneighbors_graph
from sklearn.preprocessing import StandardScaler
from sklearn.semi_supervised import LabelSpreading, SelfTrainingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from torch import nn
from xgboost import XGBClassifier

from pvproj.data import ROOT, load
from pvproj.features import add_features, regression_features, sky_features, sky_label
from pvproj.metrics import classification_report, regression_report
from pvproj.models import DEVICE, fit_torch, make_xgb, predict_torch, to_matrix, to_tensor
from pvproj.results import log_result
from pvproj.seeds import SEEDS, set_seed
from pvproj.splits import get_split

city = sys.argv[1] if len(sys.argv) > 1 else "davis"
span = sys.argv[2] if len(sys.argv) > 2 else "3yr"
tag = f"{city}_{span}"
FIG = ROOT / "results" / "figures"
FRACS = [0.05, 0.1, 0.3, 0.5, 1.0]

df = add_features(load(city, span))
split = get_split(city, span)
train, val, test = df.iloc[split.train], df.iloc[split.val], df.iloc[split.test]
test = test[~test["power_imputed"]]


def label_mask(n, p, seed, salt):
    """Random p of n rows keep their label (at least 30). salt keeps train and val masks independent."""
    rng = np.random.default_rng(seed * 1000 + salt)
    m = np.zeros(n, bool)
    m[rng.choice(n, max(30, int(round(p * n))), replace=False)] = True
    return m


# ======================= power regression =======================
REG_FEATS = regression_features(lags=True)
Y = {k: p["power"].to_numpy() for k, p in (("train", train), ("val", val), ("test", test))}


def hide_lags(part, labeled):
    """A withheld label is a power reading we do not have, so it cannot be a lag input either.
    Rows are consecutive readings, so row i's lag1 is row i-1's power and lag2 is row i-2's (lags at 10:00
    are already missing). Set a lag to missing when the reading it comes from is unlabeled."""
    part = part.copy()
    src1 = np.r_[False, labeled[:-1]]            # was the reading 30 min earlier labeled?
    src2 = np.r_[False, False, labeled[:-2]]     # and the one 60 min earlier?
    part.loc[~src1, "power_lag1"] = np.nan
    part.loc[~src2, "power_lag2"] = np.nan
    return part


def power_inputs(lab, vlab):
    """Inputs for one (p, seed): train/val lags hidden where their source label is withheld; the test set
    keeps its real lags (in deployment the meter works). Scalers see only what is available."""
    tr, va = hide_lags(train, lab), hide_lags(val, vlab)

    def matrix(part):
        # to_matrix flags a missing lag1; a hidden lag2 also needs its own flag, or its 0 fill looks like 0 kW
        return np.column_stack([to_matrix(part, REG_FEATS), part["power_lag2"].isna().to_numpy(np.float32)])
    xs = StandardScaler().fit(matrix(tr))   # unsupervised: features only
    f = lambda part: xs.transform(matrix(part)).astype(np.float32)
    ys = StandardScaler().fit(Y["train"][lab].reshape(-1, 1))   # target scale from labeled rows only
    return {"train": f(tr), "val": f(va), "test": f(test)}, ys


def reg_selftrain(Xl, yl, Xu, Xv, yv, seed, rounds=3, keep=0.5):
    Xcur, ycur, pool = Xl, yl, Xu
    for _ in range(rounds):
        if len(pool) == 0:
            break
        models = [make_xgb(seed * 10 + j, max_depth=5, learning_rate=0.1).fit(
            Xcur, ycur, eval_set=[(Xv, yv)], verbose=False) for j in range(5)]
        P = np.stack([m.predict(pool) for m in models])
        conf = np.argsort(P.std(0))[: int(len(pool) * keep)]          # lowest disagreement first
        Xcur = np.vstack([Xcur, pool[conf]]); ycur = np.concatenate([ycur, P.mean(0)[conf]])
        pool = np.delete(pool, conf, axis=0)
    return make_xgb(seed, max_depth=5, learning_rate=0.1).fit(Xcur, ycur, eval_set=[(Xv, yv)], verbose=False)


def reg_labelprop(Xtr, ytr, labeled, Xte, iters=300, k=10):
    """Harmonic function on a symmetric kNN graph: each unlabeled value becomes the average of its
    neighbors' values, repeated until it settles; labeled values stay fixed (clamped)."""
    W = kneighbors_graph(Xtr, k, mode="connectivity", include_self=False)
    W = ((W + W.T) > 0).astype(np.float32)
    deg = np.asarray(W.sum(1)).ravel()
    f = np.where(labeled, ytr, ytr[labeled].mean())
    for _ in range(iters):
        f = np.where(labeled, ytr, (W @ f) / deg)
    return KNeighborsRegressor(k, weights="distance").fit(Xtr, f).predict(Xte)


class Regressor(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n_in, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU())
        self.head = nn.Linear(32, 1)

    def forward(self, x):
        return self.head(self.encoder(x)).squeeze(-1)


def reg_mlp(Xl, yl, Xv, yv, seed, X, ys, pretrain_X=None):
    set_seed(seed)
    net = Regressor(Xl.shape[1]).to(DEVICE)
    if pretrain_X is not None:
        # autoencoder: the regressor's encoder + a throwaway decoder, trained to rebuild ALL training rows
        ae = nn.Sequential(net.encoder, nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, Xl.shape[1])).to(DEVICE)
        T = to_tensor(pretrain_X)
        fit_torch(ae, (T,), T, (to_tensor(Xv),), to_tensor(Xv), 3e-3, seed, patience=15)
    yl_s, yv_s = (ys.transform(a.reshape(-1, 1)).ravel() for a in (yl, yv))
    net, _ = fit_torch(net, (to_tensor(Xl),), to_tensor(yl_s), (to_tensor(Xv),), to_tensor(yv_s), 1e-3, seed)
    return ys.inverse_transform(predict_torch(net, (to_tensor(X["test"]),)).reshape(-1, 1)).ravel()


# ======================= sky classification =======================
SKY_FEATS = sky_features(strict=True)
VIEW_A = [f for f in SKY_FEATS if f in ("dew_point", "rel_humidity", "precip_water", "temperature", "pressure",
                                        "wind_speed", "wind_dir_sin", "wind_dir_cos")]
VIEW_B = [f for f in SKY_FEATS if f not in VIEW_A]   # cloud one-hots, zenith, albedo, time encodings, cs_dhi/dni
cs = StandardScaler().fit(train[SKY_FEATS])
C = {k: pd.DataFrame(cs.transform(p[SKY_FEATS]), columns=SKY_FEATS) for k, p in (("train", train), ("val", val), ("test", test))}
L = {k: sky_label(p).to_numpy() for k, p in (("train", train), ("val", val), ("test", test))}


def xgb_clf(seed):
    return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                         random_state=seed, device=DEVICE)


def cotrain(Xa, Xb, y, labeled, seed, rounds=10, per_round=200):
    """Blum & Mitchell style: two views, each classifier adds its most confident unlabeled rows to the
    shared labeled pool; the final prediction averages both views' probabilities."""
    yl = np.where(labeled, y, -1)
    for _ in range(rounds):
        unl = np.flatnonzero(yl < 0)
        if len(unl) == 0:
            break
        for Xv in (Xa, Xb):
            have = yl >= 0
            clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(Xv[have], yl[have])
            unl = np.flatnonzero(yl < 0)
            if len(unl) == 0:
                break
            pr = clf.predict_proba(Xv[unl])
            top = np.argsort(-pr.max(1))[:per_round]
            yl[unl[top]] = clf.classes_[pr[top].argmax(1)]
    have = yl >= 0
    ca = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(Xa[have], yl[have])
    cb = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(Xb[have], yl[have])
    return ca, cb


rows = []


def record(task, method, p, seed, m, secs):
    m = dict(m)
    log_result("p4", f"{task}/{tag}/p{int(p * 100)}", method, seed, m, labeled_frac=p, seconds=round(secs, 1))
    rows.append({"task": task, "method": method, "p": p, "seed": seed, **{k: v for k, v in m.items() if k != "confusion"}})


for p in FRACS:
    for seed in SEEDS:
        lab = label_mask(len(train), p, seed, 1)
        vlab = label_mask(len(val), p, seed, 2)
        # ---------- power regression ----------
        X, ys = power_inputs(lab, vlab)
        Xl, yl, Xu = X["train"][lab], Y["train"][lab], X["train"][~lab]
        Xv, yv = X["val"][vlab], Y["val"][vlab]
        runs = {
            "sup_xgboost": lambda: make_xgb(seed, max_depth=5, learning_rate=0.1).fit(
                Xl, yl, eval_set=[(Xv, yv)], verbose=False).predict(X["test"]),
            "sup_mlp": lambda: reg_mlp(Xl, yl, Xv, yv, seed, X, ys),
        }
        if p < 1.0:  # with every label kept, SSL has nothing extra to use
            runs |= {
                "selftrain_xgboost": lambda: reg_selftrain(Xl, yl, Xu, Xv, yv, seed).predict(X["test"]),
                "labelprop_knn": lambda: reg_labelprop(X["train"], Y["train"], lab, X["test"]),
                "ae_pretrain_mlp": lambda: reg_mlp(Xl, yl, Xv, yv, seed, X, ys, pretrain_X=X["train"]),
            }
        for name, fn in runs.items():
            t0 = time.perf_counter()
            record("power", name, p, seed, regression_report(Y["test"], fn()), time.perf_counter() - t0)
        # ---------- sky classification ----------
        Cl, ll = C["train"][lab], L["train"][lab]
        sw = compute_sample_weight("balanced", ll)
        runs = {
            "sup_logreg": lambda: LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000).fit(
                Cl, ll).predict(C["test"]),
            "sup_xgboost": lambda: xgb_clf(seed).fit(Cl, ll, sample_weight=sw).predict(C["test"]),
        }
        if p < 1.0:
            y_semi = np.where(lab, L["train"], -1)
            runs |= {
                "selftrain_xgboost": lambda: SelfTrainingClassifier(xgb_clf(seed), threshold=0.9, max_iter=5).fit(
                    C["train"], y_semi).predict(C["test"]),
                "labelspread_knn": lambda: LabelSpreading(kernel="knn", n_neighbors=10, alpha=0.2, max_iter=100).fit(
                    C["train"].to_numpy(), y_semi).predict(C["test"].to_numpy()),
                "cotrain_logreg": lambda: (lambda ab: np.argmax(
                    ab[0].predict_proba(C["test"][VIEW_A]) + ab[1].predict_proba(C["test"][VIEW_B]), 1))(
                    cotrain(C["train"][VIEW_A].to_numpy(), C["train"][VIEW_B].to_numpy(), L["train"], lab, seed)),
            }
        for name, fn in runs.items():
            t0 = time.perf_counter()
            record("sky", name, p, seed, classification_report(L["test"], fn(), labels=[0, 1, 2]), time.perf_counter() - t0)
    print(f"p = {p:.0%} done")

res = pd.DataFrame(rows)
res.to_csv(ROOT / "results" / f"p4_runs_{tag}.csv", index=False)

# ---------- label-efficiency curves, gains and AUC ----------
summary = []
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, task, key in ((axes[0], "power", "nrmse"), (axes[1], "sky", "macro_f1")):
    sub = res[res["task"] == task]
    for method, g in sub.groupby("method"):
        s = g.groupby("p")[key].agg(["mean", "std"])
        sup_like = method.startswith("sup_")
        ax.errorbar(s.index * 100, s["mean"], yerr=s["std"], marker="o" if sup_like else "s",
                    ls="--" if sup_like else "-", capsize=2, label=method)
        x = s.index.to_numpy()
        auc = float(np.sum((x[1:] - x[:-1]) * (s["mean"].to_numpy()[1:] + s["mean"].to_numpy()[:-1]) / 2) / (x[-1] - x[0]))
        summary.append({"task": task, "method": method, "metric": key, "auc_normalized": auc,
                        **{f"p{int(q * 100)}": s["mean"].get(q, np.nan) for q in FRACS}})
    ax.set_xscale("log"); ax.set_xticks([5, 10, 30, 50, 100], ["5", "10", "30", "50", "100"])
    ax.set_xlabel("Labeled training rows (%)")
    ax.set_ylabel("Test nRMSE (lower is better)" if task == "power" else "Test macro-F1 (higher is better)")
    ax.set_title(f"{task}: dashed = supervised only, solid = semi-supervised"); ax.legend(fontsize=7)
fig.suptitle(f"Problem 4 label-efficiency curves, {city} {span} (mean ± std, 3 seeds)")
fig.tight_layout(); fig.savefig(FIG / f"p4_label_efficiency_{tag}.png", dpi=200); plt.close(fig)

summ = pd.DataFrame(summary)
# gain of each SSL method over its matching supervised baseline, per p (positive = unlabeled data helped)
base = {"selftrain_xgboost": "sup_xgboost", "labelprop_knn": "sup_xgboost", "ae_pretrain_mlp": "sup_mlp",
        "labelspread_knn": "sup_logreg", "cotrain_logreg": "sup_logreg"}
gains = []
for task, key, sign in (("power", "nrmse", -1), ("sky", "macro_f1", 1)):
    sub = res[res["task"] == task].groupby(["method", "p"])[key].mean()
    for m, b in base.items():
        if (m, 0.1) in sub.index:
            for p in FRACS[:-1]:
                gains.append({"task": task, "method": m, "baseline": b, "p": p,
                              "gain": sign * (sub[(m, p)] - sub[(b, p)])})
gains = pd.DataFrame(gains)
gains.to_csv(ROOT / "results" / f"p4_gains_{tag}.csv", index=False)
summ.to_csv(ROOT / "results" / f"p4_summary_{tag}.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, task in zip(axes, ("power", "sky")):
    g = gains[gains["task"] == task].pivot(index="p", columns="method", values="gain")
    g.index = [f"{int(q * 100)}%" for q in g.index]
    g.plot(kind="bar", ax=ax, rot=0)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Labeled fraction"); ax.set_title(f"{task}: gain over its supervised baseline")
    ax.set_ylabel("nRMSE reduction" if task == "power" else "macro-F1 increase"); ax.legend(fontsize=7)
fig.suptitle(f"Problem 4, {city} {span}: positive = the unlabeled rows helped")
fig.tight_layout(); fig.savefig(FIG / f"p4_gain_{tag}.png", dpi=200); plt.close(fig)
print(summ.round(4).to_string(index=False))
print(gains.round(4).to_string(index=False))

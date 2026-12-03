"""Problem 2 sequence variant: LSTM / GRU on the last K readings (lecture W15).

Each sample is a window of the K readings BEFORE the target time t (rows t-K .. t-1), and the
target is power at t. Every window row holds that reading's weather features, its power, and a
"new_day" flag (1 at the first reading of a day). A day has only 11 readings, so K = 12 always
reaches back into the previous afternoon. Windows are allowed to cross the overnight gap
(make_windows(cross_day=True)), and the flag tells the network where the gap is. With
cross-day windows, every K is scored on exactly the same target rows.

Two variants:
- forecast: only the window. The model never sees the weather at t, so this is a true
  30-minute-ahead forecast. The fair baseline is persistence.
- nowcast:  the window PLUS the weather at t (joined after the recurrent layer). Comparable to
  the XGBoost / MLP lag models, which also see the weather at t.

Models: LSTM for K in {1, 3, 6, 12}; GRU at K = 12; XGBoost on the same window flattened into
one long feature row (so "is the recurrent structure worth it?" can be answered).
Hidden size and learning rate are tuned on validation (seed 0, LSTM, K = 12) for each variant.

Run:  .venv\\Scripts\\python scripts/p2_sequence.py davis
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
from torch import nn

from pvproj.data import ROOT, load
from pvproj.features import add_features, regression_features
from pvproj.metrics import regression_report
from pvproj.models import DEVICE, fit_torch, make_xgb, predict_torch, to_tensor
from pvproj.results import log_result
from pvproj.seeds import SEEDS, set_seed
from pvproj.splits import get_split
from pvproj.windows import make_windows

city = sys.argv[1] if len(sys.argv) > 1 else "davis"
span = sys.argv[2] if len(sys.argv) > 2 else "3yr"
setup = f"sequence/{city}_{span}"
FIG = ROOT / "results" / "figures"
KS = [1, 3, 6, 12]
GRID = {"hidden": [32, 64], "lr": [1e-3, 3e-3]}
print("device:", DEVICE)

df = add_features(load(city, span))
split = get_split(city, span)
weather = regression_features(lags=False)  # 34 weather / time / cloud columns, no lags

# ---- scale everything with TRAINING-row statistics ----
wx = StandardScaler().fit(df[weather].iloc[split.train])
py = StandardScaler().fit(df[["power"]].iloc[split.train])
W = wx.transform(df[weather]).astype(np.float32)                 # weather at every row
P = py.transform(df[["power"]]).astype(np.float32)               # power at every row (standardized)
NEW_DAY = (df["step"].to_numpy() == 0).astype(np.float32)[:, None]
SEQ = np.hstack([W, P, NEW_DAY])                                 # what each window row holds
y = P.ravel()

test_rows = split.test[~df["power_imputed"].to_numpy()[split.test]]  # never score imputed targets
rows = {"train": split.train, "val": split.val, "test": test_rows}


def windows(K):
    """Window tensors, current-weather tensors and targets for each part, for window length K."""
    out = {}
    for part, r in rows.items():
        Xw, yw, t = make_windows(df, SEQ, y, K, cross_day=True, rows=r)
        out[part] = (to_tensor(Xw), to_tensor(W[t]), to_tensor(yw), t)
    return out


class SeqNet(nn.Module):
    """Recurrent layer over the window -> last hidden state (+ current weather) -> small MLP head."""

    def __init__(self, n_seq, n_now, hidden, cell="lstm"):
        super().__init__()
        rnn = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn(n_seq, hidden, batch_first=True)
        self.use_now = n_now > 0
        self.head = nn.Sequential(nn.Linear(hidden + n_now, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, xw, xnow):
        out, _ = self.rnn(xw)       # out: (batch, K, hidden), one hidden state per window step
        h = out[:, -1, :]           # the state after reading the whole window
        if self.use_now:
            h = torch.cat([h, xnow], dim=1)
        return self.head(h).squeeze(-1)


def run_rnn(win, variant, cell, hidden, lr, seed):
    set_seed(seed)
    n_now = W.shape[1] if variant == "nowcast" else 0
    model = SeqNet(SEQ.shape[1], n_now, hidden, cell).to(DEVICE)
    tr, va = win["train"], win["val"]
    t0 = time.perf_counter()
    model, hist = fit_torch(model, tr[:2], tr[2], va[:2], va[2], lr, seed)
    hist["seconds"] = time.perf_counter() - t0
    hist["n_params"] = sum(p.numel() for p in model.parameters())
    return model, hist


def to_kw(z):
    return py.inverse_transform(np.asarray(z).reshape(-1, 1)).ravel()


def score_and_log(method, seed, pred_kw, t, params):
    true = df["power"].to_numpy()[t]
    m = regression_report(true, pred_kw)
    log_result("p2", setup, method, seed, m, **params)
    steps = df["step"].to_numpy()[t] >= 1  # 10:30-15:00, where persistence is defined
    log_result("p2", setup + "/steps1-10", method, seed, regression_report(true[steps], pred_kw[steps]), **params)
    return m


# ---------- persistence on the same target rows ----------
t_test = test_rows
lag1 = df["power_lag1"].to_numpy()[t_test]
ok = ~np.isnan(lag1)
log_result("p2", setup + "/steps1-10", "persistence", 0,
           regression_report(df["power"].to_numpy()[t_test][ok], lag1[ok]))

wins = {K: windows(K) for K in KS}
results, keep = [], {}
for variant in ("forecast", "nowcast"):
    # ---- 1. tune hidden size and learning rate (LSTM, K = 12, seed 0, validation) ----
    tuning = []
    for hidden, lr in itertools.product(GRID["hidden"], GRID["lr"]):
        model, hist = run_rnn(wins[12], variant, "lstm", hidden, lr, 0)
        val_rmse = regression_report(to_kw(wins[12]["val"][2].cpu()), to_kw(predict_torch(model, wins[12]["val"][:2])))["rmse"]
        tuning.append({"variant": variant, "hidden": hidden, "lr": lr, "best_epoch": hist["best_epoch"],
                       "val_rmse": val_rmse, "seconds": hist["seconds"]})
        print(f"{variant} hidden={hidden} lr={lr}: val RMSE {val_rmse:.2f} ({hist['seconds']:.0f}s)")
    tuning = pd.DataFrame(tuning)
    tuning.to_csv(ROOT / "results" / f"p2_seq_tuning_{city}_{span}_{variant}.csv", index=False)
    b = tuning.loc[tuning["val_rmse"].idxmin()]
    hidden, lr = int(b["hidden"]), float(b["lr"])
    print(f"--> {variant}: hidden={hidden}, lr={lr}")

    # ---- 2. LSTM for every K, GRU at K = 12, all seeds ----
    for cell, K in [("lstm", k) for k in KS] + [("gru", 12)]:
        win = wins[K]
        for seed in SEEDS:
            model, hist = run_rnn(win, variant, cell, hidden, lr, seed)
            pred = to_kw(predict_torch(model, win["test"][:2]))
            params = dict(variant=variant, K=K, cell=cell, hidden=hidden, lr=lr, best_epoch=hist["best_epoch"],
                          n_params=hist["n_params"], train_seconds=round(hist["seconds"], 1), device=DEVICE)
            m = score_and_log(f"{cell}_{variant}_K{K}", seed, pred, win["test"][3], params)
            results.append({"model": cell, "variant": variant, "K": K, "seed": seed, **m})
            print(f"{cell}_{variant}_K{K} seed {seed}: RMSE {m['rmse']:.2f} ({hist['seconds']:.0f}s, {hist['n_params']} params)")
            if seed == 0:
                keep[(cell, variant, K)] = (pred, win["test"][3], hist)

    # ---- 3. XGBoost on the same windows, flattened (K * 36 columns, + current weather for nowcast) ----
    for K in KS:
        flat = {}
        for part in rows:
            Xw, Xnow, yw, t = wins[K][part]
            X = Xw.cpu().numpy().reshape(len(t), -1)
            if variant == "nowcast":
                X = np.hstack([X, Xnow.cpu().numpy()])
            flat[part] = (X, yw.cpu().numpy(), t)
        for seed in SEEDS:
            xgb = make_xgb(seed, max_depth=5, learning_rate=0.1).fit(
                flat["train"][0], flat["train"][1], eval_set=[(flat["val"][0], flat["val"][1])], verbose=False)
            pred = to_kw(xgb.predict(flat["test"][0]))
            m = score_and_log(f"xgboost_flat_{variant}_K{K}", seed, pred, flat["test"][2],
                              dict(variant=variant, K=K, n_trees=xgb.best_iteration + 1))
            results.append({"model": "xgboost_flat", "variant": variant, "K": K, "seed": seed, **m})
            if seed == 0:
                keep[("xgboost_flat", variant, K)] = (pred, flat["test"][2], None)
        print(f"xgboost_flat_{variant}_K{K}: RMSE {np.mean([r['rmse'] for r in results[-3:]]):.2f}")

res = pd.DataFrame(results)
summ = res.groupby(["model", "variant", "K"])[["rmse", "mae", "nrmse"]].agg(["mean", "std"]).round(3)
summ.to_csv(ROOT / "results" / f"p2_seq_summary_{city}_{span}.csv")
print(summ.to_string())

# ---------- figures ----------
tag = f"{city}_{span}"
# 1. RMSE vs K, forecast and nowcast, LSTM vs flattened XGBoost (+ GRU point at K = 12)
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
persist = regression_report(df["power"].to_numpy()[t_test][ok], lag1[ok])["rmse"]
for ax, variant in zip(axes, ("forecast", "nowcast")):
    for model, marker in (("lstm", "o"), ("xgboost_flat", "s")):
        s = res[(res["model"] == model) & (res["variant"] == variant)].groupby("K")["rmse"].agg(["mean", "std"])
        ax.errorbar(s.index, s["mean"], yerr=s["std"], marker=marker, capsize=3, label=model)
    g = res[(res["model"] == "gru") & (res["variant"] == variant)]["rmse"]
    ax.errorbar([12.3], [g.mean()], yerr=[g.std(ddof=0)], marker="^", capsize=3, ls="", label="gru (K=12)")
    ax.axhline(persist, color="gray", ls="--", label=f"persistence, steps 1-10 ({persist:.2f})")
    ax.set_xticks(KS); ax.set_xlabel("Window length K (readings)"); ax.set_ylabel("Test RMSE (kW)")
    ax.set_title(f"{variant}: " + ("window only (t-K..t-1)" if variant == "forecast" else "window + weather at t"))
    ax.legend(fontsize=8)
fig.suptitle(f"Sequence models, {city} {span}: test RMSE vs window length (mean Â± std, 3 seeds)")
fig.tight_layout(); fig.savefig(FIG / f"p2_seq_rmse_vs_k_{tag}.png", dpi=200); plt.close(fig)

# 2. learning curves, LSTM K = 12, both variants
fig, ax = plt.subplots(figsize=(7, 4))
for variant in ("forecast", "nowcast"):
    h = keep[("lstm", variant, 12)][2]
    ax.plot(h["train"], label=f"{variant} train"); ax.plot(h["val"], ls="--", label=f"{variant} validation")
ax.set_yscale("log"); ax.set_xlabel("Epoch"); ax.set_ylabel("MSE (standardized power, log)")
ax.set_title(f"LSTM K=12 learning curves, {city} {span}")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG / f"p2_seq_learning_curve_{tag}.png", dpi=200); plt.close(fig)

# 3. error by time of day: forecast vs nowcast vs persistence (LSTM K = 12)
fig, ax = plt.subplots(figsize=(8, 4))
labels = [f"{10 + s // 2}:{'30' if s % 2 else '00'}" for s in range(11)]
width = 0.27
for j, variant in enumerate(("forecast", "nowcast")):
    pred, t, _ = keep[("lstm", variant, 12)]
    e = pd.DataFrame({"step": df["step"].to_numpy()[t], "sq": (df["power"].to_numpy()[t] - pred) ** 2})
    r = np.sqrt(e.groupby("step")["sq"].mean())
    ax.bar(r.index + (j - 1) * width, r.values, width, label=f"LSTM K=12 {variant}")
e = pd.DataFrame({"step": df["step"].to_numpy()[t_test][ok], "sq": (df["power"].to_numpy()[t_test][ok] - lag1[ok]) ** 2})
r = np.sqrt(e.groupby("step")["sq"].mean())
ax.bar(r.index + width, r.values, width, label="persistence", color="gray")
ax.set_xticks(range(11), labels); ax.set_ylabel("Test RMSE (kW)")
ax.set_title(f"Error by time of day, {city} {span}: the 10:00 forecast has only yesterday's readings")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG / f"p2_seq_rmse_by_hour_{tag}.png", dpi=200); plt.close(fig)

# 4. cloudiest test week: truth vs forecast vs nowcast vs persistence
pred_f, t, _ = keep[("lstm", "forecast", 12)]
pred_n = keep[("lstm", "nowcast", 12)][0]
d = pd.DataFrame({"timestamp": df["timestamp"].to_numpy()[t], "power": df["power"].to_numpy()[t],
                  "csi": df["csi"].to_numpy()[t], "forecast": pred_f, "nowcast": pred_n,
                  "persistence": df["power_lag1"].to_numpy()[t]})
d["week"] = d["timestamp"].dt.to_period("W")
wk = d.groupby("week")["csi"].mean().idxmin()
w = d[d["week"] == wk].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(w["power"], "k.-", label="true")
ax.plot(w["persistence"], ".-", color="gray", alpha=0.7, label="persistence")
ax.plot(w["forecast"], ".-", label="LSTM forecast (no weather at t)")
ax.plot(w["nowcast"], ".-", label="LSTM nowcast (+ weather at t)")
for b in range(11, len(w), 11):
    ax.axvline(b - 0.5, color="lightgray", lw=0.8)
ax.set_ylabel("Power (kW)"); ax.set_xlabel(f"Reading (11 per day), week of {wk}")
ax.set_title(f"Cloudiest test week, {city}: truth vs persistence vs LSTM K=12 forecast and nowcast")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG / f"p2_seq_week_{tag}.png", dpi=200); plt.close(fig)

pd.DataFrame({"timestamp": d["timestamp"], "power": d["power"], "lstm_forecast": pred_f,
              "lstm_nowcast": pred_n}).to_parquet(ROOT / "results" / f"p2_pred_lstm_{tag}.parquet")

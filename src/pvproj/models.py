"""Model builders shared by the Problem 2 scripts (and later problems).

The code is the same as first written in scripts/p2_xgboost.py and scripts/p2_mlp.py, moved here
so the cross-city and ablation scripts train models exactly the same way.
"""
import numpy as np
import pandas as pd
import torch
from torch import nn
from xgboost import XGBRegressor

from .seeds import set_seed

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------- XGBoost ----------
def make_xgb(seed: int, max_depth: int, learning_rate: float) -> XGBRegressor:
    return XGBRegressor(
        n_estimators=3000,         # upper limit; early stopping picks the real number
        max_depth=max_depth,       # how many splits deep each tree can go
        learning_rate=learning_rate,
        subsample=0.8,             # each tree sees a random 80% of rows ...
        colsample_bytree=0.8,      # ... and 80% of features: less overfitting, and seeds now matter
        early_stopping_rounds=100,
        eval_metric="rmse",
        random_state=seed,
        device=DEVICE,
    )


# ---------- MLP ----------
def to_matrix(part: pd.DataFrame, feats: list[str]) -> np.ndarray:
    """Feature matrix with NaN lags replaced by 0 plus a missing-lag indicator column."""
    X = part[feats].copy()
    if "power_lag1" in feats:
        X["lag_missing"] = X["power_lag1"].isna().astype(float)
        X = X.fillna(0.0)
    return X.to_numpy(dtype=np.float32)


def to_tensor(a) -> torch.Tensor:
    return torch.tensor(np.asarray(a), dtype=torch.float32, device=DEVICE)


class MLP(nn.Module):
    def __init__(self, n_in: int, hidden: int, layers: int, dropout: float = 0.1):
        super().__init__()
        blocks, width = [], n_in
        for _ in range(layers):
            blocks += [nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(dropout)]
            width = hidden
        blocks.append(nn.Linear(width, 1))  # one output: power (in standardized units)
        self.net = nn.Sequential(*blocks)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(seed, hidden, layers, lr, Xtr, ytr, Xva, yva, max_epochs=500, patience=30, batch=256):
    """Train with early stopping on validation. Inputs are tensors already on DEVICE.
    Returns the model with the best validation weights, and the loss history."""
    set_seed(seed)
    model = MLP(Xtr.shape[1], hidden, layers).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)  # reproducible shuffling
    best, best_state, wait, hist = np.inf, None, 0, {"train": [], "val": []}
    for epoch in range(max_epochs):
        model.train()  # dropout on
        order = torch.randperm(len(Xtr), device=DEVICE, generator=gen)
        total = 0.0
        for i in range(0, len(Xtr), batch):
            idx = order[i:i + batch]
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            opt.zero_grad()   # clear the previous step's gradients
            loss.backward()   # backpropagation: d loss / d every weight
            opt.step()        # move every weight a small step downhill
            total += loss.item() * len(idx)
        model.eval()  # dropout off
        with torch.no_grad():
            val_loss = loss_fn(model(Xva), yva).item()
        hist["train"].append(total / len(Xtr)); hist["val"].append(val_loss)
        if val_loss < best:
            best, wait = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    hist["best_epoch"] = int(np.argmin(hist["val"]))
    return model, hist


def mlp_predict(model, X) -> np.ndarray:
    """Raw model output (standardized units) as a numpy array."""
    model.eval()
    with torch.no_grad():
        return model(X).cpu().numpy()


# ---------- generic PyTorch training loop (sequence models and later problems) ----------
def fit_torch(model, train_inputs, ytr, val_inputs, yva, lr, seed, max_epochs=300, patience=25,
              batch=256, clip=1.0, loss_fn=None):
    """Same loop as train_mlp, but for any model whose forward takes several tensors.
    train_inputs / val_inputs: tuples of tensors on DEVICE, all with the same first dimension.
    clip: gradient-norm clipping (W15: keeps RNN gradients from exploding); None to disable.
    loss_fn: defaults to mean squared error (regression); pass nn.CrossEntropyLoss(...) for classification.
    The caller builds the model AFTER set_seed(seed), so the initial weights are reproducible."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = loss_fn or nn.MSELoss()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    n = len(ytr)
    best, best_state, wait, hist = np.inf, None, 0, {"train": [], "val": []}
    for epoch in range(max_epochs):
        model.train()
        order = torch.randperm(n, device=DEVICE, generator=gen)
        total = 0.0
        for i in range(0, n, batch):
            idx = order[i:i + batch]
            loss = loss_fn(model(*(t[idx] for t in train_inputs)), ytr[idx])
            opt.zero_grad()
            loss.backward()
            if clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(*val_inputs), yva).item()
        hist["train"].append(total / n); hist["val"].append(val_loss)
        if val_loss < best:
            best, wait = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    hist["best_epoch"] = int(np.argmin(hist["val"]))
    return model, hist


def predict_torch(model, inputs) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(*inputs).cpu().numpy()

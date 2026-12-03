"""Dimension reducers for Problem 3 (and the autoencoder idea reused in Problem 4).

All are unsupervised: they see only standardized features, never labels. Fit on training rows only.
"""
import numpy as np
import torch
from sklearn.decomposition import PCA, KernelPCA
from torch import nn

from .models import DEVICE, fit_torch, to_tensor
from .seeds import set_seed

KPCA_FIT_ROWS = 3000  # kernel PCA builds an n x n kernel matrix, so it is fit on a random subsample


class AutoEncoder(nn.Module):
    """encoder in -> 64 -> 32 -> d, decoder d -> 32 -> 64 -> in; trained to reproduce its input."""

    def __init__(self, n_in, d):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n_in, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, d))
        self.decoder = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, n_in))

    def forward(self, x):
        return self.decoder(self.encoder(x))


def fit_reducer(kind, d, Z, seed):
    """kind: "pca", "kpca" or "ae". Z: dict of standardized matrices with keys train / val / test.
    Fits on Z["train"] (the autoencoder also early-stops on Z["val"]).
    Returns (encoded dict with the same keys, reconstruction MSE on Z["test"])."""
    if kind == "pca":
        r = PCA(n_components=d, random_state=seed).fit(Z["train"])
        enc = {k: r.transform(v) for k, v in Z.items()}
        rec = r.inverse_transform(enc["test"])
    elif kind == "kpca":
        rng = np.random.default_rng(seed)
        n = min(KPCA_FIT_ROWS, len(Z["train"]))
        sub = Z["train"][rng.choice(len(Z["train"]), n, replace=False)]
        r = KernelPCA(n_components=d, kernel="rbf", gamma=1.0 / Z["train"].shape[1],
                      fit_inverse_transform=True, random_state=seed).fit(sub)
        enc = {k: r.transform(v) for k, v in Z.items()}
        rec = r.inverse_transform(enc["test"])
    elif kind == "ae":
        set_seed(seed)
        ae = AutoEncoder(Z["train"].shape[1], d).to(DEVICE)
        T = {k: to_tensor(v) for k, v in Z.items()}
        ae, _ = fit_torch(ae, (T["train"],), T["train"], (T["val"],), T["val"], 3e-3, seed, patience=20)
        ae.eval()
        with torch.no_grad():
            enc = {k: ae.encoder(v).cpu().numpy() for k, v in T.items()}
            rec = ae(T["test"]).cpu().numpy()
    else:
        raise ValueError(kind)
    return enc, float(np.mean((Z["test"] - rec) ** 2))

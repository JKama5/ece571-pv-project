"""Problem 3 figures, from the CSVs written by p3_dimension_reduction.py, plus 2-D maps.

- p3_intrinsic_<tag>.png:  PCA cumulative explained variance (elbow) and held-out reconstruction MSE vs d
- p3_downstream_<tag>.png: reduce-then-predict vs raw features, d = 2 / 5 / 10
- p3_maps_<tag>.png:       2-D PCA, kernel PCA, autoencoder, t-SNE and UMAP maps of the strict sky features
                           on the test rows, colored by sky class and by power, with trustworthiness
                           (do points that are neighbors in the map also neighbor in the 29-D space?)
The 2-D reducers are refit here with seed 0 on training rows (cheap); t-SNE and UMAP only embed the
rows they are given, so they are run on the test rows directly (unsupervised, no labels used).

Run:  .venv\\Scripts\\python scripts/p3_figures.py davis
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.preprocessing import StandardScaler

from pvproj.data import ROOT, load
from pvproj.features import SKY_CLASSES, add_features, regression_features, sky_features, sky_label
from pvproj.models import to_matrix
from pvproj.reduce import fit_reducer
from pvproj.splits import get_split

city = sys.argv[1] if len(sys.argv) > 1 else "davis"
span = sys.argv[2] if len(sys.argv) > 2 else "3yr"
tag = f"{city}_{span}"
FIG = ROOT / "results" / "figures"
DS = [2, 5, 10]
MAX_MAP_ROWS = 3000

df = add_features(load(city, span))
split = get_split(city, span)
train, val, test = df.iloc[split.train], df.iloc[split.val], df.iloc[split.test]
test = test[~test["power_imputed"]]
parts = {"train": train, "val": val, "test": test}
TASKS = {"sky": sky_features(strict=True), "power": regression_features(lags=True)}
res = pd.read_csv(ROOT / "results" / f"p3_runs_{tag}.csv")
intr = pd.read_csv(ROOT / "results" / f"p3_intrinsic_{tag}.csv")


def standardized(feats):
    raw = {k: to_matrix(p, feats) for k, p in parts.items()}
    sc = StandardScaler().fit(raw["train"])
    return {k: sc.transform(v) for k, v in raw.items()}


# ---------- 1. intrinsic quality ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
evr = {}
for task, feats in TASKS.items():
    curve = np.cumsum(PCA().fit(standardized(feats)["train"]).explained_variance_ratio_)
    evr[task] = curve
    axes[0].plot(range(1, len(curve) + 1), curve, marker=".", label=f"{task} ({len(curve)} dims)")
pd.DataFrame({t: pd.Series(c) for t, c in evr.items()}).to_csv(ROOT / "results" / f"p3_pca_evr_{tag}.csv",
                                                                 index_label="n_components_minus_1")
for frac in (0.9, 0.95):
    axes[0].axhline(frac, color="gray", ls=":", lw=1)
for d in DS:
    axes[0].axvline(d, color="lightgray", lw=0.8)
axes[0].set_xlabel("Number of PCA components d"); axes[0].set_ylabel("Cumulative explained variance")
axes[0].set_title("PCA explained variance (train rows); dotted = 90% / 95%"); axes[0].legend()
for (task, kind), g in intr.groupby(["task", "reducer"]):
    axes[1].plot(g["d"], g["recon_mse"], marker="o", ls="-" if task == "power" else "--", label=f"{kind}, {task}")
axes[1].set_xlabel("d"); axes[1].set_ylabel("Test reconstruction MSE (standardized units)")
axes[1].set_title("Held-out reconstruction error vs d"); axes[1].legend(fontsize=8)
fig.suptitle(f"Problem 3 intrinsic quality, {city} {span}")
fig.tight_layout(); fig.savefig(FIG / f"p3_intrinsic_{tag}.png", dpi=200); plt.close(fig)

# ---------- 2. downstream: reduced vs raw ----------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, task, key, better in ((axes[0], "sky", "balanced_acc", "higher"), (axes[1], "power", "rmse", "lower")):
    sub = res[res["task"] == task]
    for meth, mk in zip(sorted(sub["method"].unique()), ("o", "s")):
        rawv = sub[(sub["reducer"] == "raw") & (sub["method"] == meth)][key].mean()
        ax.axhline(rawv, ls=":", color="k" if mk == "o" else "gray", lw=1, label=f"{meth} on raw ({rawv:.3f})")
        for kind, ls in (("pca", "-"), ("kpca", "--"), ("ae", "-.")):
            g = sub[(sub["reducer"] == kind) & (sub["method"] == meth)].groupby("d")[key].agg(["mean", "std"])
            ax.errorbar(g.index, g["mean"], yerr=g["std"], marker=mk, ls=ls, capsize=2, label=f"{meth} on {kind}")
    ax.set_xticks(DS); ax.set_xlabel("d (reduced dimensions)")
    ax.set_ylabel("Test balanced accuracy" if task == "sky" else "Test RMSE (kW)")
    ax.set_title(f"{task}: {key} ({better} is better)"); ax.legend(fontsize=7, ncol=2)
fig.suptitle(f"Problem 3 downstream, {city} {span}: reduce-then-predict vs raw features (3 seeds)")
fig.tight_layout(); fig.savefig(FIG / f"p3_downstream_{tag}.png", dpi=200); plt.close(fig)

# ---------- 3. 2-D maps of the strict sky features ----------
import umap  # noqa: E402  (slow import, only needed here)

Z = standardized(TASKS["sky"])
rng = np.random.default_rng(0)
idx = rng.choice(len(Z["test"]), min(MAX_MAP_ROWS, len(Z["test"])), replace=False)
emb = {}
for kind, name in (("pca", "PCA"), ("kpca", "Kernel PCA"), ("ae", "Autoencoder")):
    enc, _ = fit_reducer(kind, 2, Z, seed=0)
    emb[name] = enc["test"][idx]
emb["t-SNE"] = TSNE(2, perplexity=30, random_state=0, init="pca").fit_transform(Z["test"][idx])
emb["UMAP"] = umap.UMAP(n_components=2, random_state=0).fit_transform(Z["test"][idx])
trust = {k: trustworthiness(Z["test"][idx], v, n_neighbors=10) for k, v in emb.items()}
pd.Series(trust, name="trustworthiness").to_csv(ROOT / "results" / f"p3_trustworthiness_{tag}.csv")
print("trustworthiness (k = 10):", {k: round(v, 3) for k, v in trust.items()})

sky = sky_label(test).to_numpy()[idx]
power = test["power"].to_numpy()[idx]
colors = ["tab:gray", "tab:orange", "tab:blue"]
fig, axes = plt.subplots(2, 5, figsize=(22, 8.5))
for j, (name, e) in enumerate(emb.items()):
    for c in range(3):
        axes[0, j].scatter(e[sky == c, 0], e[sky == c, 1], s=3, alpha=0.5, color=colors[c], label=SKY_CLASSES[c])
    axes[0, j].set_title(f"{name} (trustworthiness {trust[name]:.3f})", fontsize=10)
    sc = axes[1, j].scatter(e[:, 0], e[:, 1], s=3, alpha=0.6, c=power, cmap="viridis")
    for ax in axes[:, j]:
        ax.set_xticks([]); ax.set_yticks([])
axes[0, 0].legend(markerscale=4, fontsize=8); axes[0, 0].set_ylabel("colored by sky class")
axes[1, 0].set_ylabel("colored by power (kW)")
fig.colorbar(sc, ax=axes[1, :].tolist(), shrink=0.8, label="Output power (kW)")
fig.suptitle(f"2-D maps of the strict sky features (29 dims, no irradiance), {city}: {len(idx)} test rows")
fig.savefig(FIG / f"p3_maps_{tag}.png", dpi=170, bbox_inches="tight"); plt.close(fig)

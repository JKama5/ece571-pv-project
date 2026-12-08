"""Two validation checks quoted in the report (Davis 3yr, strict sky features, logistic regression).

1. Problem 1 class weighting: balanced class weights vs none, on validation and test.
2. Problem 3 past the spec's d range: PCA with d = 10, 15, 18, 20, 22, 25 vs raw features.

Prints balanced accuracy only; nothing is logged to results.csv (these are checks, not new methods).
Logistic regression has no randomness, so the numbers are identical on every machine.

Run:  .venv\\Scripts\\python scripts/checks_p1_p3.py
"""
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

from pvproj.data import load
from pvproj.features import add_features, sky_features, sky_label
from pvproj.splits import get_split

df = add_features(load("davis", "3yr")).reset_index(drop=True)
X = df[sky_features(strict=True)].to_numpy(float)
y = sky_label(df).to_numpy()
split = get_split("davis", "3yr")

scaler = StandardScaler().fit(X[split.train])  # training statistics only
Z = {part: scaler.transform(X[getattr(split, part)]) for part in ("train", "val", "test")}
Y = {part: y[getattr(split, part)] for part in ("train", "val", "test")}

print(f"{'inputs':>8} {'weights':>9} {'val':>6} {'test':>6}")
for weights in (None, "balanced"):
    for d in (None, 10, 15, 18, 20, 22, 25):  # None = raw features
        if d is None:
            T = Z
        else:
            pca = PCA(n_components=d).fit(Z["train"])  # unsupervised, training rows only
            T = {part: pca.transform(Z[part]) for part in Z}
        model = LogisticRegression(max_iter=3000, class_weight=weights).fit(T["train"], Y["train"])
        val = balanced_accuracy_score(Y["val"], model.predict(T["val"]))
        test = balanced_accuracy_score(Y["test"], model.predict(T["test"]))
        print(f"{'raw' if d is None else f'PCA {d}':>8} {str(weights):>9} {val:6.3f} {test:6.3f}")

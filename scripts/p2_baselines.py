"""Problem 2 starter: two simple baselines on the same-city split. Every later method has to beat these.

- persistence: predict that power stays the same as 30 minutes ago (power_lag1). The standard
  reference for very-short-term forecasting. Undefined at 10:00, so it's scored on steps 1-10 only.
- ridge: linear regression with an L2 penalty on the weather features (no lags). Scaling and the
  model sit in one Pipeline, so the scaler is fit on the training rows only.

Run:  .venv/bin/python scripts/p2_baselines.py davis
"""
import sys

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pvproj.data import load
from pvproj.features import add_features, regression_features
from pvproj.metrics import regression_report
from pvproj.results import log_result
from pvproj.seeds import SEEDS, set_seed
from pvproj.splits import get_split

city = sys.argv[1] if len(sys.argv) > 1 else "davis"
span = sys.argv[2] if len(sys.argv) > 2 else "3yr"
setup = f"same_city/{city}_{span}"

df = add_features(load(city, span))
split = get_split(city, span)
test = df.iloc[split.test]
test = test[~test["power_imputed"]]  # never score against interpolated targets

# persistence (deterministic, so one "seed" is enough)
has_lag = test["power_lag1"].notna()
m = regression_report(test.loc[has_lag, "power"], test.loc[has_lag, "power_lag1"])
log_result("p2", setup + "/steps1-10", "persistence", 0, m)
print(f"{'persistence':12s} (steps 1-10) {m}")

# ridge, alpha chosen on the validation split
feats = regression_features(lags=False)
train, val = df.iloc[split.train], df.iloc[split.val]
for seed in SEEDS:
    set_seed(seed)
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
    model.fit(train[feats], train["power"])
    m = regression_report(test["power"], model.predict(test[feats]))
    m["val_rmse"] = regression_report(val["power"], model.predict(val[feats]))["rmse"]
    log_result("p2", setup, "ridge", seed, m, alpha=float(model[-1].alpha_))
    print(f"{'ridge':12s} seed {seed}: {m}")

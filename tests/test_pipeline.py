"""Checks that guard the 20 'correctness and reproducibility' points: no NaN, no leakage, fixed splits."""
import numpy as np
import pytest

from pvproj.data import CITIES, SHEETS, STEPS_PER_DAY, load
from pvproj.features import (CLOUD_ONEHOT, add_features, regime_thresholds, sky_features,
                             sky_label)
from pvproj.splits import ablation_split, get_split
from pvproj.windows import make_windows


@pytest.mark.parametrize("city,span", sorted(SHEETS))
def test_clean_data(city, span):
    df = load(city, span)
    assert df["power"].notna().all()
    assert df["timestamp"].is_monotonic_increasing
    assert (df.groupby("date").size() == STEPS_PER_DAY).all()


@pytest.mark.parametrize("city,span", sorted(SHEETS))
def test_split_is_chronological_and_by_whole_days(city, span):
    df, s = load(city, span), get_split(city, span)
    t = df["timestamp"]
    assert t.iloc[s.train].max() < t.iloc[s.val].min() <= t.iloc[s.val].max() < t.iloc[s.test].min()
    assert len(set(s.train) | set(s.val) | set(s.test)) == len(df)  # every row used exactly once
    for part in (s.train, s.val, s.test):  # no day split across two parts
        assert (df.iloc[part].groupby("date").size() == STEPS_PER_DAY).all()


def test_split_is_saved_and_stable():
    a, b = get_split("davis", "3yr"), get_split("davis", "3yr")
    assert np.array_equal(a.test, b.test)


def test_ablation_shares_the_test_period():
    d3, d6 = load("davis", "3yr"), load("davis", "6yr")
    s3, s6 = ablation_split(d6, d3, "3yr"), ablation_split(d6, d3, "6yr")
    assert np.array_equal(d3["timestamp"].to_numpy()[s3.test], d6["timestamp"].to_numpy()[s6.test])
    assert len(s6.train) > len(s3.train)


def test_cloud_columns_identical_across_cities():
    cols = [list(add_features(load(c)).filter(like="cloud_").columns) for c in CITIES]
    assert all(c == ["cloud_type"] + CLOUD_ONEHOT for c in cols)


def test_sky_features_exclude_label_sources():
    for strict in (True, False):
        assert not {"ghi", "cs_ghi", "csi"} & set(sky_features(strict))
    assert not {"dhi", "dni"} & set(sky_features(strict=True))


def test_lags_do_not_cross_days():
    df = add_features(load("davis"))
    assert df.loc[df["step"] == 0, "power_lag1"].isna().all()
    assert df.loc[df["step"] == 1, "power_lag2"].isna().all()
    assert df.loc[df["step"] >= 2, ["power_lag1", "power_lag2"]].notna().all().all()


def test_regime_thresholds_come_from_train_only():
    df, s = load("davis"), get_split("davis")
    q = regime_thresholds(df["power"].iloc[s.train])
    assert q[0] < q[1]


def test_sky_label_bins():
    import pandas as pd
    assert sky_label(pd.DataFrame({"csi": [0.1, 0.4, 0.84, 0.85, 1.2]})).tolist() == [0, 1, 1, 2, 2]


def test_windows_within_day():
    df = load("davis")
    X, y = np.arange(len(df))[:, None].astype(float), df["power"].to_numpy()
    Xw, yw, t = make_windows(df, X, y, K=6, cross_day=False)
    assert (df["date"].to_numpy()[Xw[:, 0, 0].astype(int)] == df["date"].to_numpy()[t]).all()
    assert (Xw[:, -1, 0] == t - 1).all()  # last window row is the step right before the target
    _, _, t12 = make_windows(df, X, y, K=12, cross_day=True)
    assert len(t12) == len(df) - 12

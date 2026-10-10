"""Chronological train / validation / test splits, saved to disk so every method uses the same rows.

Rules:
- Split by whole days, never in the middle of a day.
- Test always comes after train (no shuffling: this is a time series).
- Validation is the last part of the training period. Use it to tune hyperparameters and for
  early stopping; touch the test set only for the final numbers.
"""
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import ROOT, load

SPLIT_DIR = ROOT / "splits"


@dataclass
class Split:
    train: np.ndarray  # row positions into the DataFrame returned by data.load()
    val: np.ndarray
    test: np.ndarray

    def to_json(self) -> dict:
        return {k: getattr(self, k).tolist() for k in ("train", "val", "test")}


def chronological_split(df: pd.DataFrame, test_frac: float = 0.2, val_frac: float = 0.1) -> Split:
    """First (1 - test_frac) of the days -> train + val; last test_frac of the days -> test.
    val_frac is a fraction of the training days, taken from their end."""
    days = np.sort(df["date"].unique())
    n_test = int(round(len(days) * test_frac))
    trainval_days, test_days = days[:-n_test], days[-n_test:]
    n_val = int(round(len(trainval_days) * val_frac))
    train_days, val_days = trainval_days[:-n_val], trainval_days[-n_val:]
    pos = lambda d: np.flatnonzero(df["date"].isin(d).to_numpy())
    return Split(pos(train_days), pos(val_days), pos(test_days))


def ablation_split(df6: pd.DataFrame, df3: pd.DataFrame, use: str, test_frac: float = 0.2,
                   val_frac: float = 0.1) -> Split:
    """3-year vs 6-year ablation with ONE shared test period: the last test_frac of the 3-year
    sheet's days. The 3-year model trains on 2014 up to that period; the 6-year model trains on
    2011 up to the same point. Splitting each sheet 80/20 on its own would give the two models
    different test sets, so their errors couldn't be compared."""
    test_start = chronological_split(df3, test_frac, 0).test.min()
    cutoff = df3["date"].iloc[test_start]
    df = df6 if use == "6yr" else df3
    days = np.sort(df["date"].unique())
    trainval_days, test_days = days[days < cutoff], days[days >= cutoff]
    n_val = int(round(len(trainval_days) * val_frac))
    pos = lambda d: np.flatnonzero(df["date"].isin(d).to_numpy())
    return Split(pos(trainval_days[:-n_val]), pos(trainval_days[-n_val:]), pos(test_days))


def get_split(city: str, span: str = "3yr") -> Split:
    """The standard same-city split, saved to splits/<city>_<span>.json on first use and read
    back afterwards, so the indices stay identical across methods and runs."""
    path = SPLIT_DIR / f"{city}_{span}.json"
    if path.exists():
        d = json.loads(path.read_text())
        return Split(*(np.array(d[k]) for k in ("train", "val", "test")))
    split = chronological_split(load(city, span))
    SPLIT_DIR.mkdir(exist_ok=True)
    path.write_text(json.dumps(split.to_json()))
    return split

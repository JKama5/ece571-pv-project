"""Sliding windows for sequence models (LSTM / GRU / TCN / Transformer).

A window holds the K most recent rows and the target is the NEXT row's power.

The catch: a day has only 11 rows (10:00-15:00), so the spec's K = 12 cannot fit inside one day.
A 12-step window always spans the 19-hour overnight gap, and its "previous steps" include
yesterday afternoon. Two options:
- cross_day=False: keep only windows that lie entirely within one day (needs K <= 10). Each day
  then yields 11 - K samples, and the 10:00 reading can never be a target.
- cross_day=True: allow windows over the gap. Add a "new day" indicator feature so the model
  can learn the gap is there.
Compare the two in the report: it's a real design decision, not a detail.
"""
import numpy as np
import pandas as pd


def make_windows(df: pd.DataFrame, X: np.ndarray, y: np.ndarray, K: int, cross_day: bool,
                 rows: np.ndarray | None = None):
    """X: (n_rows, n_features) already scaled. y: (n_rows,). rows: only make targets at these row
    positions (e.g. the test split). The window may reach back before rows (into training data),
    which is fine because those are past observations, not future ones.

    Returns Xw (n, K, n_features), yw (n,), target_rows (n,)."""
    dates = df["date"].to_numpy()
    targets = np.arange(K, len(df)) if rows is None else rows[rows >= K]
    if not cross_day:
        same_day = dates[targets - K] == dates[targets]  # window start and target on the same day
        targets = targets[same_day]
    idx = targets[:, None] - np.arange(K, 0, -1)[None, :]  # rows t-K .. t-1 for each target t
    return X[idx], y[targets], targets

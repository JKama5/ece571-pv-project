"""Append every run's metrics to results/results.csv (a required deliverable) and summarize them.

One row per (problem, setup, method, seed) run. Re-running the same run appends a new row;
summarize() keeps only the latest row for each key.
"""
import json
import subprocess
from datetime import datetime

import pandas as pd

from .data import ROOT

RESULTS_CSV = ROOT / "results" / "results.csv"
KEY = ["problem", "setup", "method", "seed"]


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "none"


def log_result(problem: str, setup: str, method: str, seed: int, metrics: dict, **params) -> None:
    """Example: log_result("p2", "same_city/davis_3yr", "ridge", 0, {"rmse": ...}, alpha=1.0)"""
    row = {"problem": problem, "setup": setup, "method": method, "seed": seed,
           "time": datetime.now().isoformat(timespec="seconds"), "commit": _git_commit()}
    for k, v in metrics.items():  # lists (confusion matrices) are stored as JSON text
        row[k] = json.dumps(v) if isinstance(v, (list, dict)) else v
    row["params"] = json.dumps(params, default=str)
    RESULTS_CSV.parent.mkdir(exist_ok=True)
    new = pd.DataFrame([row])
    if RESULTS_CSV.exists():
        new = pd.concat([pd.read_csv(RESULTS_CSV), new], ignore_index=True)
    new.to_csv(RESULTS_CSV, index=False)


def summarize(problem: str | None = None, metrics=("rmse", "mae", "nrmse")) -> pd.DataFrame:
    """mean +/- std over seeds for each (problem, setup, method), latest run per seed."""
    df = pd.read_csv(RESULTS_CSV)
    if problem:
        df = df[df["problem"] == problem]
    df = df.sort_values("time").drop_duplicates(KEY, keep="last")
    metrics = [m for m in metrics if m in df.columns]
    g = df.groupby(["problem", "setup", "method"])[metrics]
    out = g.mean().round(4).astype(str) + " ± " + g.std(ddof=0).round(4).astype(str)
    out["n_seeds"] = g.size()
    return out.reset_index()

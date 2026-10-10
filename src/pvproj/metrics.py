"""Metrics from section 5 of the project spec."""
import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score


def rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


def mae(y, yhat) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))))


def nrmse(y, yhat) -> float:
    """RMSE divided by the range of the true values, so cities with different array sizes
    (72 kW to 263 kW peak) are comparable. The spec doesn't fix a normalizer; this choice
    (range of the evaluation set) is stated in the README and must be stated in the report."""
    y = np.asarray(y)
    return rmse(y, yhat) / float(y.max() - y.min())


def regression_report(y, yhat) -> dict:
    return {"rmse": rmse(y, yhat), "mae": mae(y, yhat), "nrmse": nrmse(y, yhat)}


def classification_report(y, yhat, labels=None) -> dict:
    return {
        "balanced_acc": float(balanced_accuracy_score(y, yhat)),
        "macro_f1": float(f1_score(y, yhat, average="macro", labels=labels, zero_division=0)),
        "accuracy": float(np.mean(np.asarray(y) == np.asarray(yhat))),
        "confusion": confusion_matrix(y, yhat, labels=labels).tolist(),
    }

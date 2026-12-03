# PV power prediction (ECE 571 final project)

Five learning problems on the NSRDB solar irradiance + PV output data:
classification, regression, dimension reduction, semi-supervised and transfer learning.
Due 11:59 pm Wednesday 12/09/2026.

## Setup

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -e .
.venv/bin/python -m pytest          # checks data, splits and leakage rules
```

The raw workbook is `data/raw/pv_data.xlsx`. It's converted to `data/processed/*.parquet` on first use.

### GPU setup (Windows laptop, NVIDIA MX550)

The deep models must be run on a GPU. On Windows, PyPI's `torch` is CPU-only, so install from PyTorch's
CUDA index (copy the `cuXXX` part from pytorch.org → Get Started → Windows / Pip / CUDA):

```powershell
uv venv --python 3.11 .venv
uv pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cuXXX --extra-index-url https://pypi.org/simple
uv pip install -e .
.venv\Scripts\python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The last line should print `True NVIDIA GeForce MX550`. Update the NVIDIA driver first, and keep the laptop
plugged in while training. Scripts pick the device with `"cuda" if torch.cuda.is_available() else "cpu"`,
so the same code runs on CPU and GPU.

## Layout

| Path | What |
|---|---|
| `src/pvproj/data.py` | Load and clean each sheet: `load("davis", "6yr")` |
| `src/pvproj/features.py` | Engineered features, the two Problem 1 labels, named feature sets |
| `src/pvproj/splits.py` | Chronological splits, saved in `splits/*.json`; the 3yr-vs-6yr ablation split |
| `src/pvproj/windows.py` | Sliding windows for sequence models |
| `src/pvproj/metrics.py` | RMSE, MAE, nRMSE, balanced accuracy, macro-F1, confusion matrix |
| `src/pvproj/results.py` | `log_result(...)` appends to `results/results.csv`; `summarize()` gives mean ± std |
| `src/pvproj/seeds.py` | `SEEDS = [0, 1, 2]` and `set_seed()` |
| `scripts/` | One script per experiment, e.g. `p2_baselines.py` |
| `results/` | `results.csv` (all metrics) and `figures/` |

## Protocol decisions (state these in the report)

- **Splits:** by whole days, chronological: first 80% of days train + validation (validation = last 10% of
  those), last 20% test. Indices are saved in `splits/` and reused by every method.
- **3yr vs 6yr ablation:** each 3-year sheet is exactly the last 3 years of the 6-year sheet. Both models are
  tested on the same period (the last 20% of the 3-year days); only the training history differs.
- **Missing values:** Amherst is missing 4 power readings (2020-07-06, 10:00-11:30). They are filled within
  the day and flagged `power_imputed`; flagged rows are never used as test targets.
- **Lags and windows:** each day has only 11 readings (10:00-15:00). Lag features never cross the overnight
  gap, so lags at 10:00 are missing. The spec's K = 12 window can't fit in one day; see `windows.py`.
- **Sky labels:** k = GHI / clear-sky GHI; overcast < 0.4 <= partly cloudy < 0.85 <= clear. GHI,
  clear-sky GHI and k are never features for this task. `sky_features(strict=True)` also drops DHI and DNI,
  since GHI ≈ DNI·cos(zenith) + DHI rebuilds the label from them.
- **Regime labels:** Low / Medium / High terciles of power, with cut points computed on each city's training rows.
- **nRMSE** = RMSE / (max − min of the true values in the evaluation set).
- **Seeds:** 0, 1, 2; results reported as mean ± std.

## AI assistance

This project was set up with help from Claude (Anthropic) under the course's AI policy.
Describe in the report what it was used for.

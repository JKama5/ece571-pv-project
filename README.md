# PV power prediction (ECE 571 final project)

Five learning problems on the NSRDB solar irradiance + PV output data:
classification, regression, dimension reduction, semi-supervised and transfer learning.
ECE 571 final project (Jack Kamataris), due 11:59 pm Wednesday 12/09/2026.

- **Video presentation:** https://www.youtube.com/watch?v=6Mch96zK8c8 (also in [`video/`](video/))
- **Report:** [`report/ECE571_Final_Report_Kamataris.pdf`](report/ECE571_Final_Report_Kamataris.pdf)
- **Slides:** [`presentation/ECE571_Final_Presentation_Kamataris.pptx`](presentation/ECE571_Final_Presentation_Kamataris.pptx)

## What's in this repository

| Path | What |
|---|---|
| `video/` | Link to the video presentation |
| `report/` | The final report (PDF) |
| `presentation/` | The slides used in the video (PowerPoint) |
| `data/raw/pv_data.xlsx` | The dataset (9 sheets: 5 cities, 3-year and 6-year spans) |
| `src/pvproj/` | Shared code: loading, features, splits, metrics, models, results log |
| `scripts/` | One script per experiment, plus `run_all.py` to reproduce everything |
| `splits/` | The exact train / validation / test row indices every method used |
| `results/results.csv` | Every run's metrics (all problems, all seeds); `results/figures/` has every figure |

## Setup

Python 3.11. An NVIDIA GPU is optional: every script picks `"cuda" if torch.cuda.is_available() else "cpu"`,
so the same code runs on either (the deep models just train slower on CPU).

**Windows (PowerShell):**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
# NVIDIA GPU: PyPI's torch is CPU-only on Windows, so use PyTorch's CUDA index (cu130 needs a recent driver;
# pick the cuXXX matching your driver on pytorch.org -> Get Started). No GPU: drop the two --index-url options.
.venv\Scripts\python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt     # Linux: PyPI's torch already includes CUDA. macOS: CPU only; XGBoost needs `brew install libomp`
pip install -e .
```

The raw workbook is converted to `data/processed/*.parquet` the first time it's loaded (about a minute).

## Reproducing everything

```bash
python scripts/run_all.py --quick   # tests + data overview + baselines + summary: checks the setup in ~5 minutes
python scripts/run_all.py           # every experiment and figure, in order (~1.5 hours on a laptop GPU)
python scripts/run_all.py --from p3 # resume from a step after an interruption
```

`run_all.py` runs the scripts one at a time, sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` so PyTorch is
deterministic on CUDA, and stops at the first error.

**What to expect:**

- New runs are **appended** to `results/results.csv`, which already holds the runs behind the report.
  Summaries keep the latest run for each (problem, setup, method, seed), so a full re-run replaces them.
- With seeds 0, 1, 2 the results reproduce exactly on the same hardware and library versions (the original
  runs used Windows 11, torch 2.14.1+cu130, an NVIDIA MX550). On a different GPU, on CPU, or with other
  versions, the neural-network and XGBoost numbers can differ in the last digits; the rankings and conclusions
  in the report don't depend on that.
- Ridge, k-NN, logistic regression and naive Bayes have no randomness, so they match exactly anywhere.

## Running each problem

Activate the environment first (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` elsewhere).
On Windows with CUDA, set `CUBLAS_WORKSPACE_CONFIG=:4096:8` (PowerShell: `$env:CUBLAS_WORKSPACE_CONFIG=":4096:8"`)
so PyTorch runs deterministically. Every script appends its metrics to `results/results.csv`, writes its own
summary CSVs to `results/` and figures to `results/figures/`. **Run one script at a time**: they all append to
the same `results.csv`.

| Problem | Command | What it does | Time on an MX550 |
|---|---|---|---|
| Data | `python scripts/data_overview.py` | Dataset summary table + 7 data figures | < 1 min |
| 2 | `python scripts/p2_baselines.py <city>` | Persistence and ridge baselines | < 1 min |
| 2 | `python scripts/p2_xgboost.py <city>` | XGBoost, tuned on validation, with and without lags | ~1 min |
| 2 | `python scripts/p2_mlp.py <city>` | MLP (PyTorch, GPU) | ~2 min |
| 2 | `python scripts/p2_rf_knn.py <city>` | Random forest and k-NN | ~2 min |
| 2 | `python scripts/p2_sequence.py <city>` | LSTM / GRU / XGBoost on K-step windows, forecast and nowcast | ~5 min |
| 2 | `python scripts/p2_cross_city.py` | Zero-shot Davis 6yr -> Huron, Santa Barbara, La Jolla, Amherst | ~3 min |
| 2 | `python scripts/p2_ablation.py` | 3yr vs 6yr, history curve, cloud-type label shift | ~5 min |
| 2 | `python scripts/p2_case_snow.py` | Snow case study (needs `p2_xgboost.py amherst` first) | < 1 min |
| 2 | `python scripts/p2_summary.py` | Rebuilds the Problem 2 comparison table and figures | < 1 min |
| 1 | `python scripts/p1_classification.py <city>` | 7 classifiers x sky and regime labels, confusion matrices | ~5 min |
| 3 | `python scripts/p3_dimension_reduction.py <city>` | PCA, kernel PCA, autoencoder at d = 2/5/10; reduced vs raw | ~10 min |
| 3 | `python scripts/p3_figures.py <city>` | Problem 3 figures + t-SNE / UMAP maps (after the line above) | ~2 min |
| 5 | `python scripts/p5_transfer.py` | Davis 6yr -> 4 targets with k = 10-1000 labels: zero-shot, few-shot, recalibration, fine-tuning, pooling | ~10 min |
| 4 | `python scripts/p4_semi_supervised.py <city>` | 5-100% labels: self-training, label propagation, co-training, AE pretraining | ~7 min |

`<city>` is `davis` or `amherst` (the spec's same-city cities); an optional second argument picks the
sheet span (`3yr` default, `6yr`).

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

## Protocol decisions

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
The report's AI-assistance section describes what it was used for.

# Progress log

Read this at the start of a session, and update it before ending one.

_Last updated: 2026-12-03_

## Done
- **Foundation** (commit `64bf375`): data loading and cleaning, features and labels, chronological splits
  in `splits/`, sliding windows, metrics, results log (`results/results.csv`), seeds, 26 passing tests.
- **Problem 2 baselines** (`scripts/p2_baselines.py`), RMSE on the same-city test split:

  | City | Ridge | Persistence |
  |---|---|---|
  | Davis | 13.07 | 14.81 |
  | Amherst | 21.34 | 19.04 |

  Davis validation RMSE (about 23.6) is much worse than its test RMSE, probably because the validation and
  test periods fall in different seasons. Worth mentioning in the report.
- **This laptop set up** (2026-12-03): `.venv` via pip (no uv), torch 2.14.1+cu130 sees the MX550, 26 tests pass.
- **Data overview** (`scripts/data_overview.py`): `results/data_summary.csv` + 7 `data_*.png` figures.
  Amherst is 26% overcast vs 6-9% elsewhere; albedo correlates +0.73 with power in Davis but -0.38 in Amherst (snow).
- **Problem 2 XGBoost** (`scripts/p2_xgboost.py`, tuned on validation, GPU): test RMSE mean over 3 seeds

  | City | XGBoost nolag | XGBoost lag |
  |---|---|---|
  | Davis | 11.98 ± 0.14 | 9.82 ± 0.12 |
  | Amherst | 20.08 ± 0.05 | 15.70 ± 0.03 |

  `scripts/p2_summary.py` rebuilds `results/p2_summary.csv` and `p2_compare*.png` from results.csv.
- **Problem 2 MLP** (`scripts/p2_mlp.py`, PyTorch on the MX550, ~2-6 s per run; the template for later
  PyTorch scripts): test RMSE Davis nolag 12.22 ± 0.26, lag **9.58 ± 0.07** (best in Davis);
  Amherst nolag 20.23 ± 0.19, lag 15.96 ± 0.11 (XGBoost lag 15.70 still best). Run with
  `CUBLAS_WORKSPACE_CONFIG=:4096:8` set to silence the determinism warning.
- **Snow case study** (`scripts/p2_case_snow.py`): Amherst 2020-10-31 clear sky but 0 kW until noon
  (albedo 0.87). Candidate for the video's "most interesting finding".
- **Writeup doc** for the report and video: https://claude.ai/artifact/Bp7YJNJs7LyZsxEAQFpCGy
  (report structure, data, protocol, Problem 2, figures index, slide plan, AI disclosure). Add each new
  result and figure there as it is made.

## Compute
- The professor said the models must run on a GPU.
- Jack's Dell Inspiron 2-in-1 has an NVIDIA MX550 (2 GB). That's plenty: the planned models have
  roughly 6k–85k parameters, and a full city of data is about 2 MB. Setup steps are in `README.md`,
  "GPU setup".
- Jack requested a WPI Turing HPC account on 2026-12-03 and is waiting on it. Turing uses SLURM
  (`ssh <user>@turing.wpi.edu`, needs the WPI network or the GlobalProtect VPN; `--gres=gpu:1`; the
  `academic` partition has A30s; `--account` is the course or professor's account, not the username). Docs:
  https://docs.turing.wpi.edu/.

## Next up (Problem 2: regression)
1. ~~XGBoost~~ done; Jack still to go through `p2_xgboost.py` line by line.
2. ~~MLP~~ done; Jack still to go through `p2_mlp.py` line by line.
3. Cross-city zero-shot: train on one city, test on another.
4. An LSTM using `make_windows`. The spec's K=12 is longer than one day (11 readings), so either use
   `cross_day=True` or K ≤ 11, and state the choice.
5. Then Problems 1 (classification), 3 (dimension reduction), 4 (semi-supervised learning) and 5 (transfer
   from Davis 6yr to Amherst).

The deadline is close (12/09), so the plan is one solid classical model and one deep model per problem
before any extra sweeps. Leave time for the report.

## Open questions
- **Ask the professor:** does a laptop GPU (MX550) satisfy the GPU requirement, or must it be Turing?
- **Ask the professor:** which paper does the spec mean by "comparison to the paper's findings"?
- **Report:** needs a paragraph disclosing AI use.

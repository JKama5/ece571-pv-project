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
1. XGBoost on the same-city split, built with Jack line by line from the `p2_baselines.py` pattern.
2. An MLP: the first PyTorch script, which sets the CPU/GPU device pattern.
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

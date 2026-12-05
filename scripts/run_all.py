"""Reproduce every result and figure in the report, one script at a time.

Run from the repository root, with the environment active:
    python scripts/run_all.py            # everything (about 1.5 hours on a laptop GPU)
    python scripts/run_all.py --quick    # tests + the fast scripts only, to check the setup (~5 min)
    python scripts/run_all.py --from p3  # resume from the first step whose name contains "p3"

Scripts run sequentially because they all append to results/results.csv; running two at once can
drop rows. Each step's output is shown as it runs; the first failure stops the run.
"""
import os
import subprocess
import sys
import time

STEPS = [  # (name, command, quick?)
    ("tests", ["-m", "pytest", "-q"], True),
    ("data overview", ["scripts/data_overview.py"], True),
    ("p2 baselines davis", ["scripts/p2_baselines.py", "davis"], True),
    ("p2 baselines amherst", ["scripts/p2_baselines.py", "amherst"], True),
    ("p2 xgboost davis", ["scripts/p2_xgboost.py", "davis"], False),
    ("p2 xgboost amherst", ["scripts/p2_xgboost.py", "amherst"], False),
    ("p2 mlp davis", ["scripts/p2_mlp.py", "davis"], False),
    ("p2 mlp amherst", ["scripts/p2_mlp.py", "amherst"], False),
    ("p2 rf/knn davis", ["scripts/p2_rf_knn.py", "davis"], False),
    ("p2 rf/knn amherst", ["scripts/p2_rf_knn.py", "amherst"], False),
    ("p2 sequence davis", ["scripts/p2_sequence.py", "davis"], False),
    ("p2 sequence amherst", ["scripts/p2_sequence.py", "amherst"], False),
    ("p2 cross-city", ["scripts/p2_cross_city.py"], False),
    ("p2 ablation", ["scripts/p2_ablation.py"], False),
    ("p2 snow case (needs p2 xgboost amherst)", ["scripts/p2_case_snow.py"], False),
    ("p2 summary", ["scripts/p2_summary.py"], True),
    ("p1 classification davis", ["scripts/p1_classification.py", "davis"], False),
    ("p1 classification amherst", ["scripts/p1_classification.py", "amherst"], False),
    ("p3 dimension reduction davis", ["scripts/p3_dimension_reduction.py", "davis"], False),
    ("p3 dimension reduction amherst", ["scripts/p3_dimension_reduction.py", "amherst"], False),
    ("p3 figures davis", ["scripts/p3_figures.py", "davis"], False),
    ("p3 figures amherst", ["scripts/p3_figures.py", "amherst"], False),
    ("p4 semi-supervised davis", ["scripts/p4_semi_supervised.py", "davis"], False),
    ("p4 semi-supervised amherst", ["scripts/p4_semi_supervised.py", "amherst"], False),
    ("p5 transfer", ["scripts/p5_transfer.py"], False),
]

quick = "--quick" in sys.argv
start_from = sys.argv[sys.argv.index("--from") + 1] if "--from" in sys.argv else None
env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONUNBUFFERED="1")  # deterministic CUDA matmuls

started = start_from is None
t_all = time.time()
for name, cmd, is_quick in STEPS:
    started = started or start_from in name
    if not started or (quick and not is_quick):
        continue
    print(f"\n=== {name} ===", flush=True)
    t0 = time.time()
    if subprocess.run([sys.executable, *cmd], env=env).returncode != 0:
        sys.exit(f"\nFAILED at step: {name}. Fix the error above, then resume with:  python scripts/run_all.py --from \"{name}\"")
    print(f"--- {name}: {time.time() - t0:.0f} s", flush=True)
print(f"\nAll done in {(time.time() - t_all) / 60:.1f} min. Results: results/results.csv; figures: results/figures/")

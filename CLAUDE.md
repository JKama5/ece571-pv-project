# ECE 571 final project: PV power prediction

The assignment is in `docs/final_project.txt` (due 11:59 pm Wednesday 12/09/2026). Setup, layout and
protocol decisions are in `README.md`.

**Start of every session: read `PROGRESS.md` (what's done, what's next, open questions) and update it before
the session ends.**

## Working with Jack
- AI use is allowed, but Jack must understand every line. Build each new kind of model with him step by
  step, explaining each line; once a pattern exists, he writes the next scripts using it.
- Commits credit Jack only: plain messages, **no `Co-Authored-By: Claude` line**, author
  `JKama5 <77468396+JKama5@users.noreply.github.com>`.
- The course AI policy requires a paragraph in the report disclosing AI use.

## Code conventions
- One script per experiment in `scripts/`, modeled on `scripts/p2_baselines.py`: `get_split`, the named
  feature sets in `features.py`, `log_result` for every seed in `SEEDS`.
- Never tune on the test split; use validation. Never score against `power_imputed` rows.
- PyTorch code picks the device with `"cuda" if torch.cuda.is_available() else "cpu"`. The professor
  requires the deep models to run on a GPU (Jack's laptop has an NVIDIA MX550, 2 GB).
- Run `python -m pytest` after changing anything in `src/pvproj/`.

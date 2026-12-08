# CENG 463 – Take-Home Midterm

Hatice Akpınar (310201006) · İzmir Institute of Technology · December 2026

End-to-end machine-learning study on two UCI datasets:

- **Bank Marketing** (`bank-additional-full.csv`) – Questions 1, 2, 4 and 5 (binary classification, term-deposit subscription)
- **Automobile** (`imports-85.data`) – Question 3 (regression, car price)

The report is in `report/` (LaTeX source and compiled PDF).

## Repository layout

| Path | Content |
|---|---|
| `data/` | Raw datasets exactly as downloaded from the UCI Machine Learning Repository, with their documentation files |
| `src/common.py` | Shared seed (463), paths, Bank Marketing loader, cleaning rules, stratified 60/20/20 split and preprocessing pipeline |
| `src/run_all.py` | Re-executes all notebooks (Q1–Q5) from a fresh kernel and records run times |
| `src/env_info.py` | Writes the hardware/software summary to `results/environment.txt` |
| `notebooks/` | One notebook per question: `Q1_data_preparation_leakage`, `Q2_classification`, `Q3_regression`, `Q4_trees_ensembles`, `Q5_model_selection` |
| `results/tables/` | Every table used in the report (`.csv` and `.tex`) |
| `results/figures/` | Every figure used in the report (`.png`) |
| `results/frozen_q4.json`, `results/frozen_q5.json` | Frozen hyperparameters, thresholds and final selection (written before the test set was used) |
| `results/environment.txt`, `results/run_times.csv` | Computing environment and notebook run times |
| `report/` | LaTeX source (`main.tex`, figures) and compiled PDF |
| `requirements.txt` | Minimum package versions |
| `requirements-lock.txt` | Exact package versions used for all reported results |

## Reproducing the results

Python 3.12 was used. From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt # exact versions (or: pip install -r requirements.txt)

python src/env_info.py               # optional: record this machine's environment
python src/run_all.py                # runs Q1 -> Q5 in order (about 9 minutes on an Apple M3 Pro)
```

`run_all.py` executes every notebook top to bottom, saves it with its outputs and regenerates all files in `results/`. The notebooks can also be run interactively (e.g. in VS Code with the `.venv` kernel); they must be run in order Q1 → Q5 because Q5 reads `results/frozen_q4.json`.

## Protocol in brief

- Fixed row-wise cleaning before partitioning (12 exact duplicates removed, `duration` dropped as a post-outcome feature, `pdays = 999` set to missing).
- Stratified 60/20/20 split with seed 463: 24,705 training / 8,235 validation / 8,236 test rows.
- Every data-dependent transformation is fitted inside a scikit-learn `Pipeline`, on training folds only.
- Hyperparameters selected by 5-fold stratified CV on the training set (PR-AUC); decision thresholds selected on out-of-fold training predictions (Macro-F1).
- The test set was used once, at the end, to evaluate all frozen candidates; the freeze record (`results/frozen_q5.json`) is time-stamped before that evaluation and is not overwritten on re-runs.

## Notes on reproducibility

- All random operations use fixed seeds (463, and 464 for the inner CV of Q3 and the test-set bootstrap of Q5).
- Re-executing all notebooks from scratch with `src/run_all.py` reproduced every reported number exactly on the original machine.
- On other hardware or library versions, results of the random forest and k-NN may differ in the last decimal places because of floating-point and parallel computation order.
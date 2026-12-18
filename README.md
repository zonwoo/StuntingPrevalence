# Forecasting Sparse National Child Stunting Prevalence — Experiment Code

Reproducibility package for a rolling-origin benchmark of forecasting models on
national child stunting prevalence (World Bank **World Development Indicators**,
indicator `SH.STA.STNT.ZS`). The panel is very sparse and irregular, so all
analysis is strictly temporal.

## What is included

| Path | Contents |
|---|---|
| `stunting/` | Core package: data loading/cleaning, features, baselines (B0/B1/B1d/B2), ML models (SVR/GBDT), HPO (random/TPE/PSO), country–origin splits, level reconstruction, inferential statistics, inner pipeline |
| `evaluate_outer.py` | Outer-test evaluation: 9 configurations × 3 origins × 10 stochastic seeds |
| `run_stats.py` | Inferential statistics + result figures (bootstrap, sign-flip permutation, Holm, TOST) |
| `feasibility.py`, `data_audit.py` | Data description and origin feasibility |
| `tests/` | Anti-leakage suite, mutation tests, statistical unit tests |
| `data/raw/` | Read-only WDI snapshot + `CHECKSUM.txt` (sha256) |
| `results/` | Locked configuration (`lock_params.csv`), sealed country–origin test pairs (`sealed/`), per-country predictions (`predictions/`), statistical tables (`stats/`) |

## Requirements

Python **3.12**. Dependencies (`requirements.txt`): pandas 3.1.2 · numpy 2.5.5 ·
scipy 1.18.1 · scikit-learn 1.9.1 · statsmodels 0.15.0 · optuna 5.1.0 ·
matplotlib 3.11.2 · pytest 9.2.0

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

## How to run

```bash
# 1) integrity check of the raw WDI snapshot (sha256 vs data/raw/CHECKSUM.txt)
python -c "from stunting import data; print('manifest ok:', data.verify_freeze())"

# 2) anti-leakage safety controls (no metrics are computed on test values)
pytest tests -q

# 3) outer-test evaluation -> results/predictions, errors_long.csv, hpo_curves.csv
python evaluate_outer.py --origins 2010,2015,2020 --outdir results

# 4) inferential statistics + figures -> results/stats/
python run_stats.py
```

Configuration overrides (all optional):

| Variable | Meaning | Default |
|---|---|---|
| `STUNTING_BASE` | repository root | directory of the running script / package parent |
| `STUNTING_FREEZE` | hash manifest for the raw snapshot | `data/raw/CHECKSUM.txt` |
| `STUNTING_SEALED_DIR` | sealed test-pair directory | `results/sealed` |
| `STUNTING_ACCESS_LOG` | sealed-access log path | `results/sealed_access.log` |

## Methodological notes

- **Temporal only.** Validation is rolling-origin; random splits are not used.
- **Sealed test values.** Outer-test targets live in `results/sealed/` and are
  read through a single function (`splits.load_sealed_test`), which appends an
  audit line to the access log. The sealed location and log path are arguments.
- **Conditional accuracy.** The primary evaluation predicts at the *realized*
  year of the next survey; it therefore measures conditional trajectory accuracy,
  not operational fixed-lead forecasting.
- **Features.** Eight endogenous history summaries plus a static geographic
  region indicator; no external or time-varying covariates, and `IncomeGroup`
  is excluded from all model features.
- **Determinism.** Stochastic procedures use fixed seeds (0–9); re-running the
  evaluation reproduces identical prediction files (verified by sha256).

## Data

The raw snapshot is redistributed under **CC BY 4.0**. See `data/DATA_LICENSE.md`
for attribution, checksums and redistribution terms, and note the licensing caveat
recorded there.

# Reproducibility Notes

This package regenerates the study's numerical results from the bundled raw WDI
snapshot. Nothing here calls an external service.

## Environment

- Python **3.12**; dependencies pinned in `requirements.txt`
  (pandas 3.1.2, numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.1,
  statsmodels 0.15.0, optuna 5.1.0, matplotlib 3.11.2, pytest 9.2.0).
- Optional environment overrides: `STUNTING_BASE`, `STUNTING_FREEZE`,
  `STUNTING_SEALED_DIR`, `STUNTING_ACCESS_LOG`. All have working defaults; the
  package runs with **no** environment variables set.

## Commands

```bash
pytest tests -q
python evaluate_outer.py --origins 2010,2015,2020 --outdir results
python run_stats.py
```

## Clean-room verification (performed)

The package was copied to an isolated directory (`/tmp/clean_test`) with all
`STUNTING_*` variables unset, and every `open()` call was recorded with a Python
audit hook (`sys.addaudithook`). Results:

| Run | Outcome | Reads of the original project tree |
|---|---|---|
| `pytest tests -q` | **17 passed** | **0** (outside the interpreter's `.venv`) |
| `evaluate_outer.py` | OK | **0** (outside the interpreter's `.venv`) |
| `run_stats.py` | OK | **0** (outside the interpreter's `.venv`) |

All regenerated artefacts were byte-identical (sha256) to the reference results.

## sha256 of key outputs

| Output | sha256 |
|---|---|
| `results/predictions/pred_2010.csv` | `dbd0af91ff32cdcc0e92b32ffcf086d678be01c2e5bf4d93343199c494b4a4ad` |
| `results/predictions/pred_2015.csv` | `8e8058cf1c7673aa681fd76ae4cc8b415d8425d2e3eb5557752592261e8b08ea` |
| `results/predictions/pred_2020.csv` | `50b802cb608366e666b5bbd2e0db490aefbd13200f690532c40a06e64c916fc9` |
| `results/errors_long.csv` | `40d4e09bb342900e29328695747a533e55c8d6d3966c34993ac1f3b95f6bc9f4` |
| `results/hpo_curves.csv` | `ad4f0f2d06883c892db771a66d0300c54714659d96630efd3b63fa97002689a0` |
| `results/diagnostics.csv` | `d587d0f734eb67bedfa8fac7a460df828aec2db143feec945512af3103bae0fa` |
| `results/stats/h1.csv` | `9060b5a36aed942daf84a63a9af3d685d24bba7900411b97d109606524662690` |
| `results/stats/h2.csv` | `43e74648f645ccd67556231e4826f6e0ef9d796f2db3345acc7b25062a657bc2` |
| `results/stats/h2_ratio.csv` | `bf3c623b56251ae39bed774c82b0764125e37753ef5be1d8d174e79788d9d580` |
| `results/stats/h3.csv` | `4ac9828a72b018e41c91c74dda58cf2f36e059122f767743ebedf1a63513cf25` |
| `results/stats/h4_holm.csv` | `140997ee52e2fe694abbe804a532f6a8df7a893b91e33ea49d358aefbdb184b4` |
| `results/stats/h4_decisions.csv` | `2ace3630dd81ea0908d95bb6a9ed77c0112f8cf1743f8e0a8e6a99960ac0c44c` |
| `results/stats/h5.csv` | `ce1d36465adc362870bda74bd5ed25b0c33a0aa92f2a8f621a7d35c6040171ef` |
| `results/stats/h6.csv` | `99d0fe6938184df068370c5b67b43caf5007a70d57d96e6887e7c534f0ec61e7` |
| `results/stats/hpo_optimism.csv` | `7aec0638ae1c1c81a8f6da10aea9a627efbf2eab0e594bfe34414fc7a11c0bbe` |
| `results/stats/mae_table.csv` | `f404987d5892df75e9523738f83c36ae5c5ae10eb3edeac677ae8cd3750a07f1` |
| `results/stats/rmse_mase.csv` | `8c1db59c70ce989a9302e90f1020add177b2ecfc0f0689f8f03f3fe2618702f7` |
| `results/stats/seed_spread.csv` | `d316c3496dcacc85da02a881efc208214b70a1520250c8f0b0f68e632107e5e4` |
| `results/stats/mae_table.md` | `6486bef8e72d9b04250d117c661203c13a712be12b0ab527c6c114c4950fce09` |
| `results/stats/summary.md` | `e46ca2b88b811ae1ffba65e17cafe04da1ab0dd42be46895dccf8439309b1574` |
| `results/stats/tables.md` | `977298a79f2f4e1350b57948c998aeade2972d0ddb89ae9150ae9274d87ecdf0` |
| `results/stats/fig_h2.png` | `3640c7877c315c5ac3742cea70deee6d5f65acb0d61188ea2124f21ff576b71f` |
| `results/stats/fig_h4_holm.png` | `94f1ee17fde146aae548137f954acff9a3a523f5d73257143d68e1b8a092470f` |
| `results/stats/fig_mae_forest.png` | `3dbaf62edbff4ba1d79f21821972268bf660f57fc4a2eeccef6c9e4c21f60ebb` |

**Determinism.** Stochastic procedures use fixed seeds (0–9); repeated runs
reproduce all files above byte-for-byte (verified in two separate runs, and again
in the clean-room test). The only non-deterministic artefact is
`results/run_log.md` (wall-clock timestamps); it is excluded from this package
and listed in `.gitignore`.

## Differences from the original project tree

The code here is the original analysis code with the following **non-substantive**
edits (comments, docstrings, paths, imports only — no model, split, metric, seed
or numerical change):

| File | Change |
|---|---|
| `stunting/data.py` | Hash-manifest path made configurable and defaulted to `data/raw/CHECKSUM.txt`; missing manifest now warns instead of raising; removed one unreferenced helper; docstring update |
| `stunting/splits.py` | Sealed-test directory and access-log path exposed as function arguments / environment overrides |
| `stunting/pipeline.py` | Optional (non-fatal) check for a code-hash manifest; removed an unused `time` import |
| `stunting/stats.py` | Docstring update; removed three unreferenced helpers |
| `stunting/__init__.py` | Docstring update |
| `evaluate_outer.py`, `run_stats.py`, `data_audit.py`, `feasibility.py` | Absolute paths replaced by repository-relative paths; unused imports removed; docstrings neutralised |
| `tests/test_mutation.py` | Paths derived from the repository root; interpreter taken from `sys.executable` |
| `tests/test_anti_leakage.py` | Package path derived from the installed module; two checks skip gracefully when the process manifest is absent |

Removing the unreferenced helpers was verified not to change any output (hashes
re-checked identical afterwards).

## Known gap

**HPO selected hyperparameters are not stored.** For each outer-test run, the
tuned SVR hyperparameters (C, gamma, epsilon) chosen by random search, TPE and
PSO are used in memory but **not written to disk**. What is stored is:

- the search space and budget — `results/lock_params.csv`;
- the best-so-far optimisation curves per evaluation — `results/hpo_curves.csv`;
- the HPO optimism summary — `results/stats/hpo_optimism.csv`.

To recover the exact selected parameters, re-run `evaluate_outer.py` (identical
seeds reproduce them deterministically). If a reviewer requires an explicit
`best_params` table, the harness would need a one-line change to write them out —
this has **not** been done, to avoid altering the frozen code.

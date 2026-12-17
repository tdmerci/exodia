# Exodia-Max: the submitted run

Summary of the submitted result: all 150 movies (`data/` + `test/`), 56,212,606 bond positions.
Reproduce it with

```bash
exodia --mode full --engine exodia-max --workers 16 --out-dir submission_exodia_max
```

Validator (`pipeline/validate.py`): `valid=True`, 0 errors, 0 warnings, 150/150 movies.

## What Exodia-Max adds to Exodia

1. **Bonds:** finer 9x3x3 second-pass quadrature and Bayes-risk decoding (`lambda = 1.5`). On
   `examples_bonds/` with `public/score.py`: 0.56681 / 0.46154 -> **0.56693 / 0.46148**
   (share exact / MAE). It changes 629,482 of the 56,212,606 bond frames (1.12%).
2. **Test regime ID:** hybrid HMM classifier with physics tie-breakers and a soft Sinkhorn balance
   (`eta = 0.5`): 97.3% (73/75) leave-one-movie-out accuracy on `data/`; 13 of the 15 test
   conditions get exactly 5 movies.
3. **Kinetics:** per-split majority + Stouffer-Z check of each condition's cutting activity
   (no condition IDs hard-coded). It corrects six cut-or-not calls: `data/88MJZE` and
   `test/IK2GWQ` (C12) set to no cutting; `data/H96AER`, `data/ZXGGYM`, `test/PK0NP6` (C04) and
   `test/D3AN1V` (C05) set to cutting.

## Files

| File | Content |
|---|---|
| `params_data.csv`, `params_test.csv` | submitted parameters per movie (`kon`, `koff`, `kdig`, `D_anchor`) |
| `test_regimes_diagnostic.csv` | predicted condition, N, phage, confidence and activity call per test movie |
| `build_summary.json` | run time, number of changed bond frames, and every parameter change against Exodia |

The 150 bond files are not stored in the repository (580 MB); the command above regenerates them.

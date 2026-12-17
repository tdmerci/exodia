# Exodia engine: full run on all 150 movies

First complete run of the Exodia engine on `data/` and `test/`, made on 16 Dec 2026 (18:22–18:50 CET)
on the ILSB student server (64 cores, 58 workers) from `main` at commit `00ebc4c`.

```bash
python -m pipeline.run --mode full --engine exodia --workers 58 --out-dir <out>
```

All settings were the defaults on `main`: `--tier auto`, `--prior-sd 0.12`, frozen per-phage prior,
Bayes decoding.

## Outcome

- Run time 1,646 s in total: 150 fits in 1,505 s, decoding in 113 s. The slowest single fit took
  about 25 minutes.
- Validator: `valid=True`, 0 errors, 0 warnings.
- Checked separately: every bond file has the same number of rows as its track file, all bond
  counts lie in 1..N, no missing or negative parameter values, movie IDs match the templates.
- The same engine on the six example movies reproduced the documented scores exactly
  (`logs/exodia_examples.out`): bonds 0.5668 exact / 0.4615 MAE; `kon` 0.0047, `koff` 0.0115,
  `kdig` 0.0059, `D_anchor` 0.0219.
- Per-phage prior: frozen values used (9NA 0.550, P22 0.770). This run's own `data/` fits would
  give 0.525 and 0.715.
- Tier used on `test/`: 3D for 60 movies, 2D for 15 (N = 18 and `dt = 0.2 s`).

## Files

| File | Content |
|---|---|
| `params_data.csv`, `params_test.csv` | submission parameter files (`kon`, `koff`, `kdig`, `D_anchor`) |
| `test_regimes_diagnostic.csv` | predicted condition, N, phage, confidence and activity call per test movie |
| `logs/` | full-run log and example-movie log with the `score.py` numbers |

The 150 bond files (580 MB, one per movie: `track_id, frame, bonds`) and per-movie pickle fit
caches (`cache/exodia/`) are kept off `main` so a clone stays small. The bond files are archived
on GitHub under the ref `refs/archive/exodia-full-run` (commit `84e3594`), which a normal clone
does not download. To get them:

```bash
git fetch origin refs/archive/exodia-full-run:refs/archive/exodia-full-run
git checkout refs/archive/exodia-full-run -- results/exodia_full_run/bonds
```

They can also be regenerated locally by running `exodia --mode full --engine exodia --out-dir <out>`
(or `--engine exodia-max` for the submitted Exodia-Max build).

## Relation to the submission

This run is the base Exodia engine. The submitted Exodia-Max build corrects six cut-or-not calls
and three test-movie condition assignments of this run; see
[../exodia_max_submission/](../exodia_max_submission/).

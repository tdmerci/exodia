# Big exploration plan: synthetic data, every ML approach, search heuristics

Goal: explore, for its own sake, how far learning-based and search-based methods can go on the
phage problem when training data is unlimited. Not required for the hackathon submission.

**Status, 17 Dec:** carried out on the ILSB server on 16 Dec (28,000 movies). Results are in
[results/server_exploration/README.md](../../results/server_exploration/README.md), and the sets were
reused by the Exodia-Max sweep ([ilsb_max_opt/README.md](../ilsb_max_opt/README.md)). The rest of
this file is the plan as written beforehand.

Status on 16 Dec: a 3,000-movie dataset (15 GB) exists on the laptop, made by
`build_templates.py` + `generate.py`. Nothing has been set up on the server yet.

## 1. What the server gives us

| Resource | Amount | Use |
|---|---|---|
| RTX 4090, 24 GB | 3 (nodes `bob`, `mp`, `gary`), 16 CPUs per job | all neural-network training, 3 runs in parallel |
| RTX A2000, 12 GB | 1 (login node) | small runs, debugging |
| CPU threads | 128 (`plankton`) + 256 (`karen`, 128 per job) + 64 (login node) | data generation, running the physics pipeline at scale, search heuristics |
| `felab` nodes | 12 × (8 CPUs per job + 1 GPU of unknown type) | extra search workers, if batch jobs work there |
| RAM | 500 GB or more per large node | whole dataset in memory |
| Disk | 4 TB shared scratch (`/studwork/work`), 3 TB local on each GPU node | data, features, checkpoints |

No job time limits. Open points: interactive jobs to the `cpu` and `cluster` nodes failed, so batch
submission there must be tested first; the scratch area appears to be cleaned at night.

## 2. Data (Phase 1)

Generation is cheap: 3,000 movies cost 23 CPU-minutes, so 20,000 movies is about 2.5 CPU-hours, a
few minutes of wall time on 128 cores. Disk and loading speed are the real limits, not compute.

| Set | Size | What it is | Purpose |
|---|---|---|---|
| `D1-adapted` | 20,000 movies, about 100 GB, about 8 billion labelled positions | each movie adapted from one of the 150 real movies (as in v1) | main training set |
| `D2-wide` | 5,000 movies, about 25 GB | parameters drawn from wide ranges, not tied to templates | tests whether models only work near the templates |
| `D3-stress` | 6 × 300 movies | targeted hard cases: fast frames (C10-like), N = 18, no cutting, weak cutting (LPS drop under 3%), very few tracks, high noise | per-case error analysis |
| `D4-mismatch` | 4 × 300 movies | simulator deliberately changed: other spread of per-phage rates, other mobility spread, extra wobble, landing rate that drifts | robustness when our simulator is wrong |
| `REAL-6` | the 6 labelled real movies | never used for training or tuning | final exam only |
| `REAL-150` | all real movies, no answers | never used for training | sanity checks (agreement with the HMM, consistency within a condition) |

Splits are by movie and fixed once: 80% train, 10% validation, 10% test. The test split is touched
only for final numbers. Search heuristics (section 5) get their own validation half so they cannot
overfit the half used for reporting.

Storage format: per-movie arrays packed into large shards sorted by track length, positions as
float32, bonds as int8. A small loader reads shards into RAM once per job.

## 3. Physics pipeline at scale (Phase 2, CPU nodes)

Run the existing HMM pipeline on every synthetic movie. This is the most useful single step,
because it turns "validated on 3 movies" into "validated on 20,000".

| Job | Cost estimate | Output |
|---|---|---|
| Rolling-window baseline on all sets | minutes | baseline scores |
| 1D HMM + fit on all 27,000 movies | about 75 CPU-hours (10 s per movie) | bond probabilities, fitted rates, scores |
| 3D HMM on the test split and stress sets | about 100 to 300 CPU-hours | the strongest physics reference |
| `kdig` step and cut-or-not test on all | about 100 CPU-hours | decision statistics for thousands of movies with known truth |

Direct pay-offs, independent of any ML:
- The true error rate of the cut-or-not decision, and the best threshold for it.
- Whether the HMM's bond score on synthetic movies matches what it gets on the real ones, which
  bears on the "too good to be true?" question.
- Per-position HMM outputs to feed into hybrid models (expected bond count and uncertainty,
  stored compactly: about 35 GB).

## 4. Learning approaches (Phase 3, GPUs)

Every model is scored with the same rules as `score.py` and compared with rolling window, 1D HMM
and 3D HMM on the same test movies.

### A. Bond count per frame (one track in, one number per frame out)

| # | Approach | Question it answers |
|---|---|---|
| A1 | Dilated 1D CNN (the earlier design, trained on 100× more data) | Was the earlier network just under-trained? |
| A2 | Bidirectional GRU / LSTM | Does long memory beat fixed windows? |
| A3 | Transformer encoder over the track | Does attention help on tracks of thousands of frames? |
| A4 | 1D U-Net (multi-scale) | Are multiple time scales the key? |
| A5 | Predict speed D(t) as a continuous value, then snap to the bond ladder | Is "regress then quantise" better than classifying? |
| A6 | Ordinal output and a loss matched to the score (exact match + absolute error) | How much does matching the metric give? |
| A7 | Network conditioned on movie context (frame time, N, phage, noise, fitted rates) | How much do the movie's parameters help? |
| A8 | Neural emissions + exact HMM transitions (learned "what a state looks like", physics for "how states change") | Can learning fix only the weak part of the HMM? |
| A9 | Hybrid: network corrects the HMM's probabilities | Is anything left after the HMM? |
| A10 | Size sweep: 0.2 M to 50 M parameters, 10⁷ to 10⁹ training positions | Where do data and model size stop helping? |

### B. Whole movie in, parameters out

| # | Approach | Question it answers |
|---|---|---|
| B1 | Hand-made summary statistics + boosted trees / ridge / small network | The earlier attempt, with 200× more movies |
| B2 | Deep Sets: encode each track, average, predict | Can a network learn its own summary statistics? |
| B3 | Set Transformer over tracks, with landing time as input | Does it find the slow decline that reveals cutting? |
| B4 | Cut-or-not classifier (from B1 to B3), with calibrated probabilities | Can it beat the physics test at the most expensive decision? |
| B5 | Neural posterior estimation (normalising flow): a full probability distribution over the rates | Honest uncertainty; which movies are unidentifiable? |
| B6 | Setup classifier: phage type, N, frame-rate-independent | Regime ID without hand-made features |
| B7 | Physics estimate + learned correction | Best of both? |

### C. One model for everything

A shared track encoder with two heads: bonds per frame, and (after pooling over tracks) rates,
cut-or-not, N and phage type. Tests whether the two tasks help each other.

### D. Classical ML baselines

Boosted trees (GPU), random forest, k-nearest neighbours, linear models, on summary features and
on HMM outputs. Cheap, and the honest yardstick for B and C.

## 5. Search heuristics (Phase 4, mostly CPU)

These optimise things that have no gradient. They run on cached model outputs, so one evaluation
takes seconds and tens of thousands of evaluations are affordable.

| # | Method | What it searches | Objective |
|---|---|---|---|
| S1 | Genetic algorithm and CMA-ES | the pipeline's hand-set constants: cut-or-not threshold, pooling weights, confidence guard, grid spreads, decoding rule | final score on validation movies |
| S2 | Genetic algorithm | ensemble weights and which models to include, per condition type | bond score and rate score |
| S3 | Bayesian optimisation (Optuna) and population-based training | network hyperparameters: depth, width, learning rate, window length | validation score per GPU-hour |
| S4 | Genetic programming / symbolic regression | a short formula for `kdig` or for cut-or-not from summary statistics | accuracy with a penalty for formula length |
| S5 | Evolutionary feature selection | which summary statistics matter for B1 and for regime ID | validation score |
| S6 | Score-aware decision rules | per-frame rounding rule; what to report for `kdig` given P(cuts) | expected score |
| S7 | Evolved simulator settings | simulator nuisance values that make synthetic movies statistically closest to the 150 real ones | distance between summary statistics |

S7 is the one that attacks the main weakness of the whole plan (the simulator is our guess). If it
changes the simulator noticeably, regenerate `D1` and repeat the best models.

Not included: reinforcement learning. Nothing we predict changes what happens next, so there is no
decision sequence to learn; S1 to S7 cover the "search for good rules" idea without it.

## 6. Analysis and results (Phase 5)

- One result file per experiment, one leaderboard for all, same metrics everywhere.
- Learning curves: score against number of training movies, to show where more data stops helping.
- Error breakdown by condition type, bond count, track length, distance to a bond change.
- Calibration plots for every probability the models output.
- Robustness table: every top model on `D2`, `D3`, `D4`.
- Final exam on `REAL-6`, reported once, next to the HMM.
- Written summary with figures.

## 7. Order of work and rough cost

| Phase | What | Wall time (estimate) | Uses |
|---|---|---|---|
| 0 | Work folder, Python environment with PyTorch, code sync, batch-job test on every partition | 30 to 60 min | login node |
| 1 | Generate `D1` to `D4`, pack shards, fix splits | 1 h | 128 to 256 CPU threads |
| 2 | Physics pipeline on everything | 2 to 6 h | all CPU nodes |
| 3a | A1 to A6, B1 to B4, D: first sweep | 8 to 12 h (overnight) | 3 × 4090 continuously, about 30 GPU-hours |
| 3b | A7 to A10, B5 to B7, C | 12 to 24 h | 3 × 4090, about 50 GPU-hours |
| 4 | S1 to S7 | runs alongside 3b | CPU nodes, `felab` nodes |
| 5 | Final evaluation, robustness, write-up | 3 to 4 h | 1 GPU + CPUs |

Total: roughly 80 to 100 GPU-hours and 500 to 1,000 CPU-hours over two to three days. Disk: about
200 GB. Time estimates are guesses until Phase 0 measures real training speed.

## 8. Risks

| Risk | What to do |
|---|---|
| Shared cluster: three GPUs and several hundred threads for days affects others | No written policy was found. Ask the admin, or leave one GPU and one CPU node free |
| Nightly cleanup of the scratch disk | Keep code and results in the home folder or on the laptop; data can be regenerated |
| The simulator is our own reading of the README | `D4-mismatch`, S7, and the `REAL-6` exam |
| Overfitting through search (S1 to S7 try thousands of settings) | Separate validation halves; test split used once |
| Expecting to beat the HMM on bonds | On simulated data the HMM is near the theoretical optimum; the open questions are in B, C and S |
| Hackathon freeze on 17 Dec, 10:00 | None of this is needed for the submission. Phase 2 is the only part likely to help it in time |

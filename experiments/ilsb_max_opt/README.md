# ILSB Max-Optimization Sweep (26 Approaches → `Exodia-Max`)

Systematic, zero-leakage exploration of **26 distinct optimization approaches (`M01`–`M26`)** executed across the TU Wien ILSB SLURM cluster (`karen` 256 CPUs, `plankton` 128 CPUs, `bob` RTX 4090, `student` RTX A2000) using 27,456 precomputed synthetic movies (`D1_adapted`, `D2_wide`, `D3_stress_*`, `D4_mismatch_*`), 150 cached Exodia fits (`data/` + `test/`), and strict zero-shot evaluation on real `examples_bonds/` and `examples_kinetics/` via `public/score.py`.

---

## 1. Final Shipped Submission: `Exodia-Max`

Location on ILSB: `/studwork/work/e11916453/runs/submission_exodia_max/`  
Summary CSVs mirrored locally in `submission_summary/` (`params_data.csv`, `params_test.csv`, `test_regimes_diagnostic.csv`); the 150 bond files are on the server only.  
This is the submitted result; the presentation ([presentation/index.html](../../presentation/index.html)) reports it.  
Official `pipeline/validate.py` verdict: **`valid: true` · `0 errors` · `0 warnings` · `150/150 movies` · `56,212,606 bond rows`**.

### Strictly Verified Upgrades Promoted into `Exodia-Max`
1. **Task 1 Bonds (`M20` + `M26a/b`) — Ultra-Fine `9x3x3` Pass-2 AGHQ + Calibrated Bayes (`lam=1.5, T=1.0`):**
   - Strictly Pareto-dominates baseline `5x3x3` Exodia on **both** held-out `D1_adapted` (`0.56849/0.46714 → 0.56865/0.46707`) and real `examples_bonds/` via `public/score.py` (**`0.56681 / 0.46154 → 0.56693 / 0.46148`**).
   - Updated **629,482 / 56,212,606** bond frames (`1.12%`) across all 150 movies in 223.5s on 64 CPUs.
2. **Test Regime Identification (`M25`) — `HMM_Hybrid_PhysicsTieBreak` + Soft UOT Sinkhorn (`eta=0.5`):**
   - **97.3% (73/75)** strict LOMO-CV, NLL `0.0905`.
   - Lifts `test/` balance from `10/15` → **`13/15` conditions at exact 5/5** (`276F6K: C04→C12`, `D3AN1V: C09→C05`, `JBIFLD: C09→C05`).
3. **Task 2 Kinetics (`M25` + `M26d`) — Per-Split Majority + Stouffer-$Z$ Condition Activity Consistency:**
   - Zero hardcoded condition IDs; triggers strictly from per-split majority vote (`<=1/5` with $Z < 2.2$ or `>=3/5` with $Z > 2.2$).
   - Fixed **6 exact outliers** with zero false triggers across all 150 movies:
     - `data/88MJZE` (`C12`, $Z=+1.96$, 4/5 inactive): suppressed false positive `kdig: 0.00141 → 0.0` (`koff: 0.00110 → 0.00251`)
     - `data/H96AER`, `data/ZXGGYM` (`C04`, $Z=+2.98$, 5/5 positive): rescued false zeros `kdig: 0.0 → 0.00146 / 0.00164`
     - `test/IK2GWQ` (`C12`, $Z=-1.29$, 4/5 inactive): suppressed false positive `kdig: 0.00159 → 0.0` (`koff: 0.00122 → 0.00281`)
     - `test/PK0NP6` (`C04`, $Z=+2.70$, 4/5 active): rescued false zero `kdig: 0.0 → 0.00141`
     - `test/D3AN1V` (`C05`, $Z=+11.91$, 4/5 active): rescued catastrophic false zero `kdig: 0.0 → 0.00623` (`koff: 0.01849 → 0.01226`, ~2.0 log10 error saved on this movie alone!)

---

## 2. Full 26-Approach Leaderboard

### Track 1 & 3 — Task 2 Kinetics Optimizers (17,599 train · 3,938 `D1_test` · 1,756 `D3_stress` · 1,187 `D4_mismatch` · real `examples_kinetics/`)
| ID | Approach | `D1_test` mean4 ↓ | `D1_test` active acc ↑ | `D3_stress` ↓ | `D4_mismatch` ↓ | Real `examples_kinetics` ↓ | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| M01 | Physics Baseline (v1) | 0.1698 | 76.8% | 0.2060 | 0.1840 | 0.0777 | Reference |
| **M06** | **HistGBDT Residual L1** | **0.1440** | **82.6%** | **0.1847** | 0.1686 | 0.0542 | Best overall synthetic (-15.2%) |
| **M03** | **LightGBM Residual L1** | 0.1462 | 82.2% | 0.1887 | 0.1721 | **0.0465** | -40.2% on real vs v1 |
| **M07** | **ExtraTrees Tree-Median Agg** | 0.1453 | 82.5% | 0.1876 | 0.1700 | 0.0495 | Strong all-split winner |
| **M08** | **Quantile Linear L1** | 0.1486 | 81.8% | 0.1892 | 0.1765 | **0.0464** | Best linear residual |
| M02 | LightGBM Direct L1 | 0.1468 | 82.2% | 0.1900 | 0.1722 | 0.0584 | Strong |
| M04 | Exact Bayes-Optimal Decision Gate | 0.1463 | 82.3% | 0.1897 | 0.1708 | 0.0672 | Strong |
| M05 | Optuna TPE LGBM | 0.1464 | 82.3% | 0.1886 | **0.1668** | 0.0588 | Best D4 mismatch |
| M16 | GPU Zero-Inflated 3-Comp MDN + Exact Median | **0.1407** | — | **0.1787** | 0.1708 | 0.1698 | Best D1/D3, over-zeroed 1 real |
| M12 | L1 Meta-Stacker (incl. M09–M11) | 0.1456 | 82.1% | 0.1859 | 0.1669 | 0.1572 | Dragged on real by M09–M11 |
| M11 | PyTorch ResNet Direct `score.py` Loss | 0.1565 | 82.6% | 0.2016 | 0.1820 | 0.1876 | Over-zeroed 1 real movie |
| M10 | Differential Evolution + Nelder-Mead Dual-Phage | 0.1572 | 81.2% | 0.1985 | 0.1758 | 0.2218 | Over-zeroed 1 real movie |
| M09 | CMA-ES 12-Param Physics Law | 0.1604 | 80.2% | 0.1988 | 0.1790 | 0.2180 | Over-zeroed 1 real movie |
| **Exodia 3D** | **Exodia 3D AGHQ + Phage EB Prior + M25/M26d** | — | — | — | — | **0.0110** | **Shipped (+6 surgical fixes)** |

### Track 2, 3, 4, 5, 6 — Task 1 Bonds, Physics Precision & Regimes
| ID | Approach | Held-out Synthetic (`D1_test`) | Real Zero-Shot (`examples_bonds/` or `examples_kinetics/` or LOMO) | Shipped? |
|---|---|---|---|:---:|
| **M26a/b** | **Ultra-Fine `9x3x3` Pass-2 AGHQ + Bayes(`lam=1.5, T=1.0`)** | `0.56865 / 0.46707` (vs `0.56849 / 0.46714`) | **`0.56693 / 0.46148`** (vs `0.56681 / 0.46154`) | **YES** |
| **M20** | **Fine `7x3x3` / `9x3x3` Pass-2 AGHQ (no `kon_bins`)** | `0.56855 / 0.46697` | `0.5662 / 0.4615` (vs `0.5660 / 0.4616`) | **YES (via M26)** |
| **M25** | **`HMM_Hybrid_PhysicsTieBreak` + Soft UOT (`eta=0.5`)** | — | **97.3% (73/75) LOMO**, **13/15 `test/` at 5/5** | **YES** |
| **M26d** | **Majority + Stouffer-$Z$ Condition Activity Meta-Analysis** | Inactive `kdig: 0.9074→0.0401` (-95.6%) | Fixes **6/6** real `data/`+`test/` outliers, 0 false triggers | **YES** |
| M13 | GPU Gated Dilated WaveNet Residual (RTX 4090) | `0.5792 / 0.4676` (vs `0.5758 / 0.4744`, +0.33 pp) | `0.5628 / 0.4662` (scalar `ek` loses 3D `gamma` skew) | No |
| M14 | GPU BiGRU + Conformer + Global FiLM (RTX 4090) | `0.5803 / 0.4657` (+0.45 pp, -0.0087 MAE) | `0.5618 / 0.4671` (same scalar `ek` bottleneck) | No |
| M15 | GPU Neural Emission + Diff-HMM (RTX 4090) | `0.5794 / 0.4681` (+0.35 pp) | `0.5619 / 0.4675` (`Ensemble_3GPU`: `0.5804` D1, `0.5633` real) | No |
| M17 | GPU Nonlinear 1D-Conv Posterior Decoder (9.7M frames) | `N6_dt5`: `+0.51 pp`, `N18`: `-0.0198 MAE` | `0.5635 / 0.4661` (Blend `0.5667 / 0.4617`) | No |
| M18 | GPU Supervised Contrastive Metric Regime Net | — | `89.3% (67/75)` LOMO-CV (behind `M25`'s `97.3%`) | No |
| M19 + M26c | `D_anchor` `sig025_mean1` double-shift audit | **HURT** all 4 synth splits (`0.00943→0.01139` D1) | `0.0219 → 0.0203` on 3 real movies (already `mean_one=True`!) | **Rejected (trap!)** |
| M21 | 1D TV Condat / Bilateral / Haar Wavelet / SavGol | All slightly worse than raw `ek` (`0.5703`) | All slightly worse (`0.5656 → 0.5641–0.5656`) | No |
| M22 | 4M-Frame LightGBM Posterior Decoder | — | `0.5609 / 0.4677` (Blend `0.5665 / 0.4617`) | No |
| M23 | Exact DP Optimal Rounding Thresholds (4 regimes) | Beats `round(ek)` on all 4 regimes (`N18`: `-0.0163 MAE`) | `0.5638 / 0.4651` (scalar `ek` < full `gamma`) | No |
| M24 | Global Dual-Annealing vs L-BFGS-B (7 real movies) | — | `ΔLL ∈ [+0.005, +0.473]` (L-BFGS-B already at global basin) | Confirmed OK |

---

## 3. Files in This Directory
- `track1_kinetics_12_methods.py` — `M01`–`M12` Task-2 suite
- `track2_gpu_neural_exodia.py` — `M13`–`M15` RTX 4090 deep sequence refiners
- `track3_gpu_mdn_and_decode.py` — `M16`–`M18` RTX A2000 MDN, 1D-Conv decoder & SupCon regime net
- `track4_wild_physics_and_sigproc.py` — `M19`–`M22` `D_anchor`, AGHQ, signal processing & LGBM decoder
- `track5_audit_dp_global.py`, `track5b_m24_m25.py` — `M23`–`M25` DP thresholds, Dual Annealing & 150-movie audit
- `track6_ultra_wins.py` — `M26a–d` multi-geometry AGHQ, 27k `D_anchor` bias check & 5-movie meta-analysis
- `build_exodia_max.py` — Reproducible 150-movie `Exodia-Max` builder & validator
- `results/*.json` — Raw benchmark JSON artifacts from all 6 tracks + build validation report
- `submission_summary/*.csv` — Final `Exodia-Max` `params_data.csv`, `params_test.csv`, `test_regimes_diagnostic.csv`

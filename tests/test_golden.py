"""READ-ONLY GOLDEN TEST SUITE (PROJECT_PLAN.md §5.1).

Agents must NEVER edit this file, `scratch/*`, or `public/score.py`.
A failing golden test is a finding to report, never a test to adjust.

Wave 0 Gate: all 7 tests collect cleanly and FAIL honestly with
`NotImplementedError` against the Wave 1-2 module stubs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features import (
    compute_empirical_dk,
    compute_movie_features,
    compute_transition_shares,
    estimate_d_anchor_boundary,
    rolling_map_baseline,
)
from src.hmm import oracle_params_from_truth, run_forward_backward
from src.io import load_movie
from src.kdig import compute_binned_rates_from_bonds
from src.scoring import score_bonds_arrays, score_param_log10_err


def test_golden_oracle_hmm_ceiling(public_dir: Path) -> None:
    """Golden #1 (`scratch/ceiling_hmm.py`): Oracle-parameter HMM ceiling."""
    expected_acc = {"8PXAOX": 0.4685, "BWPU3Z": 0.5000, "9HV39E": 0.5439}
    expected_mae = {"8PXAOX": 0.609, "BWPU3Z": 0.550, "9HV39E": 0.500}

    for mid in ("8PXAOX", "BWPU3Z", "9HV39E"):
        movie = load_movie(mid, split="examples_bonds", public_dir=public_dir)
        assert movie.bonds_true is not None
        params = oracle_params_from_truth(movie, n_max=6)
        res = run_forward_backward(movie, params)

        assert res.posteriors.shape == (movie.n_rows, 6)
        assert np.allclose(res.posteriors.sum(axis=1), 1.0, atol=1e-6)

        scores = score_bonds_arrays(movie.bonds_true, res.bonds_map)
        assert scores["share_exact"] == pytest.approx(expected_acc[mid], abs=0.003)
        assert scores["mean_abs_err"] == pytest.approx(expected_mae[mid], abs=0.005)
        # Label-leak guard (PROJECT_PLAN.md §5.1 / HANDOVER.md)
        assert scores["share_exact"] < 0.58


def test_golden_rolling_map_baseline(public_dir: Path) -> None:
    """Golden #2 (`scratch/ceiling_check.py`): 31-frame rolling-variance MAP baseline."""
    expected_acc = {"8PXAOX": 0.413, "BWPU3Z": 0.442, "9HV39E": 0.488}
    expected_mae = {"8PXAOX": 0.723, "BWPU3Z": 0.654, "9HV39E": 0.600}

    for mid in ("8PXAOX", "BWPU3Z", "9HV39E"):
        movie = load_movie(mid, split="examples_bonds", public_dir=public_dir)
        assert movie.bonds_true is not None
        d_k = compute_empirical_dk(movie, movie.bonds_true, n_max=6, contiguous_only=False)
        bonds_pred, valid_mask = rolling_map_baseline(movie, d_k, window=31, min_periods=3)

        assert bonds_pred.shape == (movie.n_rows,)
        assert np.all((bonds_pred >= 1) & (bonds_pred <= 6))

        scores = score_bonds_arrays(movie.bonds_true[valid_mask], bonds_pred[valid_mask])
        assert scores["share_exact"] == pytest.approx(expected_acc[mid], abs=0.003)
        assert scores["mean_abs_err"] == pytest.approx(expected_mae[mid], abs=0.005)


def test_golden_empirical_dk_tables(public_dir: Path) -> None:
    """Golden #3 (`scratch/ceiling_check.py`): Empirical D(k) tables per bond-labeled movie."""
    expected_dk = {
        "8PXAOX": np.array([0.4731, 0.2646, 0.1854, 0.1405, 0.1140, 0.0960]),
        "BWPU3Z": np.array([0.3960, 0.2213, 0.1529, 0.1160, 0.0943, 0.0793]),
        "9HV39E": np.array([0.5830, 0.3204, 0.2188, 0.1663, 0.1356, 0.1112]),
    }

    for mid, exp in expected_dk.items():
        movie = load_movie(mid, split="examples_bonds", public_dir=public_dir)
        assert movie.bonds_true is not None
        d_k = compute_empirical_dk(movie, movie.bonds_true, n_max=6, contiguous_only=False)
        assert d_k.shape == (6,)
        assert np.allclose(d_k, exp, atol=0.0015)


def test_golden_depletion_oracle_ratios(public_dir: Path) -> None:
    """Golden #4 (`scratch/check_depletion_oracle.py`): Oracle kon*c(t) and kloss ratios."""
    expected_kon_ratio = {"8PXAOX": 0.831, "BWPU3Z": 0.903, "9HV39E": 0.999}
    expected_kloss_ratio = {"8PXAOX": 1.012, "BWPU3Z": 1.059, "9HV39E": 1.007}

    for mid in ("8PXAOX", "BWPU3Z", "9HV39E"):
        movie = load_movie(mid, split="examples_bonds", public_dir=public_dir)
        out = compute_binned_rates_from_bonds(movie, n_max=6, n_bins=6)
        assert float(out["kon_c_last_over_first"]) == pytest.approx(
            expected_kon_ratio[mid], abs=0.003
        )
        assert float(out["kloss_last_over_first"]) == pytest.approx(
            expected_kloss_ratio[mid], abs=0.003
        )


def test_golden_d_anchor_dbody_correction(public_dir: Path) -> None:
    """Golden #5 (`scratch/check_danchor.py`): D_body correction halves D_anchor log10 error."""
    kin = pd.read_csv(public_dir / "examples_kinetics/kinetics.csv").set_index("movie_id")
    phages = {"SAUJ7P": "9NA", "FZKVZK": "9NA", "X6BIQ3": "P22"}
    expected_corr_err = {"SAUJ7P": 0.024, "FZKVZK": 0.126, "X6BIQ3": 0.044}

    naive_errs: list[float] = []
    corr_errs: list[float] = []
    for mid, particle in phages.items():
        movie = load_movie(mid, split="examples_kinetics", public_dir=public_dir)
        est = estimate_d_anchor_boundary(movie, particle=particle, boundary_steps=3)
        true_val = float(kin.loc[mid, "D_anchor"])
        e_naive = score_param_log10_err(true_val, est["d1_naive"], "D_anchor")
        e_corr = score_param_log10_err(true_val, est["d_anchor_corrected"], "D_anchor")
        assert e_corr == pytest.approx(expected_corr_err[mid], abs=0.003)
        naive_errs.append(e_naive)
        corr_errs.append(e_corr)

    assert float(np.mean(naive_errs)) == pytest.approx(0.134, abs=0.003)
    assert float(np.mean(corr_errs)) == pytest.approx(0.065, abs=0.003)


def test_golden_transition_shares(public_dir: Path) -> None:
    """Golden #6 (`scratch/check4.py`): Step transition shares and adjacent-frame shares."""
    expected_step = {"8PXAOX": 0.092, "BWPU3Z": 0.024, "9HV39E": 0.062}
    expected_adj = {"8PXAOX": 0.175, "BWPU3Z": 0.048, "9HV39E": 0.119}

    for mid in ("8PXAOX", "BWPU3Z", "9HV39E"):
        movie = load_movie(mid, split="examples_bonds", public_dir=public_dir)
        shares = compute_transition_shares(movie)
        assert shares["share_step_dk_ge_1"] == pytest.approx(expected_step[mid], abs=0.002)
        assert shares["share_frame_transition_adjacent"] == pytest.approx(
            expected_adj[mid], abs=0.002
        )


def test_golden_censoring_shares_c04_c09_c12(public_dir: Path) -> None:
    """Golden #7 (`scratch/check_within_condition.py`): C04/C09/C12 censoring shares."""
    expected_cens = {"C04": 0.6407, "C09": 0.2033, "C12": 0.7827}
    mv_table = pd.read_csv(public_dir / "data/movies.csv")

    for cid, exp_mean in expected_cens.items():
        mids = mv_table.loc[mv_table["condition_id"] == cid, "movie_id"].tolist()
        assert len(mids) == 5
        vals = [
            compute_movie_features(load_movie(mid, split="data", public_dir=public_dir))[
                "share_cens"
            ]
            for mid in mids
        ]
        assert float(np.mean(vals)) == pytest.approx(exp_mean, abs=0.002)

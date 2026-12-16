"""Wave 0 verification tests for `src/contracts.py` and `src/scoring.py`.

All tests in this module MUST PASS in Wave 0.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.contracts import (
    DBODY_UM2_S,
    HMMParams,
    HMMResult,
    MovieData,
    MovieMeta,
    ParamEstimate,
    SCORE_EPS,
    build_cli_parser,
    d_anchor_from_d1,
    d_ladder,
    resolve_movie_ids,
    resolve_public_dir,
)
from src.scoring import (
    load_organizer_score_module,
    score_bonds_arrays,
    score_bonds_dir,
    score_param_log10_err,
    score_params_df,
    validate_bonds_df,
    validate_params_df,
)


def _make_synthetic_movie(n_frames: int = 100) -> MovieData:
    meta = MovieMeta(
        movie_id="SYN001",
        split="examples_bonds",
        dt_s=1.0,
        n_frames=n_frames,
        label_fraction=0.5,
        n_tracks=2,
        condition_id="C09",
        particle="9NA",
        max_multivalency=6,
    )
    track_id = np.array([10, 10, 10, 20, 20], dtype=np.int64)
    frame = np.array([5, 6, 8, 98, 99], dtype=np.int32)
    t_s = frame.astype(np.float64) * meta.dt_s
    x_um = np.array([0.0, 0.5, 1.5, 10.0, 10.2], dtype=np.float64)
    y_um = np.array([0.0, 0.0, 0.0, 5.0, 5.4], dtype=np.float64)
    same_track = np.array([False, True, True, False, True], dtype=np.bool_)
    dframe = np.array([0, 1, 2, 0, 1], dtype=np.int32)
    dx_um = np.array([np.nan, 0.5, 1.0, np.nan, 0.2], dtype=np.float64)
    dy_um = np.array([np.nan, 0.0, 0.0, np.nan, 0.4], dtype=np.float64)
    r2_um2 = dx_um**2 + dy_um**2
    track_starts = np.array([0, 3], dtype=np.int64)
    track_ends = np.array([3, 5], dtype=np.int64)
    track_ids_unique = np.array([10, 20], dtype=np.int64)
    track_censored = np.array([False, True], dtype=np.bool_)
    orig_order = np.arange(5, dtype=np.int64)
    bonds_true = np.array([1, 2, 2, 3, 3], dtype=np.int32)
    return MovieData(
        meta=meta,
        track_id=track_id,
        frame=frame,
        t_s=t_s,
        x_um=x_um,
        y_um=y_um,
        same_track=same_track,
        dframe=dframe,
        dx_um=dx_um,
        dy_um=dy_um,
        r2_um2=r2_um2,
        track_starts=track_starts,
        track_ends=track_ends,
        track_ids_unique=track_ids_unique,
        track_censored=track_censored,
        orig_order=orig_order,
        bonds_true=bonds_true,
    )


def test_resolve_public_dir_and_movie_ids(public_dir: Path) -> None:
    resolved = resolve_public_dir(public_dir)
    assert (resolved / "conditions.csv").is_file()
    assert resolve_movie_ids(resolved, "examples_bonds") == [
        "8PXAOX",
        "BWPU3Z",
        "9HV39E",
    ]
    assert resolve_movie_ids(resolved, "examples_kinetics", ["all"]) == [
        "SAUJ7P",
        "FZKVZK",
        "X6BIQ3",
    ]
    assert resolve_movie_ids(resolved, "examples_bonds", ["8PXAOX,9HV39E"]) == [
        "8PXAOX",
        "9HV39E",
    ]
    assert len(resolve_movie_ids(resolved, "data")) == 75
    assert len(resolve_movie_ids(resolved, "test")) == 75
    with pytest.raises(ValueError):
        resolve_movie_ids(resolved, "examples_bonds", ["DOES_NOT_EXIST"])


def test_cli_parser_contract(tmp_path: Path) -> None:
    parser = build_cli_parser("Test CLI")
    args = parser.parse_args(
        ["--split", "examples_bonds", "--movies", "8PXAOX", "BWPU3Z", "--out", str(tmp_path)]
    )
    assert args.split == "examples_bonds"
    assert args.movies == ["8PXAOX", "BWPU3Z"]
    assert args.out == tmp_path


def test_physics_ladder_roundtrip() -> None:
    for particle in ("9NA", "P22"):
        ladder = d_ladder(0.60, n_max=6, particle=particle)
        assert ladder.shape == (6,)
        assert np.all(np.diff(ladder) < 0)
        expected_k1 = 1.0 / (1.0 / DBODY_UM2_S[particle] + 1.0 / 0.60)
        assert ladder[0] == pytest.approx(expected_k1)
        assert d_anchor_from_d1(float(ladder[0]), particle) == pytest.approx(0.60)

    with pytest.raises(ValueError):
        d_ladder(0.0, 6, "9NA")
    with pytest.raises(ValueError):
        d_ladder(0.5, 6, "T4")


def test_movie_data_validation_and_dataclasses() -> None:
    mv = _make_synthetic_movie()
    mv.validate()
    assert mv.n_rows == 5
    assert mv.n_tracks == 2
    assert np.array_equal(mv.track_lengths, np.array([3, 2]))
    assert mv.meta.last_movie_frame == 99

    # Unsorted / non-increasing frame within track must fail validation
    bad_dframe = MovieData(**{**mv.__dict__, "dframe": np.array([0, 1, 0, 0, 1], dtype=np.int32)})
    with pytest.raises(ValueError):
        bad_dframe.validate()

    # Invalid bonds_true (contains 0) must fail validation
    bad_bonds = MovieData(**{**mv.__dict__, "bonds_true": np.array([0, 2, 2, 3, 3], dtype=np.int32)})
    with pytest.raises(ValueError):
        bad_bonds.validate()

    # Verify other contract dataclasses instantiate cleanly
    params = HMMParams(n_max=6, kon_c=0.01, kloss=0.01, step_var_um2=np.ones(6))
    post = np.full((5, 6), 1.0 / 6.0)
    res = HMMResult(
        movie_id="SYN001",
        n_max=6,
        posteriors=post,
        bonds_map=np.ones(5, dtype=np.int32),
        bonds_mean_round=np.full(5, 4, dtype=np.int32),
        log_likelihood=-10.0,
    )
    est = ParamEstimate(movie_id="SYN001", kon=0.01, koff=0.005, kdig=0.005, D_anchor=0.5)
    assert params.n_max == 6 and res.n_max == 6 and est.D_anchor == 0.5


def test_scoring_params_parity_with_organizer(public_dir: Path) -> None:
    mod = load_organizer_score_module(public_dir)
    assert hasattr(mod, "score_params") and hasattr(mod, "score_bonds")
    assert mod.EPS == SCORE_EPS

    # Binary kdig penalty check from PROJECT_PLAN.md §1.D: 0 vs 0.008 => log10(81) = 1.908485
    assert score_param_log10_err(0.0, 0.008, "kdig") == pytest.approx(
        np.log10(81.0), abs=1e-9
    )
    assert score_param_log10_err(0.008, 0.0, "kdig") == pytest.approx(
        np.log10(81.0), abs=1e-9
    )

    kin = pd.read_csv(public_dir / "examples_kinetics/kinetics.csv")
    perfect = score_params_df(kin, kin, public_dir=public_dir)
    for col in ("kon", "koff", "kdig", "D_anchor"):
        assert float(perfect[f"{col}_mean_abs_log10_err"].iloc[0]) == pytest.approx(0.0)

    # Perturbed submission matches helper elementwise
    pert = kin.copy()
    pert["D_anchor"] = pert["D_anchor"] * 1.25
    pert["kdig"] = 0.008
    res = score_params_df(kin, pert, public_dir=public_dir)
    expected_d = np.mean(
        [
            score_param_log10_err(t, p, "D_anchor")
            for t, p in zip(kin["D_anchor"], pert["D_anchor"])
        ]
    )
    expected_kdig = np.mean(
        [score_param_log10_err(t, p, "kdig") for t, p in zip(kin["kdig"], pert["kdig"])]
    )
    assert float(res["D_anchor_mean_abs_log10_err"].iloc[0]) == pytest.approx(expected_d)
    assert float(res["kdig_mean_abs_log10_err"].iloc[0]) == pytest.approx(expected_kdig)


def test_scoring_bonds_parity_and_validators(public_dir: Path, tmp_path: Path) -> None:
    truth_dir = public_dir / "examples_bonds/tracks"
    sub_dir = tmp_path / "bonds_sub"
    sub_dir.mkdir()

    # Build a 1-movie submission shifted by +1 (clamped at 6) to verify exact parity with score.py
    pq_path = truth_dir / "8PXAOX.parquet"
    df_truth = pd.read_parquet(pq_path, columns=["track_id", "frame", "bonds"])
    pred_bonds = np.minimum(df_truth["bonds"].to_numpy() + 1, 6)
    sub_df = pd.DataFrame(
        {
            "track_id": df_truth["track_id"].to_numpy(),
            "frame": df_truth["frame"].to_numpy(),
            "bonds": pred_bonds,
        }
    )
    validate_bonds_df(sub_df, pq_path, n_max=6)
    sub_df.to_csv(sub_dir / "8PXAOX.csv", index=False)

    # Compare our array helper vs organizer score_bonds_dir on that movie
    arr_res = score_bonds_arrays(df_truth["bonds"].to_numpy(), pred_bonds)
    dir_res = score_bonds_dir(truth_dir, sub_dir, public_dir=public_dir)
    row = dir_res[dir_res["movie_id"] == "8PXAOX"].iloc[0]
    assert int(row["positions"]) == arr_res["positions"]
    assert float(row["share_exact"]) == pytest.approx(arr_res["share_exact"])
    assert float(row["mean_abs_err"]) == pytest.approx(arr_res["mean_abs_err"])

    # Validator rejects invalid bonds (0 or missing rows)
    bad_zero = sub_df.copy()
    bad_zero.loc[0, "bonds"] = 0
    with pytest.raises(ValueError):
        validate_bonds_df(bad_zero, pq_path, n_max=6)
    with pytest.raises(ValueError):
        validate_bonds_df(sub_df.iloc[:-1], pq_path, n_max=6)

    # Validate params templates (data and test)
    for tmpl_name in ("submission_template_data.csv", "submission_template_test.csv"):
        tmpl_path = public_dir / tmpl_name
        filled = pd.read_csv(tmpl_path)
        for col, val in (("kon", 0.01), ("koff", 0.005), ("kdig", 0.0), ("D_anchor", 0.5)):
            filled[col] = val
        validate_params_df(filled, tmpl_path)

        bad_nan = filled.copy()
        bad_nan.loc[0, "kon"] = np.nan
        with pytest.raises(ValueError):
            validate_params_df(bad_nan, tmpl_path)

        bad_neg = filled.copy()
        bad_neg.loc[0, "kdig"] = -0.001
        with pytest.raises(ValueError):
            validate_params_df(bad_neg, tmpl_path)

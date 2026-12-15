"""Submission format validator and examples evaluator verified against public/score.py."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pipeline.data import (
    PUBLIC_DIR,
    SCORE_EPS,
    load_movies_meta,
    load_split,
    score_bonds_arrays,
    score_params_df,
    write_bonds_prediction,
    write_params_prediction,
)

PARAM_NUMERIC_COLS = ["kon", "koff", "kdig", "D_anchor"]
BOND_COLS = ["track_id", "frame", "bonds"]


def _load_score_module(public_dir: Path):
    """Dynamically load public/score.py for exact float64 cross-checks."""
    score_path = public_dir / "score.py"
    spec = importlib.util.spec_from_file_location("public_score_module", score_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {score_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _validate_params_csv(
    csv_path: Path,
    template_path: Path,
    label: str,
    errors: list[str],
    warnings: list[str],
) -> dict[str, Any]:
    """Strictly validate a params CSV against its submission template."""
    summary: dict[str, Any] = {
        "path": str(csv_path),
        "exists": csv_path.exists(),
        "valid": False,
        "n_expected": 0,
        "n_rows": 0,
    }
    if not template_path.exists():
        errors.append(f"{label}: template missing at {template_path}")
        return summary

    tmpl = pd.read_csv(template_path)
    expected_cols = list(tmpl.columns)
    expected_ids = tmpl["movie_id"].astype(str).tolist()
    summary["n_expected"] = len(expected_ids)

    if not csv_path.exists():
        errors.append(f"{label}: missing file {csv_path}")
        return summary

    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        errors.append(f"{label}: failed to read CSV ({exc})")
        return summary

    summary["n_rows"] = int(len(df))
    local_errors: list[str] = []

    if list(df.columns) != expected_cols:
        local_errors.append(
            f"{label}: columns mismatch, expected {expected_cols}, got {list(df.columns)}"
        )

    if "movie_id" not in df.columns:
        local_errors.append(f"{label}: missing 'movie_id' column")
    else:
        got_ids = df["movie_id"].astype(str).tolist()
        if df["movie_id"].isna().any():
            local_errors.append(f"{label}: NaN values in movie_id")
        if len(got_ids) != len(set(got_ids)):
            local_errors.append(f"{label}: duplicate movie_id entries")
        missing_ids = sorted(set(expected_ids) - set(got_ids))
        extra_ids = sorted(set(got_ids) - set(expected_ids))
        if missing_ids:
            local_errors.append(
                f"{label}: missing {len(missing_ids)} movie_ids (e.g. {missing_ids[:5]})"
            )
        if extra_ids:
            local_errors.append(
                f"{label}: unexpected {len(extra_ids)} movie_ids (e.g. {extra_ids[:5]})"
            )
        if not missing_ids and not extra_ids and got_ids != expected_ids:
            warnings.append(f"{label}: movie_id row order differs from template")

    stats: dict[str, dict[str, float]] = {}
    for col in PARAM_NUMERIC_COLS:
        if col not in df.columns:
            local_errors.append(f"{label}: missing numeric column '{col}'")
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        n_nan = int(series.isna().sum())
        if n_nan > 0:
            local_errors.append(f"{label}: column '{col}' has {n_nan} NaN/non-numeric values")
            continue
        vals = series.to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            n_inf = int(np.sum(~np.isfinite(vals)))
            local_errors.append(f"{label}: column '{col}' has {n_inf} non-finite values")
            continue
        if np.any(vals < 0.0):
            n_neg = int(np.sum(vals < 0.0))
            local_errors.append(
                f"{label}: column '{col}' has {n_neg} negative values (min={float(np.min(vals)):.6g})"
            )
        stats[col] = {
            "min": float(np.min(vals)),
            "median": float(np.median(vals)),
            "max": float(np.max(vals)),
        }

    summary["stats"] = stats
    summary["valid"] = len(local_errors) == 0
    errors.extend(local_errors)
    return summary


def validate_submission(
    sub_dir: Path,
    public_dir: Path = PUBLIC_DIR,
    check_all_bonds: bool = True,
) -> dict[str, Any]:
    """Strictly validate a submission directory against templates and track parquets.

    Verifies:
    - params_data.csv matches submission_template_data.csv (movie_ids, columns,
      no NaNs, non-negative finite numbers)
    - params_test.csv matches submission_template_test.csv (same checks)
    - When check_all_bonds=True, every movie in data/ and test/ has
      bonds/<movie_id>.csv with exact columns track_id,frame,bonds, exact row
      count and (track_id, frame) keys, no NaNs, and integer values >= 1.
    """
    sub_path = Path(sub_dir)
    pub_path = Path(public_dir)
    errors: list[str] = []
    warnings: list[str] = []

    if not sub_path.exists() or not sub_path.is_dir():
        errors.append(f"Submission directory does not exist: {sub_path}")

    params_data_summary = _validate_params_csv(
        sub_path / "params_data.csv",
        pub_path / "submission_template_data.csv",
        "params_data.csv",
        errors,
        warnings,
    )
    params_test_summary = _validate_params_csv(
        sub_path / "params_test.csv",
        pub_path / "submission_template_test.csv",
        "params_test.csv",
        errors,
        warnings,
    )

    bonds_summary: dict[str, Any] = {
        "checked": bool(check_all_bonds),
        "n_expected": 0,
        "n_checked": 0,
        "n_missing": 0,
        "n_failed": 0,
        "total_rows": 0,
    }

    if check_all_bonds:
        bonds_dir = sub_path / "bonds"
        data_meta = load_movies_meta("data", pub_path)
        test_meta = load_movies_meta("test", pub_path)
        expected_movies: list[tuple[str, str, int | None]] = [
            (
                "data",
                str(r["movie_id"]),
                None if pd.isna(r.get("max_multivalency")) else int(r["max_multivalency"]),
            )
            for _, r in data_meta.iterrows()
        ] + [
            ("test", str(r["movie_id"]), None)
            for _, r in test_meta.iterrows()
        ]
        bonds_summary["n_expected"] = len(expected_movies)

        if not bonds_dir.exists() or not bonds_dir.is_dir():
            errors.append(f"bonds directory does not exist: {bonds_dir}")
            bonds_summary["n_missing"] = len(expected_movies)
            bonds_summary["n_failed"] = len(expected_movies)
        else:
            for split, mid, n_max in expected_movies:
                csv_file = bonds_dir / f"{mid}.csv"
                if not csv_file.exists():
                    bonds_summary["n_missing"] += 1
                    bonds_summary["n_failed"] += 1
                    errors.append(f"bonds/{mid}.csv ({split}): missing file")
                    continue

                bonds_summary["n_checked"] += 1
                movie_errors: list[str] = []
                try:
                    sub_df = pd.read_csv(csv_file)
                except Exception as exc:
                    bonds_summary["n_failed"] += 1
                    errors.append(f"bonds/{mid}.csv ({split}): failed to read CSV ({exc})")
                    continue

                if list(sub_df.columns) != BOND_COLS:
                    movie_errors.append(
                        f"bonds/{mid}.csv ({split}): expected columns {BOND_COLS}, "
                        f"got {list(sub_df.columns)}"
                    )
                else:
                    ref_path = pub_path / split / "tracks" / f"{mid}.parquet"
                    ref_df = pd.read_parquet(ref_path, columns=["track_id", "frame"])
                    bonds_summary["total_rows"] += int(len(sub_df))

                    if len(sub_df) != len(ref_df):
                        movie_errors.append(
                            f"bonds/{mid}.csv ({split}): row count mismatch, "
                            f"expected {len(ref_df)}, got {len(sub_df)}"
                        )

                    if sub_df[BOND_COLS].isna().any().any():
                        movie_errors.append(f"bonds/{mid}.csv ({split}): contains NaN values")
                    else:
                        b_num = pd.to_numeric(sub_df["bonds"], errors="coerce")
                        if b_num.isna().any():
                            movie_errors.append(
                                f"bonds/{mid}.csv ({split}): non-numeric values in 'bonds'"
                            )
                        else:
                            b_vals = b_num.to_numpy(dtype=np.float64)
                            if not np.all(np.isfinite(b_vals)):
                                movie_errors.append(
                                    f"bonds/{mid}.csv ({split}): non-finite values in 'bonds'"
                                )
                            elif not np.all(b_vals == np.floor(b_vals)):
                                movie_errors.append(
                                    f"bonds/{mid}.csv ({split}): non-integer values in 'bonds'"
                                )
                            elif np.any(b_vals < 1):
                                movie_errors.append(
                                    f"bonds/{mid}.csv ({split}): values < 1 in 'bonds' "
                                    f"(min={int(np.min(b_vals))})"
                                )
                            elif n_max is not None and np.any(b_vals > n_max):
                                warnings.append(
                                    f"bonds/{mid}.csv ({split}): max predicted bond "
                                    f"{int(np.max(b_vals))} exceeds max_multivalency={n_max}"
                                )

                        if len(sub_df) == len(ref_df):
                            sub_keys = sub_df[["track_id", "frame"]].sort_values(
                                ["track_id", "frame"], kind="mergesort"
                            )
                            ref_keys = ref_df[["track_id", "frame"]].sort_values(
                                ["track_id", "frame"], kind="mergesort"
                            )
                            if not (
                                np.array_equal(
                                    sub_keys["track_id"].to_numpy(dtype=np.int64),
                                    ref_keys["track_id"].to_numpy(dtype=np.int64),
                                )
                                and np.array_equal(
                                    sub_keys["frame"].to_numpy(dtype=np.int64),
                                    ref_keys["frame"].to_numpy(dtype=np.int64),
                                )
                            ):
                                movie_errors.append(
                                    f"bonds/{mid}.csv ({split}): (track_id, frame) keys do not "
                                    "match reference tracks parquet"
                                )

                if movie_errors:
                    bonds_summary["n_failed"] += 1
                    errors.extend(movie_errors)

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "params_data": params_data_summary,
        "params_test": params_test_summary,
        "bonds": bonds_summary,
    }


def _parse_score_py_bonds_stdout(stdout: str) -> dict[str, Any]:
    """Parse overall summary line from `score.py bonds` stdout."""
    pattern = re.compile(
        r"^all\s+share exact\s+([0-9.]+)\s+\(of all positions\),\s+"
        r"mean abs error\s+([0-9.]+)\s+\(answered\),\s+"
        r"answered\s+(\d+)\s+of\s+(\d+)",
        re.MULTILINE,
    )
    match = pattern.search(stdout)
    if match is None:
        return {}
    return {
        "share_exact": float(match.group(1)),
        "mean_abs_err": float(match.group(2)),
        "answered": int(match.group(3)),
        "positions": int(match.group(4)),
    }


def _parse_score_py_params_stdout(stdout: str) -> dict[str, float]:
    """Parse the `all` row metrics from `score.py params` stdout."""
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    header_idx = None
    for i, ln in enumerate(lines):
        if ln.startswith("group ") and "movies" in ln:
            header_idx = i
            break
    if header_idx is None or header_idx + 1 >= len(lines):
        return {}
    headers = lines[header_idx].split()
    values = lines[header_idx + 1].split()
    if len(headers) != len(values):
        return {}
    out: dict[str, float] = {}
    for h, v in zip(headers, values):
        if h.endswith("_mean_abs_log10_err"):
            param_name = h[: -len("_mean_abs_log10_err")]
            out[f"{param_name}_log10_err"] = float(v)
    return out


def evaluate_examples(
    bonds_preds: dict[str, np.ndarray] | None,
    params_preds: list[dict[str, Any]] | None,
    public_dir: Path = PUBLIC_DIR,
) -> dict[str, Any]:
    """Evaluate predictions on examples_bonds/ and examples_kinetics/.

    Computes exact score.py metrics in-process AND runs public/score.py directly
    on temporary files (plus exact module comparison) to confirm 100% agreement.
    """
    pub_path = Path(public_dir)
    score_script = pub_path / "score.py"
    score_mod = _load_score_module(pub_path)

    result: dict[str, Any] = {
        "bonds": None,
        "params": None,
        "score_py_verified": True,
    }

    with tempfile.TemporaryDirectory(prefix="eval_examples_") as tmp_root:
        tmp_path = Path(tmp_root)

        if bonds_preds is not None:
            ex_bonds_movies = load_split("examples_bonds", pub_path)
            tmp_bonds_dir = tmp_path / "bonds"
            tmp_bonds_dir.mkdir(parents=True, exist_ok=True)

            per_movie: dict[str, dict[str, Any]] = {}
            tot_positions = 0
            tot_answered = 0
            tot_exact = 0.0
            tot_abs_err = 0.0

            for movie in ex_bonds_movies:
                mid = movie.movie_id
                n_pos = movie.n_rows
                tot_positions += n_pos
                if mid not in bonds_preds:
                    per_movie[mid] = {
                        "positions": n_pos,
                        "answered": 0,
                        "share_exact": float("nan"),
                        "mean_abs_err": float("nan"),
                    }
                    continue

                pred_arr = np.asarray(bonds_preds[mid])
                write_bonds_prediction(tmp_bonds_dir, movie, pred_arr)
                sc = score_bonds_arrays(movie.bonds, pred_arr)
                per_movie[mid] = {
                    "positions": sc["n_positions"],
                    "answered": sc["n_positions"],
                    "share_exact": sc["share_exact"],
                    "mean_abs_err": sc["mean_abs_err"],
                }
                tot_answered += sc["n_positions"]
                tot_exact += sc["share_exact"] * sc["n_positions"]
                tot_abs_err += sc["mean_abs_err"] * sc["n_positions"]

            overall = {
                "positions": int(tot_positions),
                "answered": int(tot_answered),
                "share_exact": float(tot_exact / tot_positions) if tot_positions > 0 else float("nan"),
                "mean_abs_err": float(tot_abs_err / tot_answered) if tot_answered > 0 else float("nan"),
            }

            truth_dir = pub_path / "examples_bonds" / "tracks"
            proc = subprocess.run(
                [sys.executable, str(score_script), "bonds", str(truth_dir), str(tmp_bonds_dir)],
                capture_output=True,
                text=True,
                check=True,
            )
            cli_parsed = _parse_score_py_bonds_stdout(proc.stdout)

            # Exact float64 cross-check against public/score.py score_bonds function
            with contextlib.redirect_stdout(io.StringIO()):
                score_df = score_mod.score_bonds(truth_dir, tmp_bonds_dir)
            w = score_df["answered"].clip(lower=0)
            mod_share_exact = (
                float((score_df["share_exact"].fillna(0) * w).sum() / score_df["positions"].sum())
                if w.sum()
                else float("nan")
            )
            mod_mae = (
                float(np.average(score_df["mean_abs_err"].fillna(0), weights=w))
                if w.sum()
                else float("nan")
            )

            exact_match = (
                bool(cli_parsed)
                and cli_parsed.get("positions") == overall["positions"]
                and cli_parsed.get("answered") == overall["answered"]
                and abs(cli_parsed.get("share_exact", -1.0) - overall["share_exact"]) <= 5e-4
                and abs(cli_parsed.get("mean_abs_err", -1.0) - overall["mean_abs_err"]) <= 5e-4
                and abs(mod_share_exact - overall["share_exact"]) <= 1e-12
                and abs(mod_mae - overall["mean_abs_err"]) <= 1e-12
            )
            for _, row in score_df.iterrows():
                mid = str(row["movie_id"])
                if mid in per_movie and int(row["answered"]) > 0:
                    if (
                        abs(float(row["share_exact"]) - per_movie[mid]["share_exact"]) > 1e-12
                        or abs(float(row["mean_abs_err"]) - per_movie[mid]["mean_abs_err"]) > 1e-12
                    ):
                        exact_match = False

            result["bonds"] = {
                "per_movie": per_movie,
                "overall": overall,
                "score_py_cli": cli_parsed,
                "score_py_stdout": proc.stdout.strip(),
                "score_py_verified": exact_match,
            }
            if not exact_match:
                result["score_py_verified"] = False

        if params_preds is not None:
            truth_csv = pub_path / "examples_kinetics" / "kinetics.csv"
            truth_df = pd.read_csv(truth_csv)
            pred_df = (
                params_preds.copy()
                if isinstance(params_preds, pd.DataFrame)
                else pd.DataFrame(params_preds)
            )
            tmp_params_csv = tmp_path / "params_pred.csv"
            write_params_prediction(tmp_params_csv, pred_df.to_dict(orient="records"))

            metrics = score_params_df(truth_df, pred_df)

            # Per-movie diagnostic breakdown
            merged = truth_df.merge(pred_df, on="movie_id", how="left", suffixes=("", "_pred"))
            per_movie_params: dict[str, dict[str, float]] = {}
            for _, r in merged.iterrows():
                mid = str(r["movie_id"])
                entry: dict[str, float] = {}
                for k, eps in SCORE_EPS.items():
                    if f"{k}_pred" in merged.columns and pd.notna(r[f"{k}_pred"]):
                        t_val = float(r[k])
                        p_val = max(0.0, float(r[f"{k}_pred"]))
                        entry[f"{k}_true"] = t_val
                        entry[f"{k}_pred"] = p_val
                        entry[f"{k}_log10_err"] = float(abs(np.log10((p_val + eps) / (t_val + eps))))
                per_movie_params[mid] = entry

            proc = subprocess.run(
                [sys.executable, str(score_script), "params", str(truth_csv), str(tmp_params_csv)],
                capture_output=True,
                text=True,
                check=True,
            )
            cli_parsed_params = _parse_score_py_params_stdout(proc.stdout)

            # Exact float64 cross-check against public/score.py score_params function
            with contextlib.redirect_stdout(io.StringIO()):
                mod_res = score_mod.score_params(truth_df, pd.read_csv(tmp_params_csv))
            all_row = mod_res[mod_res["group"] == "all"].iloc[0]

            exact_match = bool(metrics) and set(cli_parsed_params.keys()) == set(metrics.keys())
            for k, val in metrics.items():
                param_name = k[: -len("_log10_err")]
                mod_col = f"{param_name}_mean_abs_log10_err"
                mod_val = float(all_row[mod_col])
                cli_val = cli_parsed_params.get(k, -1.0)
                if abs(mod_val - val) > 1e-12 or abs(cli_val - val) > 5e-5:
                    exact_match = False

            result["params"] = {
                "metrics": metrics,
                "per_movie": per_movie_params,
                "score_py_cli": cli_parsed_params,
                "score_py_stdout": proc.stdout.strip(),
                "score_py_verified": exact_match,
            }
            if not exact_match:
                result["score_py_verified"] = False

    return result

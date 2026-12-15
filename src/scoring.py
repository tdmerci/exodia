"""Read-only wrapper around the organizer's `public/score.py` plus validators.

Never modifies `score.py`. Dynamically loads `public/score.py` via `importlib.util`
so parameter and bond scoring match the organizer's arithmetic identically.

CLI usage:
    python -m src.scoring params <answers.csv> <submission.csv> [--public-dir <path>]
    python -m src.scoring bonds <truth_dir> <submission_dir> [--answers <csv>] [--public-dir <path>]
    python -m src.scoring validate <submission_dir> [--public-dir <path>]
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

from src.contracts import BONDS_COLS, PARAM_COLS, SCORE_EPS, resolve_public_dir

_SCORE_MOD_CACHE: dict[Path, ModuleType] = {}


def load_organizer_score_module(public_dir: Path | None = None) -> ModuleType:
    """Dynamically load `<public_dir>/score.py` without modifying it."""
    pub = resolve_public_dir(public_dir)
    score_path = (pub / "score.py").resolve()
    if not score_path.is_file():
        raise FileNotFoundError(f"Organizer score.py not found at {score_path}")

    cached = _SCORE_MOD_CACHE.get(score_path)
    if cached is not None:
        return cached

    spec = importlib.util.spec_from_file_location("organizer_score", score_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module spec for {score_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _SCORE_MOD_CACHE[score_path] = mod
    return mod


def score_params_df(
    answers: pd.DataFrame,
    submission: pd.DataFrame,
    public_dir: Path | None = None,
) -> pd.DataFrame:
    """Delegate parameter scoring directly to organizer `score.py:score_params`."""
    mod = load_organizer_score_module(public_dir)
    return mod.score_params(answers, submission)


def score_bonds_dir(
    truth_dir: Path,
    sub_dir: Path,
    answers: pd.DataFrame | None = None,
    public_dir: Path | None = None,
) -> pd.DataFrame:
    """Delegate directory bond scoring directly to organizer `score.py:score_bonds`."""
    mod = load_organizer_score_module(public_dir)
    return mod.score_bonds(Path(truth_dir), Path(sub_dir), answers)


def score_bonds_arrays(
    bonds_true: np.ndarray, bonds_pred: np.ndarray
) -> dict[str, float]:
    """Compute exact single-movie bond metrics matching `score.py` lines 78-81."""
    t = np.asarray(bonds_true, dtype=np.float64)
    p = np.asarray(bonds_pred, dtype=np.float64)
    if t.shape != p.shape or t.ndim != 1:
        raise ValueError(f"Shape mismatch: bonds_true {t.shape} vs bonds_pred {p.shape}")
    ok = np.isfinite(p)
    n_pos = int(len(t))
    n_ans = int(ok.sum())
    if n_ans == 0:
        return {
            "positions": n_pos,
            "answered": 0,
            "share_exact": float("nan"),
            "mean_abs_err": float("nan"),
        }
    d = np.abs(np.round(p[ok]) - t[ok])
    return {
        "positions": n_pos,
        "answered": n_ans,
        "share_exact": float((d == 0).mean()),
        "mean_abs_err": float(d.mean()),
    }


def score_param_log10_err(
    true_val: float, pred_val: float, param_name: str
) -> float:
    """Compute exact single-parameter abs log10 error matching `score.py` lines 54-55."""
    if param_name not in SCORE_EPS:
        raise ValueError(
            f"Unknown param_name {param_name!r}; expected one of {tuple(SCORE_EPS)}"
        )
    eps = SCORE_EPS[param_name]
    p = max(float(pred_val), 0.0)
    t = float(true_val)
    return float(abs(np.log10((p + eps) / (t + eps))))


def validate_params_df(sub_df: pd.DataFrame, template_csv: Path) -> None:
    """Validate a `params_data.csv` or `params_test.csv` DataFrame against its template."""
    template = pd.read_csv(template_csv)
    expected_cols = list(PARAM_COLS)
    if list(sub_df.columns) != expected_cols:
        raise ValueError(
            f"Expected columns {expected_cols}, got {list(sub_df.columns)}"
        )

    tmpl_ids = template["movie_id"].astype(str).tolist()
    sub_ids = sub_df["movie_id"].astype(str).tolist()
    if len(sub_ids) != len(tmpl_ids):
        raise ValueError(
            f"Row count mismatch: expected {len(tmpl_ids)}, got {len(sub_ids)}"
        )
    if set(sub_ids) != set(tmpl_ids):
        missing = sorted(set(tmpl_ids) - set(sub_ids))
        extra = sorted(set(sub_ids) - set(tmpl_ids))
        raise ValueError(
            f"movie_id set mismatch: missing={missing[:5]}, extra={extra[:5]}"
        )
    if len(set(sub_ids)) != len(sub_ids):
        raise ValueError("Duplicate movie_id entries found")

    for col in PARAM_COLS[1:]:
        vals = pd.to_numeric(sub_df[col], errors="coerce").to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            raise ValueError(f"Column {col!r} contains NaN or non-finite values")
        if np.any(vals < 0.0):
            raise ValueError(f"Column {col!r} contains negative values")


def validate_bonds_df(
    sub_df: pd.DataFrame,
    reference_track_parquet: Path,
    n_max: int | None = None,
) -> None:
    """Validate a single movie's `bonds/<movie_id>.csv` DataFrame against its track parquet."""
    expected_cols = list(BONDS_COLS)
    if list(sub_df.columns) != expected_cols:
        raise ValueError(
            f"Expected columns {expected_cols}, got {list(sub_df.columns)}"
        )

    ref = pd.read_parquet(reference_track_parquet, columns=["track_id", "frame"])
    if len(sub_df) != len(ref):
        raise ValueError(
            f"Row count mismatch for {reference_track_parquet.name}: "
            f"expected {len(ref)}, got {len(sub_df)}"
        )

    bonds_num = pd.to_numeric(sub_df["bonds"], errors="coerce").to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(bonds_num)):
        raise ValueError("Column 'bonds' contains NaN or non-finite values")
    if not np.all(bonds_num == np.floor(bonds_num)):
        raise ValueError("Column 'bonds' must contain integer values")
    if np.any(bonds_num < 1):
        raise ValueError("Column 'bonds' must be >= 1")
    if n_max is not None and np.any(bonds_num > n_max):
        raise ValueError(f"Column 'bonds' exceeds n_max={n_max}")

    sub_keys = sub_df[["track_id", "frame"]].astype(np.int64).sort_values(
        ["track_id", "frame"]
    ).reset_index(drop=True)
    ref_keys = ref[["track_id", "frame"]].astype(np.int64).sort_values(
        ["track_id", "frame"]
    ).reset_index(drop=True)
    if not sub_keys.equals(ref_keys):
        raise ValueError(
            f"(track_id, frame) keys do not match reference {reference_track_parquet.name}"
        )


def _validate_submission_dir(submission_dir: Path, public_dir: Path) -> None:
    """Validate `params_data.csv`, `params_test.csv`, and any present `bonds/*.csv`."""
    for name, tmpl in (
        ("params_data.csv", "submission_template_data.csv"),
        ("params_test.csv", "submission_template_test.csv"),
    ):
        p = submission_dir / name
        if not p.is_file():
            raise FileNotFoundError(f"Missing required submission file: {p}")
        validate_params_df(pd.read_csv(p), public_dir / tmpl)
        print(f"OK: {name}")

    bonds_dir = submission_dir / "bonds"
    if not bonds_dir.is_dir():
        raise FileNotFoundError(f"Missing required bonds directory: {bonds_dir}")

    checked = 0
    for split in ("data", "test"):
        tracks_dir = public_dir / split / "tracks"
        for pq in sorted(tracks_dir.glob("*.parquet")):
            sub_csv = bonds_dir / f"{pq.stem}.csv"
            if not sub_csv.is_file():
                raise FileNotFoundError(f"Missing bonds file: {sub_csv}")
            validate_bonds_df(pd.read_csv(sub_csv), pq)
            checked += 1
    print(f"OK: validated {checked} bond files in {bonds_dir}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Wrapper around organizer score.py and submission validators."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_params = sub.add_parser("params", help="Score parameter CSV via organizer score.py")
    p_params.add_argument("answers", type=Path)
    p_params.add_argument("submission", type=Path)
    p_params.add_argument("--public-dir", type=Path, default=None)

    p_bonds = sub.add_parser("bonds", help="Score bonds folder via organizer score.py")
    p_bonds.add_argument("truth_dir", type=Path)
    p_bonds.add_argument("submission_dir", type=Path)
    p_bonds.add_argument("--answers", type=Path, default=None)
    p_bonds.add_argument("--public-dir", type=Path, default=None)

    p_val = sub.add_parser("validate", help="Validate full submission directory schema")
    p_val.add_argument("submission_dir", type=Path)
    p_val.add_argument("--public-dir", type=Path, default=None)

    args = parser.parse_args(argv)
    pub = resolve_public_dir(args.public_dir)

    if args.cmd == "params":
        res = score_params_df(
            pd.read_csv(args.answers), pd.read_csv(args.submission), public_dir=pub
        )
        with pd.option_context("display.width", 200, "display.max_columns", 30):
            print(res.to_string(index=False))
        return 0

    if args.cmd == "bonds":
        ans = pd.read_csv(args.answers) if args.answers is not None else None
        score_bonds_dir(args.truth_dir, args.submission_dir, ans, public_dir=pub)
        return 0

    if args.cmd == "validate":
        _validate_submission_dir(args.submission_dir, pub)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

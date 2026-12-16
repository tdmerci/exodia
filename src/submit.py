"""Wave 1 (Agent A1) — Validated submission writers for bonds and parameters.

- `format_bonds_df`: map sorted bond predictions back to original parquet row order via
  `movie.orig_order` and return a DataFrame with columns `["track_id", "frame", "bonds"]`.
- `write_movie_bonds`: write `<out_dir>/<movie_id>.csv`, optionally validated against the
  reference parquet with `src.scoring.validate_bonds_df`.
- `write_params_csv`: write `params_data.csv` / `params_test.csv` in exact template row order,
  validated with `src.scoring.validate_params_df`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.contracts import PARAM_COLS, MovieData, ParamEstimate
from src.scoring import validate_bonds_df, validate_params_df


def format_bonds_df(movie: MovieData, bonds_sorted: np.ndarray) -> pd.DataFrame:
    """Restore original parquet row order and format `track_id, frame, bonds`."""
    bonds_sorted = np.asarray(bonds_sorted)
    if bonds_sorted.shape != (movie.n_rows,):
        raise ValueError(f"bonds must have shape ({movie.n_rows},), got {bonds_sorted.shape}")
    out = np.empty(movie.n_rows, dtype=np.int64)
    tid = np.empty(movie.n_rows, dtype=np.int64)
    fr = np.empty(movie.n_rows, dtype=np.int64)
    out[movie.orig_order] = bonds_sorted
    tid[movie.orig_order] = movie.track_id
    fr[movie.orig_order] = movie.frame
    return pd.DataFrame({"track_id": tid, "frame": fr, "bonds": out})


def write_movie_bonds(
    movie: MovieData,
    bonds_sorted: np.ndarray,
    out_dir: Path,
    validate_parquet: Path | None = None,
    n_max: int | None = None,
) -> Path:
    """Write a movie's bond predictions to `<out_dir>/<movie_id>.csv`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = format_bonds_df(movie, bonds_sorted)
    if validate_parquet is not None:
        validate_bonds_df(df, Path(validate_parquet), n_max=n_max)
    path = out_dir / f"{movie.meta.movie_id}.csv"
    df.to_csv(path, index=False)
    return path


def write_params_csv(
    estimates: list[ParamEstimate],
    template_csv: Path | None,
    out_csv: Path,
) -> Path:
    """Write parameter estimates matching `template_csv` schema (row order) and validate.

    With `template_csv=None` (example splits have no template) rows keep the given order.
    """
    rows = {e.movie_id: e for e in estimates}
    if template_csv is not None:
        ids = pd.read_csv(template_csv)["movie_id"].astype(str).tolist()
        missing = [m for m in ids if m not in rows]
        if missing:
            raise ValueError(f"No estimate for {len(missing)} template movies, e.g. {missing[:5]}")
    else:
        ids = [e.movie_id for e in estimates]
    df = pd.DataFrame(
        [{"movie_id": m, "kon": rows[m].kon, "koff": rows[m].koff, "kdig": rows[m].kdig,
          "D_anchor": rows[m].D_anchor} for m in ids],
        columns=list(PARAM_COLS),
    )
    if template_csv is not None:
        validate_params_df(df, Path(template_csv))
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return out_csv

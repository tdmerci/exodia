"""Wave 1 (Agent A1) — Validated submission writers for bonds and parameters.

Expected behavior when implemented:
- `format_bonds_df`: map sorted bond predictions back to original parquet row order
  via `movie.orig_order` and return a DataFrame with columns `["track_id", "frame", "bonds"]`.
- `write_movie_bonds`: write `<out_dir>/<movie_id>.csv` and optionally validate against
  the reference parquet using `src.scoring.validate_bonds_df`.
- `write_params_csv`: write `params_data.csv` or `params_test.csv` matching exact
  template row order and validated via `src.scoring.validate_params_df`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.contracts import MovieData, ParamEstimate, build_cli_parser


def format_bonds_df(movie: MovieData, bonds_sorted: np.ndarray) -> pd.DataFrame:
    """Restore original parquet row order and format `track_id, frame, bonds`."""
    raise NotImplementedError("Wave 1 (A1) stub: implement src.submit.format_bonds_df")


def write_movie_bonds(
    movie: MovieData,
    bonds_sorted: np.ndarray,
    out_dir: Path,
    validate_parquet: Path | None = None,
) -> Path:
    """Write a movie's bond predictions to `<out_dir>/<movie_id>.csv`."""
    raise NotImplementedError("Wave 1 (A1) stub: implement src.submit.write_movie_bonds")


def write_params_csv(
    estimates: list[ParamEstimate],
    template_csv: Path,
    out_csv: Path,
) -> Path:
    """Write parameter estimates matching `template_csv` schema and validate."""
    raise NotImplementedError("Wave 1 (A1) stub: implement src.submit.write_params_csv")


def main(argv: list[str] | None = None) -> int:
    parser = build_cli_parser("Write/validate submission files via src.submit (Wave 1 A1).")
    parser.parse_args(argv)
    raise NotImplementedError("Wave 1 (A1) stub: implement src.submit.main")


if __name__ == "__main__":
    raise SystemExit(main())

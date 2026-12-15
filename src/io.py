"""Wave 1 (Agent A1) — Batched parquet loader and MovieData construction.

Expected behavior when implemented:
- `load_conditions` / `load_movies_table`: read `<public_dir>/conditions.csv` and
  `<public_dir>/<split>/movies.csv` cleanly.
- `load_movie`: load `tracks/<movie_id>.parquet` + metadata from `movies.csv` and
  `conditions.csv` (when `condition_id` is present), sort ascending by
  `["track_id", "frame"]` recording `orig_order`, compute `same_track`, `dframe`,
  `dx_um`, `dy_um`, `r2_um2`, `track_starts`, `track_ends`, `track_ids_unique`,
  `track_censored = (frame[track_ends - 1] >= n_frames - 1)`, and `bonds_true`
  (when `"bonds"` column is present), then call `movie.validate()`.
- `group_tracks_by_length`: map track length `T` -> 1D `int64` array of track indices
  `0..n_tracks-1` for length-batched vectorization.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.contracts import MovieData, build_cli_parser


def load_conditions(public_dir: Path | None = None) -> pd.DataFrame:
    """Load `<public_dir>/conditions.csv` indexed by `condition_id`."""
    raise NotImplementedError("Wave 1 (A1) stub: implement src.io.load_conditions")


def load_movies_table(split: str, public_dir: Path | None = None) -> pd.DataFrame:
    """Load `<public_dir>/<split>/movies.csv` merged with `conditions.csv` when available."""
    raise NotImplementedError("Wave 1 (A1) stub: implement src.io.load_movies_table")


def load_movie(
    movie_id: str, split: str = "data", public_dir: Path | None = None
) -> MovieData:
    """Load a single movie parquet + metadata into a validated `MovieData`."""
    raise NotImplementedError("Wave 1 (A1) stub: implement src.io.load_movie")


def group_tracks_by_length(movie: MovieData) -> dict[int, np.ndarray]:
    """Group track indices `0..movie.n_tracks-1` by exact track length `T`."""
    raise NotImplementedError("Wave 1 (A1) stub: implement src.io.group_tracks_by_length")


def main(argv: list[str] | None = None) -> int:
    parser = build_cli_parser("Inspect/load movies via src.io (Wave 1 A1).")
    parser.parse_args(argv)
    raise NotImplementedError("Wave 1 (A1) stub: implement src.io.main")


if __name__ == "__main__":
    raise SystemExit(main())

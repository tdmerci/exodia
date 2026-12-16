"""Wave 1 (Agent A1) — Batched parquet loader and MovieData construction.

- `load_conditions` / `load_movies_table`: read `<public_dir>/conditions.csv` and
  `<public_dir>/<split>/movies.csv` (merged with conditions when `condition_id` is present).
- `load_movie`: load `tracks/<movie_id>.parquet` + metadata, sort ascending by
  `["track_id", "frame"]` recording `orig_order` (sorted row j came from parquet row
  `orig_order[j]`), compute `same_track`, `dframe`, `dx_um`, `dy_um`, `r2_um2`, track
  offsets, `track_censored = (frame[track_ends - 1] >= n_frames - censor_slack)`,
  `bonds_true` when a `bonds` column exists, then `movie.validate()`.
- `group_tracks_by_length`: track length `T` -> int64 array of track indices.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.contracts import (
    MovieData,
    MovieMeta,
    build_cli_parser,
    resolve_movie_ids,
    resolve_public_dir,
)

_COND_FIELDS = ("particle", "max_multivalency", "rel_particle_conc", "rel_lps_conc",
                "movie_s", "field_um", "noise")


def load_conditions(public_dir: Path | None = None) -> pd.DataFrame:
    """Load `<public_dir>/conditions.csv` indexed by `condition_id`."""
    pub = resolve_public_dir(public_dir)
    return pd.read_csv(pub / "conditions.csv").set_index("condition_id")


def load_movies_table(split: str, public_dir: Path | None = None) -> pd.DataFrame:
    """Load `<public_dir>/<split>/movies.csv` merged with `conditions.csv` when available."""
    pub = resolve_public_dir(public_dir)
    mv = pd.read_csv(pub / split / "movies.csv", dtype={"movie_id": str})
    if "condition_id" in mv.columns:
        cond = load_conditions(pub).reset_index()
        mv = mv.merge(cond, on="condition_id", how="left", suffixes=("", "_cond"))
    return mv


def _none_if_nan(v):
    if v is None:
        return None
    if isinstance(v, float) and np.isnan(v):
        return None
    return v


def load_movie(
    movie_id: str,
    split: str = "data",
    public_dir: Path | None = None,
    censor_slack: int = 2,
) -> MovieData:
    """Load a single movie parquet + metadata into a validated `MovieData`.

    `censor_slack`: a track is right-censored when its last frame is
    `>= n_frames - censor_slack`. Default 2 (not 1): a track whose last observation is the
    second-to-last frame is still on the surface at the end of the movie, it merely blinked
    out. Verified on ground-truth bonds over the three bond-labelled movies — of the 13 tracks
    ending at frame 3598, 0 % end at k = 1, versus 95 % for genuine mid-movie exits, so they
    are censored, not detachments. Slack 3+ starts swallowing real exits. Pass
    `censor_slack=1` to reproduce the `scratch/ceiling_hmm.py` convention exactly.
    """
    pub = resolve_public_dir(public_dir)
    table = load_movies_table(split, pub).set_index("movie_id")
    if movie_id not in table.index:
        raise KeyError(f"{movie_id} not in {split}/movies.csv")
    row = table.loc[movie_id]

    extra = {}
    for f in ("condition_id",) + _COND_FIELDS:
        if f in row.index:
            extra[f] = _none_if_nan(row[f])
    if extra.get("max_multivalency") is not None:
        extra["max_multivalency"] = int(extra["max_multivalency"])
    for f in ("rel_particle_conc", "rel_lps_conc", "movie_s", "field_um"):
        if extra.get(f) is not None:
            extra[f] = float(extra[f])
    meta = MovieMeta(
        movie_id=str(movie_id),
        split=split,
        dt_s=float(row["dt_s"]),
        n_frames=int(row["n_frames"]),
        label_fraction=float(row["label_fraction"]),
        n_tracks=int(row["n_tracks"]),
        **extra,
    )

    df = pd.read_parquet(pub / split / "tracks" / f"{movie_id}.parquet")
    tid_raw = df["track_id"].to_numpy().astype(np.int64)
    fr_raw = df["frame"].to_numpy().astype(np.int32)
    order = np.lexsort((fr_raw, tid_raw)).astype(np.int64)

    tid = tid_raw[order]
    fr = fr_raw[order]
    t = df["t_s"].to_numpy().astype(np.float64)[order]
    x = df["x_um"].to_numpy().astype(np.float64)[order]
    y = df["y_um"].to_numpy().astype(np.float64)[order]
    n = tid.shape[0]

    same = np.zeros(n, dtype=np.bool_)
    if n > 1:
        same[1:] = tid[1:] == tid[:-1]
    dframe = np.zeros(n, dtype=np.int32)
    dx = np.full(n, np.nan)
    dy = np.full(n, np.nan)
    if n > 1:
        dframe[1:] = np.where(same[1:], fr[1:] - fr[:-1], 0)
        dx[1:] = np.where(same[1:], x[1:] - x[:-1], np.nan)
        dy[1:] = np.where(same[1:], y[1:] - y[:-1], np.nan)
    r2 = dx * dx + dy * dy

    starts = np.flatnonzero(~same).astype(np.int64)
    ends = np.r_[starts[1:], n].astype(np.int64)
    censored = (fr[ends - 1] >= meta.n_frames - censor_slack) if n else np.zeros(0, dtype=np.bool_)

    bonds = None
    if "bonds" in df.columns:
        bonds = df["bonds"].to_numpy().astype(np.int32)[order]

    movie = MovieData(
        meta=meta,
        track_id=tid,
        frame=fr,
        t_s=t,
        x_um=x,
        y_um=y,
        same_track=same,
        dframe=dframe,
        dx_um=dx,
        dy_um=dy,
        r2_um2=r2,
        track_starts=starts,
        track_ends=ends,
        track_ids_unique=tid[starts],
        track_censored=np.asarray(censored, dtype=np.bool_),
        orig_order=order,
        bonds_true=bonds,
    )
    movie.validate()
    return movie


def group_tracks_by_length(movie: MovieData) -> dict[int, np.ndarray]:
    """Group track indices `0..movie.n_tracks-1` by exact track length `T`."""
    lengths = movie.track_lengths
    out: dict[int, np.ndarray] = {}
    for T in np.unique(lengths):
        out[int(T)] = np.flatnonzero(lengths == T).astype(np.int64)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = build_cli_parser("Inspect/load movies via src.io (Wave 1 A1).")
    args = parser.parse_args(argv)
    pub = resolve_public_dir(args.public_dir)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for mid in resolve_movie_ids(pub, args.split, args.movies):
        m = load_movie(mid, split=args.split, public_dir=pub)
        rows.append(dict(movie_id=mid, rows=m.n_rows, tracks=m.n_tracks,
                         censored=float(m.track_censored.mean()),
                         gap_steps=float((m.dframe[m.same_track] > 1).mean()),
                         condition_id=m.meta.condition_id, particle=m.meta.particle,
                         n_max=m.meta.max_multivalency))
        print(rows[-1])
    pd.DataFrame(rows).to_csv(args.out / f"io_summary_{args.split}.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

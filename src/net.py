"""Wave 3 (Agent C3) — STEP-style continuous-log-D(t) 1D Dilated ResNet / BiGRU."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.contracts import MovieData, build_cli_parser


class StepRegressorNet:
    """STEP-style 1D dilated ResNet + BiGRU regressing continuous log D(t)."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise NotImplementedError("Wave 3 (C3) stub: implement src.net.StepRegressorNet")


def train_step_net(out_dir: Path, seed: int = 0) -> Path:
    """Train continuous-log-D(t) regressor on calibrated Gillespie simulations."""
    raise NotImplementedError("Wave 3 (C3) stub: implement src.net.train_step_net")


def predict_step_net(
    checkpoint_path: Path, movie: MovieData, d_k: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Predict continuous log D(t) and quantized integer bonds `1..len(d_k)`."""
    raise NotImplementedError("Wave 3 (C3) stub: implement src.net.predict_step_net")


def main(argv: list[str] | None = None) -> int:
    parser = build_cli_parser("Run STEP-style neural segmenter via src.net (Wave 3 C3).")
    parser.parse_args(argv)
    raise NotImplementedError("Wave 3 (C3) stub: implement src.net.main")


if __name__ == "__main__":
    raise SystemExit(main())

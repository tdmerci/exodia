"""Shared pytest fixtures and repo-root path configuration."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.contracts import resolve_public_dir  # noqa: E402


@pytest.fixture(scope="session")
def public_dir() -> Path:
    """Resolved path to the dataset `public/` directory."""
    return resolve_public_dir()

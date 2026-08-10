"""Project-relative path helpers and interpreter resolution."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_python() -> Path:
    env = os.environ.get("SCIA_PYTHON")
    if env:
        return Path(env)
    return Path(sys.executable)


def to_project_rel(path: Path | str, *, root: Path | None = None) -> str:
    """Return a POSIX-ish relative path from project root when possible."""
    root = (root or project_root()).resolve()
    p = Path(path)
    try:
        resolved = p.resolve()
    except OSError:
        resolved = p
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return p.as_posix()


def resolve_from_project(path: Path | str, *, root: Path | None = None) -> Path:
    """Resolve a path; relative paths are rooted at the project root."""
    root = (root or project_root()).resolve()
    p = Path(path)
    if p.is_absolute():
        return p.resolve()
    return (root / p).resolve()

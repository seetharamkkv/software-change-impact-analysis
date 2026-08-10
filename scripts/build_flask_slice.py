#!/usr/bin/env python
"""Build SCIB v0.1 slice for pallets/flask (A6 second corpus)."""

from __future__ import annotations

from pathlib import Path

from scia.bench.samples import build_repo_slice

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    out = ROOT / "data" / "scib" / "v0.1" / "flask"
    manifest = build_repo_slice(
        ROOT / "configs" / "repos" / "flask.yaml",
        project_root=ROOT,
        out_dir=out,
    )
    print(
        f"Built {manifest['n_built']}/{manifest['n_requested']} samples "
        f"({manifest['n_errors']} errors)"
    )
    print(f"Manifest: {out / 'manifest.json'}")


if __name__ == "__main__":
    main()

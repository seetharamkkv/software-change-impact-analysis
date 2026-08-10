#!/usr/bin/env python
"""Build SCIB v0.1 slice for psf/requests."""

from __future__ import annotations

from pathlib import Path

from scia.bench.samples import build_repo_slice

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    manifest = build_repo_slice(
        ROOT / "configs" / "repos" / "requests.yaml",
        project_root=ROOT,
        out_dir=ROOT / "data" / "scib" / "v0.1" / "requests",
    )
    print(
        f"Built {manifest['n_built']}/{manifest['n_requested']} samples "
        f"({manifest['n_errors']} errors)"
    )
    print(f"Manifest: {ROOT / 'data' / 'scib' / 'v0.1' / 'requests' / 'manifest.json'}")


if __name__ == "__main__":
    main()

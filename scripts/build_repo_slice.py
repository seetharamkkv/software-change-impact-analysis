#!/usr/bin/env python
"""Generic SCIB slice builder: python scripts/build_repo_slice.py configs/repos/httpx.yaml"""

from __future__ import annotations

import sys
from pathlib import Path

from scia.bench.samples import build_repo_slice

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: build_repo_slice.py configs/repos/<repo>.yaml")
    cfg = Path(sys.argv[1])
    if not cfg.is_absolute():
        cfg = ROOT / cfg
    manifest = build_repo_slice(cfg, project_root=ROOT)
    print(
        f"Built {manifest['n_built']}/{manifest['n_requested']} "
        f"errors={manifest['n_errors']} repo={manifest['repo_id']}"
    )


if __name__ == "__main__":
    main()

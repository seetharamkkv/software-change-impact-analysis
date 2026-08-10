#!/usr/bin/env python
"""
Behavioral T3: mine behavioral T3 breaks on psf/requests (parent vs child pytest).

"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


from scia.labels.break_mine import (  # noqa: E402
    detect_behavioral_break,
    list_break_candidates,
    save_breaks,
)

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "data" / "repos" / "requests"
OUT = ROOT / "data" / "scib" / "v0.2" / "behavioral_breaks" / "requests.json"
WORK = ROOT / "data" / "repos" / "_worktrees" / "requests_behavioral"
CACHE = ROOT / "data" / "scib" / "v0.2" / "behavioral_breaks" / "pytest_cache"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-commits", type=int, default=30)
    ap.add_argument("--target", type=int, default=8, help="stop after this many breaks")
    ap.add_argument("--since", default="2020-01-01")
    ap.add_argument("--until", default="2024-06-01")
    ap.add_argument("--require-prod-and-tests", action="store_true")
    args = ap.parse_args()

    if not (REPO / ".git").exists():
        raise SystemExit(f"Missing clone: {REPO}")

    cands = list_break_candidates(
        REPO,
        since=args.since,
        until=args.until,
        max_commits=args.max_commits,
        require_prod_and_tests=args.require_prod_and_tests,
    )
    print(f"Candidates: {len(cands)}", flush=True)
    found = []
    for i, sha in enumerate(cands, 1):
        print(f"[{i}/{len(cands)}] probing {sha[:12]}...", flush=True)
        try:
            br = detect_behavioral_break(REPO, sha, work_root=WORK, cache_dir=CACHE)
        except Exception as exc:  # noqa: BLE001
            print(f"  FAIL {exc!r}", flush=True)
            continue
        if br is None:
            print("  no new failures", flush=True)
            continue
        print(
            f"  BREAK n_gold={br.n_gold} nodeids={br.failing_nodeids[:5]}",
            flush=True,
        )
        found.append(br)
        save_breaks(found, OUT)
        if len(found) >= args.target:
            print(f"Reached target={args.target}", flush=True)
            break

    save_breaks(found, OUT)
    print(f"Wrote {len(found)} breaks -> {OUT}", flush=True)


if __name__ == "__main__":
    main()

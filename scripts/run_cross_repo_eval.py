#!/usr/bin/env python
"""Reproduce cross-repo T2 matrix -> experiments/results/cross_repo_t2.json"""

from __future__ import annotations

import json
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    runpy.run_path(str(ROOT / "scripts" / "run_cross_repo_matrix.py"), run_name="__main__")
    src = ROOT / "experiments" / "eval_runs" / "cross_repo_matrix.json"
    if not src.exists():
        src = ROOT / "experiments" / "within_repo" / "cross_repo_t2.json"
    out = ROOT / "experiments" / "results" / "cross_repo_t2.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "task": "T2",
        "protocol": "repo_disjoint_logreg",
        "holdout": "pallets/click",
        "reproduce": "python -u scripts/run_cross_repo_eval.py",
        "results": json.loads(src.read_text(encoding="utf-8")),
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

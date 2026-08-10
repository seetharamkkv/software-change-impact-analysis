#!/usr/bin/env python
"""Reproduce within-repo T2 tables -> experiments/results/within_repo_t2.json"""

from __future__ import annotations

import json
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    runpy.run_path(str(ROOT / "scripts" / "run_within_repo_train.py"), run_name="__main__")
    src = ROOT / "experiments" / "within_repo" / "within_repo_results.json"
    out = ROOT / "experiments" / "results" / "within_repo_t2.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "task": "T2",
        "protocol": "temporal_split",
        "reproduce": "python -u scripts/run_within_repo_eval.py",
        "results": json.loads(src.read_text(encoding="utf-8")),
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

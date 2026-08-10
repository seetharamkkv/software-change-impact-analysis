#!/usr/bin/env python
"""Reproduce behavioral T3 eval -> experiments/results/behavioral_t3.json"""

from __future__ import annotations

import json
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    runpy.run_path(str(ROOT / "scripts" / "run_behavioral_t3_tracks.py"), run_name="__main__")
    src = ROOT / "experiments" / "eval_runs" / "behavioral_t3.json"
    out = ROOT / "experiments" / "results" / "behavioral_t3.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "task": "T3",
        "reproduce": "python -u scripts/run_behavioral_t3_eval.py",
        "results": json.loads(src.read_text(encoding="utf-8")),
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

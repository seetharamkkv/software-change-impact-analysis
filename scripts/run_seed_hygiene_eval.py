#!/usr/bin/env python
"""Reproduce seed hygiene + hard metrics -> experiments/results/seed_hygiene_metrics.json"""

from __future__ import annotations

import json
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    runpy.run_path(str(ROOT / "scripts" / "run_seed_hygiene_metrics.py"), run_name="__main__")
    src = ROOT / "experiments" / "eval_runs" / "seed_hygiene.json"
    out = ROOT / "experiments" / "results" / "seed_hygiene_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "task": "T2",
        "reproduce": "python -u scripts/run_seed_hygiene_eval.py",
        "results": json.loads(src.read_text(encoding="utf-8")),
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

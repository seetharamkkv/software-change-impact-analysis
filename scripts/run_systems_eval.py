#!/usr/bin/env python
"""Reproduce systems latency benches -> experiments/results/systems_latency.json"""

from __future__ import annotations

import json
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    runpy.run_path(str(ROOT / "scripts" / "run_systems_latency.py"), run_name="__main__")
    e4 = ROOT / "experiments" / "eval_runs" / "systems_latency.json"
    c6 = ROOT / "experiments" / "systems" / "systems_bench.json"
    out = ROOT / "experiments" / "results" / "systems_latency.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "reproduce": "python -u scripts/run_systems_eval.py",
        "real_and_synth10k": json.loads(e4.read_text(encoding="utf-8")),
        "synth_scale_sweep": json.loads(c6.read_text(encoding="utf-8")) if c6.exists() else None,
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

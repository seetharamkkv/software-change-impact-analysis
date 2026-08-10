#!/usr/bin/env python
"""Reproduce evidence faithfulness audit -> experiments/results/evidence_faithfulness.json"""

from __future__ import annotations

import json
import runpy
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    runpy.run_path(str(ROOT / "scripts" / "run_evidence_faithfulness.py"), run_name="__main__")
    src = ROOT / "experiments" / "eval_runs" / "evidence_audit.json"
    out = ROOT / "experiments" / "results" / "evidence_faithfulness.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "reproduce": "python -u scripts/run_evidence_audit.py",
        "results": json.loads(src.read_text(encoding="utf-8")),
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    dump_src = ROOT / "experiments" / "eval_runs" / "evidence_dump"
    dump_dst = ROOT / "experiments" / "results" / "evidence_bundles"
    if dump_src.exists():
        if dump_dst.exists():
            shutil.rmtree(dump_dst)
        shutil.copytree(dump_src, dump_dst)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

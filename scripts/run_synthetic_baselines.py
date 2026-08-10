#!/usr/bin/env python
"""Run B0–B4 on the synthetic SCIB sample and write results."""

from __future__ import annotations

import json
from pathlib import Path

from scia.bench.synthetic import build_synthetic
from scia.graph.snapshot import build_snapshot
from scia.models.baselines import run_baselines_b0_b4
from scia.schemas import TaskId

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "baselines" / "synthetic_baselines.json"


def main() -> None:
    repo = ROOT / "data" / "fixtures" / "synthetic_repo"
    data = ROOT / "data" / "scib" / "v0.1" / "synthetic"
    sample = build_synthetic(repo_dir=repo, out_dir=data, recreate_repo=True)
    tables = build_snapshot(repo, sample.parent_sha, work_dir=data / "eval_tree")
    rows = []
    for task in (TaskId.T3_TEST_FAILURE, TaskId.T4_COMPONENT_IMPACT):
        for r in run_baselines_b0_b4(sample, tables.entities, tables.edges, task=task):
            rows.append(
                {
                    "name": r.name,
                    "task": r.task,
                    "pr_auc": r.pr_auc,
                    "recall_at_k": r.recall_at_k,
                    "precision_at_k": r.precision_at_k,
                    "n_pos": r.n_pos,
                    "n_cand": r.n_cand,
                }
            )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Wrote {OUT}")
    for row in rows:
        print(
            f"{row['task']:3} {row['name']:28} "
            f"PR-AUC={row['pr_auc']} R@3={row['recall_at_k'].get(3)}"
        )


if __name__ == "__main__":
    main()

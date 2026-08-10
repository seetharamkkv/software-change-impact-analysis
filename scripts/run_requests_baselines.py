#!/usr/bin/env python
"""Run B0–B4 over the requests SCIB slice (per-task macro averages)."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

from scia.models.baselines import run_baselines_b0_b4
from scia.schemas import Sample, TaskId

ROOT = Path(__file__).resolve().parents[1]
SLICE = ROOT / "data" / "scib" / "v0.1" / "requests"
OUT = ROOT / "experiments" / "baselines" / "requests_baselines.json"


def main() -> None:
    sample_files = sorted((SLICE / "samples").glob("*.json"))
    if not sample_files:
        raise SystemExit(f"No samples in {SLICE / 'samples'}")

    # aggregate metric lists per (baseline, task)
    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)

    for path in sample_files:
        sample = Sample.model_validate_json(path.read_text(encoding="utf-8"))
        snap = Path(sample.feature_refs.entity_table).parent
        entities = pd.read_parquet(snap / "entities.parquet")
        edges = pd.read_parquet(snap / "edges.parquet")
        for task in (TaskId.T1_STRUCTURAL, TaskId.T2_COCHANGE, TaskId.T3_TEST_FAILURE):
            # skip tasks with no positives
            label = next((l for l in sample.labels if l.task == task), None)
            if label is None or not label.positives:
                continue
            for r in run_baselines_b0_b4(sample, entities, edges, task=task, ks=[1, 3, 5, 10]):
                buckets[(r.name, r.task)].append(
                    {
                        "sample_id": sample.sample_id,
                        "pr_auc": r.pr_auc,
                        "recall_at_3": r.recall_at_k.get(3),
                        "recall_at_10": r.recall_at_k.get(10),
                        "n_pos": r.n_pos,
                        "n_cand": r.n_cand,
                    }
                )

    summary = []
    for (name, task), rows in sorted(buckets.items()):
        prs = [r["pr_auc"] for r in rows if r["pr_auc"] is not None]
        r3 = [r["recall_at_3"] for r in rows if r["recall_at_3"] is not None]
        summary.append(
            {
                "name": name,
                "task": task,
                "n_samples": len(rows),
                "mean_pr_auc": sum(prs) / len(prs) if prs else None,
                "mean_recall_at_3": sum(r3) / len(r3) if r3 else None,
            }
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps({"summary": summary, "per_sample_counts": {f"{k[0]}|{k[1]}": len(v) for k, v in buckets.items()}}, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {OUT}")
    for row in summary:
        print(
            f"{row['task']:3} {row['name']:28} "
            f"n={row['n_samples']:3} PR-AUC={row['mean_pr_auc']} R@3={row['mean_recall_at_3']}"
        )


if __name__ == "__main__":
    main()

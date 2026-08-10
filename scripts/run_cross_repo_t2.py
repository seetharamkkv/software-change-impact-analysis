#!/usr/bin/env python
"""
Cross-repo T2 evaluation: train on requests ↔ test on flask (and reverse).

"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd


from scia.features.dataset import build_tabular_datasets  # noqa: E402
from scia.models.cross_repo import run_cross_repo_transfer  # noqa: E402
from scia.schemas import TaskId  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "within_repo"
DATA = OUT / "datasets"


def _load_corpus(manifest: dict, corpus: str) -> tuple[pd.DataFrame, list[str]]:
    meta = manifest["tasks"]["T2"][corpus]
    frame = pd.read_parquet(meta["path"])
    return frame, list(meta["feature_cols"])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("Building / refreshing within-repo datasets (incl. flask)...", flush=True)
    manifest = build_tabular_datasets(
        project_root=ROOT,
        out_dir=DATA,
        tasks=[TaskId.T1_STRUCTURAL, TaskId.T2_COCHANGE, TaskId.T3_TEST_FAILURE],
    )
    if "flask" not in manifest.get("tasks", {}).get("T2", {}):
        raise SystemExit(
            "flask T2 dataset missing; build the flask slice first:\n"
            "  python scripts/build_flask_slice.py"
        )
    if "requests" not in manifest["tasks"]["T2"]:
        raise SystemExit("requests T2 dataset missing")

    req, req_cols = _load_corpus(manifest, "requests")
    flask, flask_cols = _load_corpus(manifest, "flask")
    cols = sorted(set(req_cols) & set(flask_cols))

    runs = [
        run_cross_repo_transfer(
            req, flask, cols, train_repo="requests", test_repo="flask", task="T2"
        ),
        run_cross_repo_transfer(
            flask, req, cols, train_repo="flask", test_repo="requests", task="T2"
        ),
    ]

    # Within-repo temporal references (train=earlier, test=later) for gap table
    from scia.models.train_eval import run_tabular_suite

    within = {
        "requests": run_tabular_suite(req, req_cols, task="requests:T2:within"),
        "flask": run_tabular_suite(flask, flask_cols, task="flask:T2:within"),
    }

    payload = {
        "task": "T2",
        "feature_cols": cols,
        "cross_repo": runs,
        "within_repo": {
            k: {
                "n_test_samples": v.get("n_test_samples"),
                "metrics": [m for m in v.get("metrics", []) if m.get("split") == "test"],
            }
            for k, v in within.items()
        },
    }
    out_json = OUT / "cross_repo_t2.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWrote {out_json}", flush=True)
    for run in runs:
        print(f"\n{run['train_repo']} -> {run['test_repo']}", flush=True)
        for m in run.get("metrics", []):
            print(
                f"  {m['name']:16} PR-AUC={m['mean_pr_auc']} R@3={m['mean_recall_at_3']} "
                f"n={m['n_samples']}",
                flush=True,
            )


def _write_md(payload: dict, path: Path) -> None:
    lines = [
        "# Cross-repo T2 evaluation",
        "",
        "Train on one repository's full T2 matrix; evaluate ranking on the other (repo-disjoint).",
        "",
        "## Cross-repo",
        "",
        "| Train | Test | Model | PR-AUC | R@3 | N samples |",
        "| | | | ---: | ---: | ---: |",
    ]
    for run in payload["cross_repo"]:
        for m in run.get("metrics", []):
            lines.append(
                f"| {run['train_repo']} | {run['test_repo']} | {m['name']} | "
                f"{m['mean_pr_auc']} | {m['mean_recall_at_3']} | {m['n_samples']} |"
            )
    lines.extend(
        [
            "",
            "## Within-repo temporal (test fold, for gap)",
            "",
            "| Corpus | Model | PR-AUC | R@3 | N |",
            "| | | ---: | ---: | ---: |",
        ]
    )
    for corpus, block in payload.get("within_repo", {}).items():
        for m in block.get("metrics", []):
            lines.append(
                f"| {corpus} | {m['name']} | {m['mean_pr_auc']} | "
                f"{m['mean_recall_at_3']} | {m['n_samples']} |"
            )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Primary generalization claim requires this table (not within-repo alone).",
            "- T2 labels are observational bronze co-change.",
            "- Path/name features may transfer spuriously across similar library layouts.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

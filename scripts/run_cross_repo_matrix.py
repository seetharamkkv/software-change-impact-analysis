#!/usr/bin/env python
"""
Multi-repo T2 transfer matrix (cross-repo matrix).

Trains on each corpus, evaluates on every other corpus.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd


from scia.features.dataset import (  # noqa: E402
    _load_samples,
    build_task_dataset,
    ensure_history_index,
)
from scia.features.matrix import FEATURE_ALLOWLIST  # noqa: E402
from scia.models.cross_repo import run_cross_repo_transfer  # noqa: E402
from scia.schemas import TaskId  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "eval_runs"

CORPORA = [
    ("requests", "psf/requests", ROOT / "data/scib/v0.1/requests/samples", ROOT / "data/repos/requests"),
    ("flask", "pallets/flask", ROOT / "data/scib/v0.1/flask/samples", ROOT / "data/repos/flask"),
    ("httpx", "encode/httpx", ROOT / "data/scib/v0.1/httpx/samples", ROOT / "data/repos/httpx"),
    ("click", "pallets/click", ROOT / "data/scib/v0.1/click/samples", ROOT / "data/repos/click"),
]


def _frame_for(name: str, repo_id: str, samples_dir: Path, repo: Path) -> pd.DataFrame | None:
    if not samples_dir.exists():
        return None
    samples = _load_samples(samples_dir)
    hist = {}
    if repo.exists() and (repo / ".git").exists():
        hist[repo_id] = ensure_history_index(repo, OUT / "history" / f"{name}_commits.json")
    matrix = build_task_dataset(samples, task=TaskId.T2_COCHANGE, history_by_repo=hist)
    return matrix.frame if not matrix.frame.empty else None


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frames: dict[str, pd.DataFrame] = {}
    for name, repo_id, samples_dir, repo in CORPORA:
        print(f"Building T2 matrix: {name}", flush=True)
        fr = _frame_for(name, repo_id, samples_dir, repo)
        if fr is None:
            print(f"  skip {name}", flush=True)
            continue
        frames[name] = fr
        print(f"  rows={len(fr)} samples={fr.sample_id.nunique()} pos={int(fr.y.sum())}", flush=True)

    names = list(frames)
    cols = sorted(
        set.intersection(*[{c for c in fr.columns if c in FEATURE_ALLOWLIST} for fr in frames.values()])
    )
    runs = []
    for train in names:
        for test in names:
            if train == test:
                continue
            print(f"Transfer {train} -> {test}", flush=True)
            runs.append(
                run_cross_repo_transfer(
                    frames[train],
                    frames[test],
                    cols,
                    train_repo=train,
                    test_repo=test,
                    task="T2",
                )
            )

    payload = {"task": "T2", "corpora": names, "feature_cols": cols, "runs": runs}
    out_json = OUT / "cross_repo_matrix.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()

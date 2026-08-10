#!/usr/bin/env python
"""Evaluate T3 on behavioral tracks vs mutation track; write behavioral T3 report."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd


from scia.features.dataset import _load_samples, build_task_dataset, ensure_history_index  # noqa: E402
from scia.features.matrix import FEATURE_ALLOWLIST  # noqa: E402
from scia.models.train_eval import run_tabular_suite  # noqa: E402
from scia.schemas import TaskId  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "eval_runs"


def _corr_reach(frame: pd.DataFrame) -> dict:
    if frame.empty or "reachable_k1" not in frame.columns:
        return {}
    y = frame["y"]
    k1 = frame["reachable_k1"]
    return {
        "corr_reachable_k1_y": float(k1.corr(y)) if y.nunique() > 1 else None,
        "p_y1_given_k1_1": float(y[k1 == 1].mean()) if (k1 == 1).any() else None,
        "p_y1_given_k1_0": float(y[k1 == 0].mean()) if (k1 == 0).any() else None,
        "n_rows": int(len(frame)),
        "n_pos": int(y.sum()),
        "n_samples": int(frame["sample_id"].nunique()),
    }


def eval_corpus(name: str, samples_dir: Path, hist_repo: Path | None, hist_key: str) -> dict:
    samples = _load_samples(samples_dir)
    if not samples:
        return {"name": name, "error": "no_samples"}
    history = {}
    if hist_repo and (hist_repo / ".git").exists():
        history[hist_key] = ensure_history_index(
            hist_repo, OUT / "history" / f"{name}_commits.json"
        )
    # remap synthetic behavioral repo_ids for history miss - OK empty
    matrix = build_task_dataset(samples, task=TaskId.T3_TEST_FAILURE, history_by_repo=history)
    if matrix.frame.empty:
        return {"name": name, "error": "empty_matrix"}
    cols = [c for c in matrix.feature_cols if c in FEATURE_ALLOWLIST]
    suite = run_tabular_suite(matrix.frame, cols, task=f"{name}:T3")
    return {
        "name": name,
        "structure_stats": _corr_reach(matrix.frame),
        "metrics": [m for m in suite.get("metrics", []) if m.get("split") in {"test", "all", "val"}],
        "n_train_samples": suite.get("n_train_samples"),
        "n_test_samples": suite.get("n_test_samples"),
        "note": suite.get("note"),
        "error": suite.get("error"),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tracks = [
        (
            "synthetic_behavioral",
            ROOT / "data" / "scib" / "v0.2" / "synthetic_behavioral" / "samples",
            None,
            "",
        ),
        (
            "requests_mutation_v01",
            ROOT / "data" / "scib" / "v0.1" / "requests" / "samples",
            ROOT / "data" / "repos" / "requests",
            "psf/requests",
        ),
        (
            "requests_behavioral_v02",
            ROOT / "data" / "scib" / "v0.2" / "requests_behavioral" / "samples",
            ROOT / "data" / "repos" / "requests",
            "psf/requests",
        ),
    ]
    results = {"tracks": []}
    for name, path, repo, key in tracks:
        if not path.exists():
            print(f"skip missing {name}", flush=True)
            continue
        print(f"eval {name}", flush=True)
        row = eval_corpus(name, path, repo, key)
        results["tracks"].append(row)
        stats = row.get("structure_stats") or {}
        print(f"  structure {stats}", flush=True)
        for m in row.get("metrics", []):
            if m.get("split") in {"test", "all"}:
                print(
                    f"  {m['name']} split={m['split']} PR-AUC={m.get('mean_pr_auc')} "
                    f"R@3={m.get('mean_recall_at_3')} n={m.get('n_samples')}",
                    flush=True,
                )

    out_json = OUT / "behavioral_t3.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {out_json}", flush=True)


def _write_md(results: dict, path: Path) -> None:
    lines = [
        "# Behavioral T3 evaluation",
        "",
        "Mutation track kept for comparison; behavioral tracks use observed failures.",
        "",
        "| Track | N samples | N pos | corr(k1,y) | P(y=1\\|k1=0) | Best test PR-AUC |",
        "| | ---: | ---: | ---: | ---: | ---: |",
    ]
    for t in results["tracks"]:
        st = t.get("structure_stats") or {}
        best = None
        for m in t.get("metrics", []):
            if m.get("split") in {"test", "all"} and m.get("mean_pr_auc") is not None:
                if best is None or m["mean_pr_auc"] > best:
                    best = m["mean_pr_auc"]
        lines.append(
            f"| {t.get('name')} | {st.get('n_samples')} | {st.get('n_pos')} | "
            f"{st.get('corr_reachable_k1_y')} | {st.get('p_y1_given_k1_0')} | {best} |"
        )
    lines.extend(
        [
            "",
            "## Pass criterion",
            "",
            "- Behavioral primary track should have \(P(y=1\\mid k_1=0)\) **> 0** "
            "(unlike mutation-gold circularity).",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

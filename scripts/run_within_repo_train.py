#!/usr/bin/env python
"""Within-repo train: build datasets, train LogReg/GBDT, ablations, calibration."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scia.features.dataset import build_tabular_datasets
from scia.features.matrix import FEATURE_GROUPS
from scia.models.train_eval import run_tabular_suite
from scia.paths import to_project_rel

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "within_repo"
DATA = OUT / "datasets"

# Features that duplicate the T1 reachability label definition.
T1_CIRCULAR_FEATURES = frozenset(
    {"reachable_k1", "reachable_k2", "reachable_k3", "min_hops"}
)

ABLATIONS = {
    "full": ["structure", "history", "test"],
    "structure_only": ["structure"],
    "no_structure": ["history", "test"],
    "no_history": ["structure", "test"],
    "no_test": ["structure", "history"],
}


def _cols_for_groups(groups: list[str], available: list[str]) -> list[str]:
    wanted = []
    for g in groups:
        wanted.extend(FEATURE_GROUPS[g])
    return [c for c in available if c in set(wanted)]


def _relativize_manifest(manifest: dict) -> dict:
    """Rewrite absolute parquet paths in the dataset manifest to project-relative."""
    tasks = manifest.get("tasks", {})
    for task_map in tasks.values():
        if not isinstance(task_map, dict):
            continue
        for meta in task_map.values():
            if isinstance(meta, dict) and meta.get("path"):
                meta["path"] = to_project_rel(meta["path"], root=ROOT)
    return manifest


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("Building within-repo datasets...", flush=True)
    manifest = _relativize_manifest(build_tabular_datasets(project_root=ROOT, out_dir=DATA))

    all_results = {"datasets": manifest, "runs": []}

    # T1 is definitional reachability; do not train ML that includes reachable_k*/min_hops.
    plan = [
        ("synthetic", "T3"),
        ("requests", "T2"),
        ("requests", "T3"),
    ]

    for corpus, task in plan:
        meta = manifest.get("tasks", {}).get(task, {}).get(corpus)
        if not meta:
            print(f"skip missing {corpus}/{task}", flush=True)
            continue
        frame = pd.read_parquet(ROOT / meta["path"] if not Path(meta["path"]).is_absolute() else meta["path"])
        feature_cols = meta["feature_cols"]
        print(f"\n{corpus} {task} full features", flush=True)
        result = run_tabular_suite(frame, feature_cols, task=f"{corpus}:{task}", fit_mlp_model=False)
        result["corpus"] = corpus
        result["task_id"] = task
        result["ablation"] = "full"
        all_results["runs"].append(result)
        _print_test_metrics(result)

        if corpus == "requests" and task in {"T2", "T3"}:
            for ab_name, groups in ABLATIONS.items():
                if ab_name == "full":
                    continue
                cols = _cols_for_groups(groups, feature_cols)
                if len(cols) < 2:
                    continue
                print(f"ablation {ab_name} ({len(cols)} feats)", flush=True)
                ab = run_tabular_suite(frame, cols, task=f"{corpus}:{task}:{ab_name}")
                ab["corpus"] = corpus
                ab["task_id"] = task
                ab["ablation"] = ab_name
                all_results["runs"].append(ab)
                _print_test_metrics(ab)

    # Optional T1 diagnostic: heuristic only, or ML without circular reachability features.
    t1_meta = manifest.get("tasks", {}).get("T1", {}).get("requests")
    if t1_meta:
        frame = pd.read_parquet(
            ROOT / t1_meta["path"] if not Path(t1_meta["path"]).is_absolute() else t1_meta["path"]
        )
        cols = [c for c in t1_meta["feature_cols"] if c not in T1_CIRCULAR_FEATURES]
        print("\nrequests T1 non-circular features (diagnostic)", flush=True)
        result = run_tabular_suite(frame, cols, task="requests:T1:noncircular", fit_mlp_model=False)
        result["corpus"] = "requests"
        result["task_id"] = "T1"
        result["ablation"] = "noncircular"
        result["note"] = "T1 label is definitional k-hop; ML excludes reachable_k*/min_hops"
        all_results["runs"].append(result)
        _print_test_metrics(result)

    out_path = OUT / "within_repo_results.json"
    out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path}", flush=True)


def _print_test_metrics(result: dict) -> None:
    if result.get("error"):
        print("  ERROR", result["error"], flush=True)
        return
    if result.get("note"):
        print(f"  note: {result['note']}", flush=True)
    for m in result.get("metrics", []):
        if m["split"] not in {"test", "all"}:
            continue
        print(
            f"  {m['name']:22} PR-AUC={m['mean_pr_auc']} R@3={m['mean_recall_at_3']} "
            f"n={m['n_samples']} split={m['split']}",
            flush=True,
        )
    cal = result.get("calibration") or {}
    if cal.get("calibrated"):
        print(
            f"  calibration ECE raw={cal.get('raw', {}).get('ece')} "
            f"cal={cal['calibrated'].get('ece')}",
            flush=True,
        )
    abst = result.get("abstention") or {}
    if abst:
        print(
            f"  abstention thr={abst.get('threshold')} cov={abst.get('coverage')} "
            f"risk={abst.get('risk')} tuned_on={abst.get('tuned_on')}",
            flush=True,
        )


if __name__ == "__main__":
    main()

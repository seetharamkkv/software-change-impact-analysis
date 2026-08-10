"""Build within-repo tabular datasets from SCIB sample directories."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scia.features.matrix import MatrixBuildResult, build_sample_matrix, stack_matrices
from scia.history.cochange_index import (
    build_commit_index,
    load_commit_index,
    save_commit_index,
)
from scia.paths import resolve_from_project, to_project_rel
from scia.schemas import Sample, TaskId


def _load_samples(samples_dir: Path) -> list[Sample]:
    if (samples_dir / "sample.json").exists():
        return [Sample.model_validate_json((samples_dir / "sample.json").read_text(encoding="utf-8"))]
    files = sorted(samples_dir.glob("*.json"))
    return [Sample.model_validate_json(p.read_text(encoding="utf-8")) for p in files]


def ensure_history_index(repo: Path, cache_path: Path) -> list:
    if cache_path.exists():
        return load_commit_index(cache_path)
    records = build_commit_index(repo)
    save_commit_index(records, cache_path)
    return records


def build_task_dataset(
    samples: list[Sample],
    *,
    task: TaskId,
    history_by_repo: dict[str, list] | None = None,
    include_groups: set[str] | None = None,
) -> MatrixBuildResult:
    parts: list[MatrixBuildResult] = []
    history_by_repo = history_by_repo or {}
    missing = 0
    for sample in samples:
        if not sample.feature_refs.entity_table or not sample.feature_refs.edge_table:
            missing += 1
            continue
        ent_path = resolve_from_project(sample.feature_refs.entity_table)
        edge_path = resolve_from_project(sample.feature_refs.edge_table)
        if not ent_path.exists() or not edge_path.exists():
            missing += 1
            continue
        entities = pd.read_parquet(ent_path)
        edges = pd.read_parquet(edge_path)
        hist = history_by_repo.get(sample.repo_id)
        parts.append(
            build_sample_matrix(
                sample,
                entities,
                edges,
                hist,
                task,
                include_groups=include_groups,
            )
        )
    if missing and not parts:
        raise FileNotFoundError(
            f"no usable parquet refs for task={task.value}; missing_or_absent={missing}"
        )
    return stack_matrices(parts)


def build_tabular_datasets(
    *,
    project_root: Path,
    out_dir: Path,
    tasks: list[TaskId] | None = None,
) -> dict:
    tasks = tasks or [
        TaskId.T1_STRUCTURAL,
        TaskId.T2_COCHANGE,
        TaskId.T3_TEST_FAILURE,
    ]
    out_dir.mkdir(parents=True, exist_ok=True)

    syn_dir = project_root / "data" / "scib" / "v0.1" / "synthetic"
    req_dir = project_root / "data" / "scib" / "v0.1" / "requests" / "samples"
    flask_dir = project_root / "data" / "scib" / "v0.1" / "flask" / "samples"
    syn_repo = project_root / "data" / "fixtures" / "synthetic_repo"
    req_repo = project_root / "data" / "repos" / "requests"
    flask_repo = project_root / "data" / "repos" / "flask"

    samples: list[Sample] = []
    if syn_dir.exists():
        samples.extend(_load_samples(syn_dir))
    if req_dir.exists():
        samples.extend(_load_samples(req_dir))
    if flask_dir.exists():
        samples.extend(_load_samples(flask_dir))

    history_by_repo: dict[str, list] = {}
    hist_cache = out_dir / "history"
    if syn_repo.exists() and (syn_repo / ".git").exists():
        history_by_repo["synthetic/fixture"] = ensure_history_index(
            syn_repo, hist_cache / "synthetic_commits.json"
        )
    if req_repo.exists() and (req_repo / ".git").exists():
        history_by_repo["psf/requests"] = ensure_history_index(
            req_repo, hist_cache / "requests_commits.json"
        )
    if flask_repo.exists() and (flask_repo / ".git").exists():
        history_by_repo["pallets/flask"] = ensure_history_index(
            flask_repo, hist_cache / "flask_commits.json"
        )

    corpus_preds = [
        ("all", lambda s: True),
        ("synthetic", lambda s: s.repo_id.startswith("synthetic")),
        ("requests", lambda s: s.repo_id == "psf/requests"),
        ("flask", lambda s: s.repo_id == "pallets/flask"),
    ]

    manifest = {"tasks": {}, "n_samples": len(samples)}
    for task in tasks:
        for corpus_name, pred in corpus_preds:
            subset = [s for s in samples if pred(s)]
            if not subset:
                continue
            matrix = build_task_dataset(subset, task=task, history_by_repo=history_by_repo)
            if matrix.frame.empty:
                continue
            path = out_dir / f"{corpus_name}_{task.value}.parquet"
            matrix.frame.to_parquet(path, index=False)
            manifest["tasks"].setdefault(task.value, {})[corpus_name] = {
                "path": to_project_rel(path, root=project_root),
                "n_rows": int(len(matrix.frame)),
                "n_samples": int(matrix.frame["sample_id"].nunique()),
                "n_pos": int(matrix.frame["y"].sum()),
                "feature_cols": matrix.feature_cols,
            }
            print(
                f"{corpus_name} {task.value}: rows={len(matrix.frame)} "
                f"samples={matrix.frame['sample_id'].nunique()} pos={matrix.frame['y'].sum()}"
            )

    # Ablation feature sets metadata
    manifest["feature_groups"] = {
        "full": ["structure", "history", "test"],
        "structure_only": ["structure"],
        "no_structure": ["history", "test"],
        "no_history": ["structure", "test"],
        "no_test": ["structure", "history"],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest

"""Change-candidate pointwise feature matrix (within-repo tabular)."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd

from scia.features.temporal import FORBIDDEN_FEATURE_KEYS, assert_feature_allowlist
from scia.history.cochange_index import CommitRecord, make_history_view
from scia.labels.structural import build_digraph
from scia.schemas import Sample, TaskId

FEATURE_ALLOWLIST = frozenset(
    {
        # structural
        "reachable_k1",
        "reachable_k2",
        "reachable_k3",
        "min_hops",
        "cand_deg",
        "seed_max_deg",
        "same_path",
        "same_dir",
        "n_seeds",
        "n_changed_paths",
        # historical
        "cochange_count",
        "cochange_cond",
        "cochange_recency_days",
        "path_churn",
        # test / type
        "is_test",
        "tests_edge_to_seed",
        "n_tests_edges",
        # change/diff
        "cand_in_changed_paths",
        "seed_overlap_name",
    }
)

FEATURE_GROUPS = {
    "structure": [
        "reachable_k1",
        "reachable_k2",
        "reachable_k3",
        "min_hops",
        "cand_deg",
        "seed_max_deg",
        "same_path",
        "same_dir",
        "n_seeds",
        "n_changed_paths",
        "cand_in_changed_paths",
        "seed_overlap_name",
    ],
    "history": [
        "cochange_count",
        "cochange_cond",
        "cochange_recency_days",
        "path_churn",
    ],
    "test": [
        "is_test",
        "tests_edge_to_seed",
        "n_tests_edges",
    ],
}


@dataclass
class MatrixBuildResult:
    frame: pd.DataFrame
    feature_cols: list[str]


def _undirected_graph(edges: pd.DataFrame) -> nx.Graph:
    g = build_digraph(edges, edge_types={"imports", "calls", "defines", "contains", "tests"})
    return g.to_undirected()


def _candidate_ids_for_task(sample: Sample, task: TaskId) -> list[str]:
    if task == TaskId.T3_TEST_FAILURE:
        return [c.entity_id for c in sample.candidates if c.kind == "test"]
    if task == TaskId.T4_COMPONENT_IMPACT:
        return [c.entity_id for c in sample.candidates if c.kind != "test"]
    return [c.entity_id for c in sample.candidates]


def _label_map(sample: Sample, task: TaskId) -> dict[str, int]:
    label = next((l for l in sample.labels if l.task == task), None)
    if label is None:
        return {}
    pos = set(label.positives)
    out = {}
    for cid in _candidate_ids_for_task(sample, task):
        out[cid] = 1 if cid in pos else 0
    return out


def build_sample_matrix(
    sample: Sample,
    entities: pd.DataFrame,
    edges: pd.DataFrame,
    history: list[CommitRecord] | None,
    task: TaskId,
    *,
    include_groups: set[str] | None = None,
) -> MatrixBuildResult:
    """Build one row per candidate for a sample/task."""
    include_groups = include_groups or {"structure", "history", "test"}
    ymap = _label_map(sample, task)
    if not ymap:
        return MatrixBuildResult(frame=pd.DataFrame(), feature_cols=[])

    seed_ids = [
        e.entity_id
        for e in sample.changed_entities
        if e.kind in {"function", "method", "module", "class"}
    ]
    seed_paths = {e.path for e in sample.changed_entities}
    changed_paths = set(sample.changed_paths)

    g = _undirected_graph(edges)
    # precompute distances from seeds
    dist: dict[str, int] = {}
    for s in seed_ids:
        if s not in g:
            continue
        for node, d in nx.single_source_shortest_path_length(g, s, cutoff=3).items():
            if node not in dist or d < dist[node]:
                dist[node] = d

    deg = dict(g.degree())
    seed_max_deg = float(max((deg.get(s, 0) for s in seed_ids), default=0))

    # tests edges to seeds
    tests_to_seed: set[str] = set()
    n_tests_edge: dict[str, int] = {}
    if not edges.empty:
        te = edges[edges["edge_type"] == "tests"]
        if not te.empty and seed_ids:
            hit = te[te["dst_id"].isin(seed_ids)]
            tests_to_seed = set(hit["src_id"].tolist())
        if not te.empty:
            n_tests_edge = te["src_id"].value_counts().to_dict()

    ent = entities.drop_duplicates(subset=["entity_id"]).set_index("entity_id", drop=False)
    hist_view = None
    if history is not None and "history" in include_groups:
        hist_view = make_history_view(
            history,
            max_timestamp=sample.timestamp_unix,
            max_sha=sample.parent_sha,
        )

    seed_names = {e.qualname.rsplit(".", 1)[-1] for e in sample.changed_entities}

    rows = []
    for cid, y in ymap.items():
        if cid not in ent.index:
            continue
        row_e = ent.loc[cid]
        if isinstance(row_e, pd.DataFrame):
            row_e = row_e.iloc[0]
        path = str(row_e["path"])
        hops = dist.get(cid, 99)
        feats: dict[str, float] = {
            "reachable_k1": float(hops <= 1),
            "reachable_k2": float(hops <= 2),
            "reachable_k3": float(hops <= 3),
            "min_hops": float(hops if hops < 99 else -1),
            "cand_deg": float(deg.get(cid, 0)),
            "seed_max_deg": seed_max_deg,
            "same_path": float(path in seed_paths),
            "same_dir": float(any(path.rsplit("/", 1)[0] == sp.rsplit("/", 1)[0] for sp in seed_paths)),
            "n_seeds": float(len(seed_ids)),
            "n_changed_paths": float(len(changed_paths)),
            "cand_in_changed_paths": float(path in changed_paths),
            "seed_overlap_name": float(row_e["name"] in seed_names),
            "is_test": float(row_e["kind"] == "test"),
            "tests_edge_to_seed": float(cid in tests_to_seed),
            "n_tests_edges": float(n_tests_edge.get(cid, 0)),
            "cochange_count": 0.0,
            "cochange_cond": 0.0,
            "cochange_recency_days": 3650.0,
            "path_churn": 0.0,
        }
        if hist_view is not None:
            feats.update(hist_view.stats(seed_paths, path))

        use_cols = []
        for gname in include_groups:
            use_cols.extend(FEATURE_GROUPS[gname])
        use_cols = sorted(set(use_cols))
        assert_feature_allowlist(set(use_cols), set(FEATURE_ALLOWLIST))
        assert not (set(use_cols) & FORBIDDEN_FEATURE_KEYS)

        rows.append(
            {
                "sample_id": sample.sample_id,
                "repo_id": sample.repo_id,
                "task": task.value,
                "candidate_id": cid,
                "y": y,
                "timestamp_unix": sample.timestamp_unix or 0,
                "parent_sha": sample.parent_sha,
                **{c: feats[c] for c in use_cols},
            }
        )

    frame = pd.DataFrame(rows)
    feature_cols = [c for c in frame.columns if c in FEATURE_ALLOWLIST]
    return MatrixBuildResult(frame=frame, feature_cols=feature_cols)


def stack_matrices(parts: list[MatrixBuildResult]) -> MatrixBuildResult:
    frames = [p.frame for p in parts if p.frame is not None and len(p.frame)]
    if not frames:
        return MatrixBuildResult(frame=pd.DataFrame(), feature_cols=[])
    frame = pd.concat(frames, ignore_index=True)
    feature_cols = [c for c in frame.columns if c in FEATURE_ALLOWLIST]
    return MatrixBuildResult(frame=frame, feature_cols=feature_cols)


def heuristic_b5_scores(frame: pd.DataFrame) -> np.ndarray:
    """B5: simple fusion of structure + history (+ test link)."""
    r = frame.get("reachable_k3", 0).astype(float)
    cc = frame.get("cochange_cond", 0).astype(float)
    sm = frame.get("same_path", 0).astype(float)
    te = frame.get("tests_edge_to_seed", 0).astype(float)
    return (0.45 * r + 0.25 * cc + 0.15 * sm + 0.15 * te).to_numpy()

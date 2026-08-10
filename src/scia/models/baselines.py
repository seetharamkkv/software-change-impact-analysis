"""Deterministic baselines B0–B4 for benchmark setup."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from scia.labels.structural import reachable_from
from scia.schemas import Sample, TaskId


@dataclass
class BaselineResult:
    name: str
    task: str
    pr_auc: float | None
    recall_at_k: dict[int, float]
    precision_at_k: dict[int, float]
    n_pos: int
    n_cand: int


def _y_true_scores(sample: Sample, task: TaskId) -> tuple[list[str], np.ndarray, np.ndarray] | None:
    label = next((l for l in sample.labels if l.task == task), None)
    if label is None:
        return None
    # candidates for this task
    if task == TaskId.T3_TEST_FAILURE:
        cands = [c.entity_id for c in sample.candidates if c.kind == "test"]
    elif task == TaskId.T4_COMPONENT_IMPACT:
        cands = [c.entity_id for c in sample.candidates if c.kind != "test"]
    else:
        cands = [c.entity_id for c in sample.candidates]
    pos = set(label.positives)
    y = np.array([1 if c in pos else 0 for c in cands], dtype=int)
    return cands, y, np.zeros(len(cands))


def _ranking_metrics(y_true: np.ndarray, scores: np.ndarray, ks: list[int]) -> BaselineResult:
    # placeholder name filled by caller
    n_pos = int(y_true.sum())
    n = len(y_true)
    pr_auc = None
    if n_pos > 0 and n_pos < n:
        pr_auc = float(average_precision_score(y_true, scores))
    elif n_pos == n and n > 0:
        pr_auc = 1.0
    elif n_pos == 0:
        pr_auc = None

    order = np.argsort(-scores)
    recall_at_k: dict[int, float] = {}
    precision_at_k: dict[int, float] = {}
    for k in ks:
        top = order[: min(k, n)]
        hit = int(y_true[top].sum())
        precision_at_k[k] = hit / min(k, n) if n else 0.0
        recall_at_k[k] = hit / n_pos if n_pos else 0.0
    return BaselineResult(
        name="",
        task="",
        pr_auc=pr_auc,
        recall_at_k=recall_at_k,
        precision_at_k=precision_at_k,
        n_pos=n_pos,
        n_cand=n,
    )


def run_baselines_b0_b4(
    sample: Sample,
    entities: pd.DataFrame,
    edges: pd.DataFrame,
    task: TaskId = TaskId.T3_TEST_FAILURE,
    ks: list[int] | None = None,
    seed: int = 0,
) -> list[BaselineResult]:
    ks = ks or [1, 3, 5]
    packed = _y_true_scores(sample, task)
    if packed is None:
        return []
    cands, y_true, _ = packed
    rng = np.random.default_rng(seed)
    results: list[BaselineResult] = []

    # B0 random
    scores = rng.random(len(cands))
    r = _ranking_metrics(y_true, scores, ks)
    r.name, r.task = "B0_random", task.value
    results.append(r)

    # B1 frequency — without history, use structural degree as popularity proxy
    deg = {e: 0 for e in cands}
    if not edges.empty:
        for col in ("src_id", "dst_id"):
            vc = edges[col].value_counts()
            for e in cands:
                deg[e] = deg.get(e, 0) + int(vc.get(e, 0))
    scores = np.array([deg[c] for c in cands], dtype=float)
    r = _ranking_metrics(y_true, scores, ks)
    r.name, r.task = "B1_frequency_degree", task.value
    results.append(r)

    seed_ids = [
        e.entity_id
        for e in sample.changed_entities
        if e.kind in {"function", "method", "module", "class"}
    ]

    # B2 direct neighbors
    neigh: set[str] = set()
    if not edges.empty:
        m = edges[
            edges["src_id"].isin(seed_ids) | edges["dst_id"].isin(seed_ids)
        ]
        neigh |= set(m["src_id"]) | set(m["dst_id"])
    scores = np.array([1.0 if c in neigh else 0.0 for c in cands])
    r = _ranking_metrics(y_true, scores, ks)
    r.name, r.task = "B2_direct_deps", task.value
    results.append(r)

    # B3 transitive k-hop
    reached = reachable_from(seed_ids, edges, k=3)
    scores = np.array([1.0 if c in reached else 0.0 for c in cands])
    r = _ranking_metrics(y_true, scores, ks)
    r.name, r.task = "B3_khop", task.value
    results.append(r)

    # B4 historical co-change — empty history on synthetic → zeros (documented)
    # For synthetic we approximate with "same module as changed path" coupling
    changed_paths = set(sample.changed_paths)
    path_by_id = dict(zip(entities["entity_id"], entities["path"], strict=False)) if len(entities) else {}
    scores = np.array(
        [1.0 if path_by_id.get(c) in changed_paths else 0.0 for c in cands],
        dtype=float,
    )
    r = _ranking_metrics(y_true, scores, ks)
    r.name, r.task = "B4_cochange_or_path_proxy", task.value
    results.append(r)

    return results

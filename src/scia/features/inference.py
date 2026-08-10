"""Online feature matrix for inference (no gold labels required)."""

from __future__ import annotations

import pandas as pd

from scia.features.matrix import MatrixBuildResult, build_sample_matrix
from scia.history.cochange_index import CommitRecord
from scia.schemas import EntityRef, LabelSet, LabelTier, Sample, TaskId


def entities_to_refs(entities: pd.DataFrame, ids: list[str]) -> list[EntityRef]:
    if entities.empty:
        return []
    ent = entities.set_index("entity_id", drop=False)
    out = []
    for eid in ids:
        if eid not in ent.index:
            continue
        row = ent.loc[eid]
        out.append(
            EntityRef(
                entity_id=eid,
                kind=str(row["kind"]),
                qualname=str(row["qualname"]),
                path=str(row["path"]),
            )
        )
    return out


def build_online_matrix(
    *,
    repo_id: str,
    parent_sha: str,
    timestamp_unix: int | None,
    changed_entity_ids: list[str],
    changed_paths: list[str],
    candidate_ids: list[str],
    entities: pd.DataFrame,
    edges: pd.DataFrame,
    history: list[CommitRecord] | None,
    task: TaskId,
) -> MatrixBuildResult:
    """Build pointwise features for online candidates (dummy labels for API reuse)."""
    changed = entities_to_refs(entities, changed_entity_ids)
    candidates = entities_to_refs(entities, candidate_ids)
    if not candidates:
        return MatrixBuildResult(frame=pd.DataFrame(), feature_cols=[])
    # Dummy all-negative labels so build_sample_matrix emits rows for every candidate
    sample = Sample(
        sample_id=f"online:{repo_id}:{parent_sha[:12]}",
        repo_id=repo_id,
        parent_sha=parent_sha or "WORKTREE",
        child_sha="WORKTREE",
        timestamp_unix=timestamp_unix,
        changed_entities=changed,
        changed_paths=changed_paths,
        candidates=candidates,
        labels=[
            LabelSet(
                task=task,
                positives=[],
                negatives=[c.entity_id for c in candidates],
                tier=LabelTier.BRONZE,
                notes="online-inference",
            )
        ],
    )
    return build_sample_matrix(sample, entities, edges, history, task)

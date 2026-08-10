"""T2 near-term co-change labels (observational / auxiliary)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd

from scia.schemas import LabelSet, LabelTier, TaskId


def _git(repo: Path, *args: str) -> str:
    out = subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.STDOUT)
    return out.decode("utf-8", errors="replace").strip()


def future_changed_paths(
    repo: Path,
    after_sha: str,
    *,
    max_commits: int = 5,
) -> set[str]:
    """Python paths changed in the next `max_commits` first-parent commits after `after_sha`."""
    rev = _git(
        repo,
        "rev-list",
        "--first-parent",
        "--no-merges",
        "--reverse",
        f"{after_sha}..HEAD",
    )
    near = [s for s in rev.splitlines() if s][:max_commits]
    paths: set[str] = set()
    for sha in near:
        names = _git(repo, "diff-tree", "--no-commit-id", "--name-only", "-r", sha).splitlines()
        paths.update(n for n in names if n.endswith(".py"))
    return paths


def label_t2_cochange(
    entities: pd.DataFrame,
    candidate_ids: list[str],
    future_paths: set[str],
    exclude_paths: set[str] | None = None,
) -> LabelSet:
    """Positive = candidate entities whose path changes in the near-future window."""
    exclude_paths = exclude_paths or set()
    target_paths = future_paths - exclude_paths
    path_by_id = dict(zip(entities["entity_id"], entities["path"], strict=False))
    positives = sorted(cid for cid in candidate_ids if path_by_id.get(cid) in target_paths)
    negatives = sorted(set(candidate_ids) - set(positives))
    return LabelSet(
        task=TaskId.T2_COCHANGE,
        positives=positives,
        negatives=negatives,
        tier=LabelTier.BRONZE,
        notes=(
            f"Observational co-change in next commits; future_paths={len(target_paths)}; "
            "not behavioral impact"
        ),
    )

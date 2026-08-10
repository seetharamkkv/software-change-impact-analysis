"""
Mine behavioral T3 breaks: parent suite green(er), child tree introduces new failures.

Unlike mutation-gold, positives are **observed pytest nodeids**, not structurally mapped.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from scia.labels.pytest_replay import (
    PytestRunResult,
    _cache_path,
    _git,
    _rmtree,
    materialize_tree,
    run_pytest_suite,
)


@dataclass
class BehavioralBreak:
    parent_sha: str
    child_sha: str
    changed_paths: list[str]
    failing_nodeids: list[str]
    parent_failing: list[str]
    child_failing: list[str]
    n_gold: int
    notes: list[str]
    parent_duration_sec: float
    child_duration_sec: float

    def to_dict(self) -> dict:
        return asdict(self)


def list_break_candidates(
    repo: Path,
    *,
    since: str | None = "2020-01-01",
    until: str | None = "2024-06-01",
    max_commits: int = 40,
    require_prod_and_tests: bool = False,
) -> list[str]:
    """Prefer commits that touch production Python (and optionally tests)."""
    args = ["log", "--first-parent", "--no-merges", "--pretty=format:%H"]
    if since:
        args.append(f"--since={since}")
    if until:
        args.append(f"--until={until}")
    args.extend(["--", "*.py"])
    shas = [s for s in _git(repo, *args).splitlines() if s]
    out: list[str] = []
    for sha in shas:
        try:
            _git(repo, "rev-parse", f"{sha}^")
            names = _git(repo, "diff-tree", "--no-commit-id", "--name-only", "-r", sha).splitlines()
        except subprocess.CalledProcessError:
            continue
        py = [n for n in names if n.endswith(".py")]
        prod = [
            n
            for n in py
            if not n.startswith("tests/")
            and "/tests/" not in n
            and not Path(n).name.startswith("test_")
            and n != "setup.py"
            and not n.startswith("docs/")
        ]
        tests = [n for n in py if n.startswith("tests/") or Path(n).name.startswith("test_")]
        if not prod:
            continue
        if require_prod_and_tests and not tests:
            continue
        if not (1 <= len(py) <= 60):
            continue
        out.append(sha)
        if len(out) >= max_commits:
            break
    return out


def detect_behavioral_break(
    repo: Path,
    child_sha: str,
    *,
    work_root: Path,
    cache_dir: Path,
    suite: list[str] | None = None,
) -> BehavioralBreak | None:
    """
    Compare parent tree pytest vs child tree pytest.
    Gold = failures present on child but not on parent.
    """
    parent_sha = _git(repo, "rev-parse", f"{child_sha}^")
    changed = _git(repo, "diff-tree", "--no-commit-id", "--name-only", "-r", child_sha).splitlines()
    changed_paths = [p for p in changed if p.endswith(".py")]
    tag = f"{parent_sha[:12]}__{child_sha[:12]}"
    summary_cache = _cache_path(cache_dir, "behavioral_break", tag)
    if summary_cache.exists():
        raw = json.loads(summary_cache.read_text(encoding="utf-8"))
        if raw.get("n_gold", 0) <= 0:
            return None
        return BehavioralBreak(**raw)

    work_root.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    parent_dir = work_root / f"beh_parent_{parent_sha[:12]}"
    child_dir = work_root / f"beh_child_{child_sha[:12]}"
    try:
        materialize_tree(repo, parent_sha, parent_dir)
        parent_run = run_pytest_suite(
            parent_dir,
            sha_or_tag=parent_sha,
            mode="beh_parent",
            suite=suite,
            cache_dir=cache_dir,
        )
        materialize_tree(repo, child_sha, child_dir)
        child_run = run_pytest_suite(
            child_dir,
            sha_or_tag=child_sha,
            mode="beh_child",
            suite=suite,
            cache_dir=cache_dir,
        )
    finally:
        _rmtree(parent_dir)
        _rmtree(child_dir)

    notes: list[str] = []
    if parent_run.error:
        notes.append(f"parent_error:{parent_run.error}")
    if child_run.error:
        notes.append(f"child_error:{child_run.error}")
    # If parent suite is totally broken, gold is ambiguous
    if parent_run.error and not parent_run.failing_nodeids:
        return None

    parent_fail = set(parent_run.failing_nodeids)
    child_fail = set(child_run.failing_nodeids)
    gold = sorted(child_fail - parent_fail)
    br = BehavioralBreak(
        parent_sha=parent_sha,
        child_sha=child_sha,
        changed_paths=changed_paths,
        failing_nodeids=gold,
        parent_failing=sorted(parent_fail),
        child_failing=sorted(child_fail),
        n_gold=len(gold),
        notes=notes,
        parent_duration_sec=parent_run.duration_sec,
        child_duration_sec=child_run.duration_sec,
    )
    summary_cache.write_text(json.dumps(br.to_dict(), indent=2), encoding="utf-8")
    if br.n_gold <= 0:
        return None
    return br


def save_breaks(breaks: list[BehavioralBreak], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"n": len(breaks), "breaks": [b.to_dict() for b in breaks]}, indent=2),
        encoding="utf-8",
    )

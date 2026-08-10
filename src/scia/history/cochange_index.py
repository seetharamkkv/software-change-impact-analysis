"""Git history index for co-change features with hard temporal cutoffs."""

from __future__ import annotations

import json
import subprocess
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class CommitRecord:
    sha: str
    timestamp: int
    paths: list[str]


@dataclass
class HistoryView:
    """Cutoff history with inverted path index for fast co-change queries."""

    records: list[CommitRecord]
    path_to_idxs: dict[str, list[int]]
    now_ts: int | None = None

    def stats(self, seed_paths: set[str], cand_path: str) -> dict[str, float]:
        if not seed_paths or not cand_path:
            return {
                "cochange_count": 0.0,
                "cochange_cond": 0.0,
                "cochange_recency_days": 3650.0,
                "path_churn": 0.0,
            }
        cand_idxs = set(self.path_to_idxs.get(cand_path, []))
        seed_idxs: set[int] = set()
        for sp in seed_paths:
            seed_idxs.update(self.path_to_idxs.get(sp, []))
        both = cand_idxs & seed_idxs
        both_count = len(both)
        seed_count = len(seed_idxs)
        cond = (both_count / seed_count) if seed_count else 0.0
        if not both or self.now_ts is None:
            recency = 3650.0
        else:
            last_ts = max(self.records[i].timestamp for i in both)
            recency = max(0.0, (self.now_ts - last_ts) / 86400.0)
        return {
            "cochange_count": float(both_count),
            "cochange_cond": float(cond),
            "cochange_recency_days": float(recency),
            "path_churn": float(len(cand_idxs)),
        }


def _git(repo: Path, *args: str) -> str:
    out = subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.STDOUT)
    return out.decode("utf-8", errors="replace").strip()


def build_commit_index(repo: Path, *, max_commits: int | None = None) -> list[CommitRecord]:
    """Build oldest→newest commit records with changed .py paths."""
    fmt = "%H%x09%ct"
    # Name-status in one pass via log --name-only
    log = _git(
        repo,
        "log",
        "--first-parent",
        "--no-merges",
        f"--pretty=format:{fmt}",
        "--name-only",
        "--",
        "*.py",
    )
    rows: list[CommitRecord] = []
    cur_sha = None
    cur_ts = None
    cur_paths: list[str] = []

    def flush():
        nonlocal cur_sha, cur_ts, cur_paths
        if cur_sha is None:
            return
        paths = sorted({p for p in cur_paths if p.endswith(".py")})
        if paths:
            rows.append(CommitRecord(sha=cur_sha, timestamp=int(cur_ts), paths=paths))
        cur_sha, cur_ts, cur_paths = None, None, []

    for line in log.splitlines():
        if not line.strip():
            continue
        if "\t" in line and len(line.split("\t")[0]) >= 36:
            flush()
            sha, ts = line.split("\t", 1)
            cur_sha, cur_ts, cur_paths = sha, ts, []
        else:
            cur_paths.append(line.strip())
        if max_commits is not None and len(rows) >= max_commits:
            break
    flush()
    rows.reverse()
    return rows


def save_commit_index(records: list[CommitRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(r) for r in records], indent=2), encoding="utf-8")


def load_commit_index(path: Path) -> list[CommitRecord]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [CommitRecord(**row) for row in data]


def cutoff_index(
    records: list[CommitRecord],
    *,
    max_timestamp: int | None = None,
    max_sha: str | None = None,
) -> list[CommitRecord]:
    """Keep history at or before cutoff. Unknown max_sha fails closed (empty)."""
    out = records
    if max_timestamp is not None:
        out = [r for r in out if r.timestamp <= max_timestamp]
    if max_sha is not None:
        kept: list[CommitRecord] = []
        found = False
        for r in out:
            kept.append(r)
            if r.sha == max_sha or r.sha.startswith(max_sha) or max_sha.startswith(r.sha):
                found = True
                break
        if not found:
            return []
        out = kept
    return out


def make_history_view(
    records: list[CommitRecord],
    *,
    max_timestamp: int | None = None,
    max_sha: str | None = None,
) -> HistoryView:
    cut = cutoff_index(records, max_timestamp=max_timestamp, max_sha=max_sha)
    inv: dict[str, list[int]] = defaultdict(list)
    for i, rec in enumerate(cut):
        for p in rec.paths:
            inv[p].append(i)
    return HistoryView(records=cut, path_to_idxs=dict(inv), now_ts=max_timestamp)


def path_cochange_stats(
    history: list[CommitRecord],
    seed_paths: set[str],
    cand_path: str,
    *,
    now_ts: int | None = None,
) -> dict[str, float]:
    view = make_history_view(history, max_timestamp=now_ts)
    view.now_ts = now_ts
    return view.stats(seed_paths, cand_path)

"""Build and persist repository snapshot tables at a given SHA."""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from scia.parse.python_parser import parse_repository


@dataclass
class SnapshotTables:
    repo_path: Path
    sha: str
    entities: pd.DataFrame
    edges: pd.DataFrame
    tree_hash: str

    def entity_ids(self) -> list[str]:
        return self.entities["entity_id"].tolist()


def _run_git(repo_path: Path, *args: str) -> str:
    out = subprocess.check_output(["git", "-C", str(repo_path), *args], stderr=subprocess.STDOUT)
    return out.decode("utf-8", errors="replace").strip()


def _list_py_files_at_sha(repo_path: Path, sha: str) -> list[str]:
    listing = _run_git(repo_path, "ls-tree", "-r", "--name-only", sha)
    return [line for line in listing.splitlines() if line.endswith(".py")]


def _file_bytes_at_sha(repo_path: Path, sha: str, rel_path: str) -> bytes:
    return subprocess.check_output(
        ["git", "-C", str(repo_path), "show", f"{sha}:{rel_path}"],
        stderr=subprocess.STDOUT,
    )


def build_snapshot(repo_path: Path, sha: str, work_dir: Path | None = None) -> SnapshotTables:
    """
    Build entity/edge tables for the repository tree at `sha`.

    Uses `git show` materialization into a temp work dir when work_dir is provided,
    otherwise writes into work_dir/scia_snap_<sha>/ .
    """
    repo_path = repo_path.resolve()
    sha = _run_git(repo_path, "rev-parse", sha)

    if work_dir is None:
        work_dir = repo_path / ".scia_snapshots" / sha[:12]
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    py_files = _list_py_files_at_sha(repo_path, sha)
    h = hashlib.sha256()
    materialized: list[Path] = []
    for rel in py_files:
        data = _file_bytes_at_sha(repo_path, sha, rel)
        h.update(rel.encode())
        h.update(data)
        dest = (work_dir / rel).resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        materialized.append(dest)

    tree_hash = h.hexdigest()
    parsed = parse_repository(work_dir, paths=materialized)

    entities = pd.DataFrame(
        [
            {
                "entity_id": e.entity_id,
                "kind": e.kind,
                "qualname": e.qualname,
                "path": e.path,
                "name": e.name,
                "start_line": e.start_line,
                "end_line": e.end_line,
            }
            for e in parsed.entities
        ]
    )
    edges = pd.DataFrame(
        [{"src_id": e.src_id, "dst_id": e.dst_id, "edge_type": e.edge_type} for e in parsed.edges]
    )
    if entities.empty:
        entities = pd.DataFrame(
            columns=["entity_id", "kind", "qualname", "path", "name", "start_line", "end_line"]
        )
    if edges.empty:
        edges = pd.DataFrame(columns=["src_id", "dst_id", "edge_type"])

    return SnapshotTables(
        repo_path=repo_path,
        sha=sha,
        entities=entities,
        edges=edges,
        tree_hash=tree_hash,
    )


def write_snapshot_tables(tables: SnapshotTables, out_dir: Path) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ent_path = out_dir / "entities.parquet"
    edge_path = out_dir / "edges.parquet"
    meta_path = out_dir / "snapshot_meta.json"
    tables.entities.to_parquet(ent_path, index=False)
    tables.edges.to_parquet(edge_path, index=False)
    meta_path.write_text(
        json.dumps(
            {
                "sha": tables.sha,
                "tree_hash": tables.tree_hash,
                "n_entities": int(len(tables.entities)),
                "n_edges": int(len(tables.edges)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"entities": ent_path, "edges": edge_path, "meta": meta_path}

"""Cold and incremental repository indexing."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from scia.history.cochange_index import CommitRecord, build_commit_index
from scia.index.frontier import build_frontier
from scia.index.resolve import resolve_edges
from scia.index.store import IndexMeta, IndexStore
from scia.parse.python_parser import parse_python_file, parse_repository


SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", ".scia", ".scia_snapshots"}


def _iter_py_files(repo: Path) -> list[Path]:
    out = []
    for p in sorted(repo.rglob("*.py")):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        out.append(p)
    return out


def file_checksum(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def tree_checksum(checksums: dict[str, str]) -> str:
    h = hashlib.sha256()
    for rel in sorted(checksums):
        h.update(rel.encode())
        h.update(checksums[rel].encode())
    return h.hexdigest()


def _parsed_to_frames(parsed) -> tuple[pd.DataFrame, pd.DataFrame]:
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
    return entities, edges


def _neighbors(edges: pd.DataFrame, entity_ids: set[str]) -> set[str]:
    if edges.empty or not entity_ids:
        return set()
    mask = edges["src_id"].isin(entity_ids) | edges["dst_id"].isin(entity_ids)
    sub = edges.loc[mask]
    return set(sub["src_id"].tolist()) | set(sub["dst_id"].tolist())


@dataclass
class IndexUpdateResult:
    store: IndexStore
    changed_paths: list[str]
    dirty_entity_ids: list[str]
    elapsed_s: float
    mode: str  # cold | incremental | rebuild_subtree


class RepoIndexer:
    """Maintain a generation-stamped entity/edge index with incremental updates."""

    def __init__(
        self,
        repo_path: Path,
        index_dir: Path | None = None,
        *,
        max_history_commits: int | None = 500,
    ):
        self.repo_path = Path(repo_path).resolve()
        self.index_dir = Path(index_dir) if index_dir else self.repo_path / ".scia" / "index"
        self.max_history_commits = max_history_commits
        self._history: list[CommitRecord] | None = None

    def cold_index(self) -> IndexUpdateResult:
        t0 = time.perf_counter()
        files = _iter_py_files(self.repo_path)
        checksums = {p.relative_to(self.repo_path).as_posix(): file_checksum(p) for p in files}
        parsed = parse_repository(self.repo_path, paths=files)
        entities, edges = _parsed_to_frames(parsed)
        meta = IndexMeta(
            repo_path=str(self.repo_path),
            generation=1,
            tree_checksum=tree_checksum(checksums),
            n_entities=int(len(entities)),
            n_edges=int(len(edges)),
            file_checksums=checksums,
        )
        store = IndexStore(root=self.index_dir, meta=meta, entities=entities, edges=edges)
        store.save()
        self._write_history()
        return IndexUpdateResult(
            store=store,
            changed_paths=sorted(checksums),
            dirty_entity_ids=entities["entity_id"].tolist() if len(entities) else [],
            elapsed_s=time.perf_counter() - t0,
            mode="cold",
        )

    def load(self) -> IndexStore:
        return IndexStore.load(self.index_dir)

    def detect_changed_paths(self, store: IndexStore | None = None) -> list[str]:
        store = store or self.load()
        files = _iter_py_files(self.repo_path)
        changed = []
        seen = set()
        for p in files:
            rel = p.relative_to(self.repo_path).as_posix()
            seen.add(rel)
            digest = file_checksum(p)
            if store.meta.file_checksums.get(rel) != digest:
                changed.append(rel)
        for rel in store.meta.file_checksums:
            if rel not in seen:
                changed.append(rel)
        return sorted(set(changed))

    def incremental_update(self, changed_paths: list[str] | None = None) -> IndexUpdateResult:
        t0 = time.perf_counter()
        if not (self.index_dir / "index_meta.json").exists():
            return self.cold_index()

        store = self.load()
        if changed_paths is None:
            changed_paths = self.detect_changed_paths(store)
        if not changed_paths:
            return IndexUpdateResult(
                store=store,
                changed_paths=[],
                dirty_entity_ids=[],
                elapsed_s=time.perf_counter() - t0,
                mode="incremental",
            )

        # Validate checksums for non-dirty files; mismatch → cold rebuild
        try:
            for rel, digest in store.meta.file_checksums.items():
                if rel in changed_paths:
                    continue
                path = self.repo_path / rel
                if path.is_file() and file_checksum(path) != digest:
                    return self.cold_index()
        except OSError:
            return self.cold_index()

        # Dirty entities = entities in changed files ∪ structural neighbors ∪ linked tests
        in_changed = set()
        if not store.entities.empty:
            in_changed = set(
                store.entities[store.entities["path"].isin(changed_paths)]["entity_id"].tolist()
            )
        dirty = set(in_changed)
        dirty |= _neighbors(store.edges, in_changed)
        # linked tests: tests edges touching dirty
        if not store.edges.empty and dirty:
            te = store.edges[store.edges["edge_type"] == "tests"]
            dirty |= set(te[te["dst_id"].isin(dirty)]["src_id"].tolist())
            dirty |= set(te[te["src_id"].isin(dirty)]["dst_id"].tolist())

        # Drop entities in changed paths; keep edges whose *source* is outside
        # those paths (imports into dirty files stay and rebind to stable entity ids).
        keep_ent = (
            store.entities[~store.entities["path"].isin(changed_paths)].copy()
            if not store.entities.empty
            else store.entities
        )
        drop_ids = set()
        if not store.entities.empty:
            drop_ids = set(
                store.entities[store.entities["path"].isin(changed_paths)]["entity_id"].tolist()
            )
        keep_edges = store.edges
        if not store.edges.empty and drop_ids:
            keep_edges = store.edges[~store.edges["src_id"].isin(drop_ids)].copy()
            # Drop stale tests edges; resolve_edges will recreate them
            if not keep_edges.empty:
                keep_edges = keep_edges[keep_edges["edge_type"] != "tests"].copy()

        new_ents_parts = [keep_ent] if len(keep_ent) else []
        new_edge_parts = [keep_edges] if len(keep_edges) else []
        checksums = dict(store.meta.file_checksums)
        for rel in changed_paths:
            path = self.repo_path / rel
            if not path.is_file():
                checksums.pop(rel, None)
                continue
            checksums[rel] = file_checksum(path)
            pr = parse_python_file(path, repo_root=self.repo_path)
            ent_df, edge_df = _parsed_to_frames(pr)
            if len(ent_df):
                new_ents_parts.append(ent_df)
            if len(edge_df):
                new_edge_parts.append(edge_df)

        # Refresh checksums for any new files not in changed_paths list
        for p in _iter_py_files(self.repo_path):
            rel = p.relative_to(self.repo_path).as_posix()
            if rel not in checksums:
                checksums[rel] = file_checksum(p)
                pr = parse_python_file(p, repo_root=self.repo_path)
                ent_df, edge_df = _parsed_to_frames(pr)
                if len(ent_df):
                    new_ents_parts.append(ent_df)
                if len(edge_df):
                    new_edge_parts.append(edge_df)

        entities = (
            pd.concat(new_ents_parts, ignore_index=True).drop_duplicates(subset=["entity_id"])
            if new_ents_parts
            else keep_ent
        )
        edges = (
            pd.concat(new_edge_parts, ignore_index=True)
            if new_edge_parts
            else keep_edges
        )
        # Drop edges pointing at removed entities (except unresolved import:: placeholders)
        known = set(entities["entity_id"].tolist()) if len(entities) else set()
        if len(edges) and known:
            def _dst_ok(d: str) -> bool:
                return d in known or str(d).startswith("import::")

            edges = edges[edges["src_id"].isin(known) & edges["dst_id"].map(_dst_ok)].copy()
        edges = resolve_edges(entities, edges)

        meta = IndexMeta(
            repo_path=str(self.repo_path),
            generation=store.meta.generation + 1,
            tree_checksum=tree_checksum(checksums),
            n_entities=int(len(entities)),
            n_edges=int(len(edges)),
            file_checksums=checksums,
            history_commits=store.meta.history_commits,
        )
        store = IndexStore(root=self.index_dir, meta=meta, entities=entities, edges=edges)
        store.save()
        return IndexUpdateResult(
            store=store,
            changed_paths=changed_paths,
            dirty_entity_ids=sorted(dirty),
            elapsed_s=time.perf_counter() - t0,
            mode="incremental",
        )

    def ensure_index(self) -> IndexStore:
        if (self.index_dir / "index_meta.json").exists():
            return self.incremental_update().store
        return self.cold_index().store

    def history(self) -> list[CommitRecord]:
        if self._history is not None:
            return self._history
        hist_path = self.index_dir / "history.json"
        if hist_path.exists():
            raw = json.loads(hist_path.read_text(encoding="utf-8"))
            self._history = [CommitRecord(**r) for r in raw]
            return self._history
        return self._write_history()

    def _write_history(self) -> list[CommitRecord]:
        try:
            records = build_commit_index(
                self.repo_path, max_commits=self.max_history_commits
            )
        except Exception:  # noqa: BLE001
            records = []
        self.index_dir.mkdir(parents=True, exist_ok=True)
        (self.index_dir / "history.json").write_text(
            json.dumps([r.__dict__ for r in records], indent=2), encoding="utf-8"
        )
        if (self.index_dir / "index_meta.json").exists():
            store = self.load()
            store.meta.history_commits = len(records)
            store.save()
        self._history = records
        return records

    def frontier_for_seeds(
        self,
        store: IndexStore,
        seed_ids: list[str],
        *,
        k_hop: int = 2,
    ) -> list[str]:
        return build_frontier(store.entities, store.edges, seed_ids, k_hop=k_hop)

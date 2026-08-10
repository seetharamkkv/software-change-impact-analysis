"""Online analyze pipeline: index, frontier, score, evidence."""

from __future__ import annotations

import logging
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from scia.evidence.assemble import assemble_bundle, validate_evidence_bundle
from scia.features.inference import build_online_matrix
from scia.index.incremental import RepoIndexer
from scia.schemas import EvidenceBundle, TaskId
from scia.serve.scoring import Scorer, default_scorer, load_scorer

LOG = logging.getLogger("scia.serve")


class AnalyzeError(ValueError):
    """Client-fixable analyze failure."""


@dataclass
class AnalyzeResult:
    repo_path: str
    index_generation: int
    changed_paths: list[str]
    seed_ids: list[str]
    frontier_size: int
    model_name: str
    tasks: dict[str, dict]
    elapsed_s: float
    bundles: dict[str, EvidenceBundle] = field(default_factory=dict)

    def to_jsonable(self) -> dict:
        out = asdict(self)
        out["bundles"] = {k: v.model_dump(mode="json") for k, v in self.bundles.items()}
        return out


def _git_head(repo: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], stderr=subprocess.STDOUT
        )
        return out.decode().strip()
    except Exception:  # noqa: BLE001
        return "WORKTREE"


def _seed_ids_for_paths(entities, changed_paths: list[str]) -> list[str]:
    if entities.empty or not changed_paths:
        return []
    mask = entities["path"].isin(changed_paths)
    kinds = {"function", "method", "module", "class"}
    sub = entities[mask & entities["kind"].isin(kinds)]
    return sub["entity_id"].tolist()


def analyze_repo(
    repo_path: Path,
    *,
    changed_paths: list[str] | None = None,
    index_dir: Path | None = None,
    model_dir: Path | None = None,
    tasks: list[TaskId] | None = None,
    top_k: int = 20,
    k_hop: int = 2,
    scorer: Scorer | None = None,
) -> AnalyzeResult:
    t0 = time.perf_counter()
    repo_path = Path(repo_path).resolve()
    tasks = tasks or [TaskId.T3_TEST_FAILURE, TaskId.T4_COMPONENT_IMPACT]
    indexer = RepoIndexer(repo_path, index_dir=index_dir)

    if changed_paths is None:
        store = indexer.ensure_index()
        changed_paths = indexer.detect_changed_paths(store)
        if changed_paths:
            store = indexer.incremental_update(changed_paths).store
        else:
            try:
                out = subprocess.check_output(
                    ["git", "-C", str(repo_path), "diff", "--name-only", "HEAD"],
                    stderr=subprocess.STDOUT,
                )
                changed_paths = [
                    line.strip().replace("\\", "/")
                    for line in out.decode().splitlines()
                    if line.strip().endswith(".py")
                ]
            except Exception:  # noqa: BLE001
                changed_paths = []
    else:
        store = indexer.incremental_update(changed_paths).store

    if not changed_paths:
        raise AnalyzeError("no changed_paths provided and working tree has no dirty .py files")

    seed_ids = _seed_ids_for_paths(store.entities, changed_paths)
    if not seed_ids:
        raise AnalyzeError("changed_paths did not match any indexed entities")

    frontier = indexer.frontier_for_seeds(store, seed_ids, k_hop=k_hop)
    history = indexer.history()
    cold_start = len(history) < 3
    scorer = scorer or load_scorer(Path(model_dir) if model_dir else None) or default_scorer()
    parent_sha = _git_head(repo_path)
    now_ts = int(time.time())

    bundles: dict[str, EvidenceBundle] = {}
    task_meta: dict[str, dict] = {}
    for task in tasks:
        if task == TaskId.T3_TEST_FAILURE:
            test_ids = set(store.entities[store.entities["kind"] == "test"]["entity_id"])
            cands = {e for e in frontier if e in test_ids}
            # Include tests that cover frontier components (tests edges), not the whole suite.
            if not store.edges.empty and frontier:
                te = store.edges[store.edges["edge_type"] == "tests"]
                if not te.empty:
                    cands |= set(te[te["dst_id"].isin(frontier)]["src_id"].tolist()) & test_ids
            cands = sorted(cands)
        elif task == TaskId.T4_COMPONENT_IMPACT:
            nontest = set(store.entities[store.entities["kind"] != "test"]["entity_id"])
            cands = [e for e in frontier if e in nontest]
        else:
            cands = list(frontier)

        if not cands:
            bundles[task.value] = EvidenceBundle(
                sample_id=f"{repo_path.name}:{task.value}:{store.generation}",
                predictions=[],
            )
            task_meta[task.value] = {"n_candidates": 0, "n_ranked": 0, "n_abstain": 0}
            continue

        matrix = build_online_matrix(
            repo_id=repo_path.name,
            parent_sha=parent_sha,
            timestamp_unix=now_ts,
            changed_entity_ids=seed_ids,
            changed_paths=changed_paths,
            candidate_ids=cands,
            entities=store.entities,
            edges=store.edges,
            history=history,
            task=task,
        )
        scores = scorer.score(matrix.frame)
        bundle = assemble_bundle(
            matrix.frame,
            scores,
            task=task,
            sample_id=f"{repo_path.name}:{task.value}:{store.generation}",
            top_k=top_k,
            cold_start=cold_start,
        )
        validate_evidence_bundle(bundle)
        bundles[task.value] = bundle
        task_meta[task.value] = {
            "n_candidates": int(len(cands)),
            "n_ranked": len(bundle.predictions),
            "n_abstain": sum(1 for p in bundle.predictions if p.abstain),
        }
        LOG.info(
            "analyze task=%s gen=%s candidates=%s ranked=%s",
            task.value,
            store.generation,
            len(cands),
            len(bundle.predictions),
        )

    return AnalyzeResult(
        repo_path=str(repo_path),
        index_generation=store.generation,
        changed_paths=changed_paths,
        seed_ids=seed_ids,
        frontier_size=len(frontier),
        model_name=scorer.name,
        tasks=task_meta,
        elapsed_s=time.perf_counter() - t0,
        bundles=bundles,
    )

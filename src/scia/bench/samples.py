"""Build SCIB samples from a configured real repository."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from scia.graph.snapshot import SnapshotTables, build_snapshot, write_snapshot_tables
from scia.labels.behavioral_proxy import label_t3_t4_static_proxy
from scia.labels.cochange import future_changed_paths, label_t2_cochange
from scia.labels.structural import structural_impact_labels
from scia.paths import to_project_rel
from scia.schemas import EntityRef, FeatureRefs, LabelSet, LabelTier, Sample, SplitTags, TaskId


def load_repo_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _git(repo: Path, *args: str) -> str:
    out = subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.STDOUT)
    return out.decode("utf-8", errors="replace").strip()


def list_candidate_commits(repo: Path, cfg: dict[str, Any]) -> list[str]:
    """List non-merge commits touching Python within configured bounds."""
    rng = cfg.get("commit_range", {})
    args = [
        "log",
        "--first-parent",
        "--no-merges",
        "--pretty=format:%H",
    ]
    if rng.get("since"):
        args.append(f"--since={rng['since']}")
    if rng.get("until"):
        args.append(f"--until={rng['until']}")
    args.extend(["--", "*.py"])

    lines = _git(repo, *args).splitlines()
    max_n = int(cfg.get("max_commits", 50))
    min_files = int(cfg.get("min_files_changed", 1))
    max_files = int(cfg.get("max_files_changed", 50))
    require_prod = bool(cfg.get("require_production_py", True))

    selected: list[str] = []
    for sha in lines:
        if not sha:
            continue
        try:
            _git(repo, "rev-parse", f"{sha}^")
        except subprocess.CalledProcessError:
            continue
        try:
            names = _git(repo, "diff-tree", "--no-commit-id", "--name-only", "-r", sha).splitlines()
        except subprocess.CalledProcessError:
            continue
        py = [n for n in names if n.endswith(".py")]
        if not (min_files <= len(py) <= max_files):
            continue
        if require_prod:
            prod = [
                n
                for n in py
                if not n.startswith("tests/")
                and "/tests/" not in n
                and not Path(n).name.startswith("test_")
            ]
            if not prod:
                continue
        selected.append(sha)
        if len(selected) >= max_n:
            break
    return selected


def _entity_refs(df: pd.DataFrame) -> list[EntityRef]:
    return [
        EntityRef(
            entity_id=row.entity_id,
            kind=row.kind,
            qualname=row.qualname,
            path=row.path,
        )
        for row in df.itertuples()
    ]


def _load_or_build_snapshot(repo: Path, sha: str, snap_root: Path) -> tuple[SnapshotTables, dict[str, Path]]:
    snap_dir = snap_root / sha[:12]
    ent_path = snap_dir / "entities.parquet"
    edge_path = snap_dir / "edges.parquet"
    meta_path = snap_dir / "snapshot_meta.json"
    if ent_path.exists() and edge_path.exists() and meta_path.exists():
        entities = pd.read_parquet(ent_path)
        edges = pd.read_parquet(edge_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        tables = SnapshotTables(
            repo_path=repo,
            sha=meta.get("sha", sha),
            entities=entities,
            edges=edges,
            tree_hash=meta.get("tree_hash", ""),
        )
        return tables, {"entities": ent_path, "edges": edge_path, "meta": meta_path}

    tables = build_snapshot(repo, sha, work_dir=snap_dir / "tree")
    paths = write_snapshot_tables(tables, snap_dir)
    return tables, paths


def build_labeled_sample(
    repo: Path,
    child_sha: str,
    out_dir: Path,
    repo_id: str,
    *,
    cochange_window: int = 5,
    temporal_fold: str | None = None,
) -> Sample:
    """Build one SCIB sample with T1 + T2 + bronze T3/T4 proxy labels."""
    parent_sha = _git(repo, "rev-parse", f"{child_sha}^")
    try:
        ts = int(_git(repo, "show", "-s", "--format=%ct", parent_sha))
    except subprocess.CalledProcessError:
        ts = None

    snap_root = out_dir / "snapshots"
    tables, paths = _load_or_build_snapshot(repo, parent_sha, snap_root)

    changed = _git(repo, "diff-tree", "--no-commit-id", "--name-only", "-r", child_sha).splitlines()
    changed_paths = [p for p in changed if p.endswith(".py")]
    changed_df = tables.entities[tables.entities["path"].isin(changed_paths)]
    changed_entities = _entity_refs(changed_df)

    cand_df = tables.entities[
        tables.entities["kind"].isin(["test", "function", "method", "class", "module"])
    ]
    candidates = _entity_refs(cand_df)
    candidate_ids = [c.entity_id for c in candidates]

    seed_ids = [
        e.entity_id for e in changed_entities if e.kind in {"function", "method", "module", "class"}
    ]
    t1_pos, t1_neg = structural_impact_labels(
        entities=tables.entities,
        edges=tables.edges,
        seed_ids=seed_ids,
        candidate_ids=candidate_ids,
        k=3,
    )
    t1 = LabelSet(
        task=TaskId.T1_STRUCTURAL,
        positives=t1_pos,
        negatives=t1_neg,
        tier=LabelTier.GOLD,
        notes="Deterministic k-hop structural reachability at parent snapshot",
    )

    fut_paths = future_changed_paths(repo, child_sha, max_commits=cochange_window)
    t2 = label_t2_cochange(
        entities=tables.entities,
        candidate_ids=candidate_ids,
        future_paths=fut_paths,
        exclude_paths=set(changed_paths),
    )

    t3, t4 = label_t3_t4_static_proxy(
        entities=tables.entities,
        edges=tables.edges,
        changed_entity_ids=[e.entity_id for e in changed_entities],
        candidates=[(c.entity_id, c.kind) for c in candidates],
    )

    sample = Sample(
        sample_id=f"{repo_id}::{parent_sha[:8]}::{child_sha[:8]}",
        repo_id=repo_id,
        parent_sha=parent_sha,
        child_sha=child_sha,
        timestamp_unix=ts,
        changed_entities=changed_entities,
        changed_paths=changed_paths,
        candidates=candidates,
        labels=[t1, t2, t3, t4],
        feature_refs=FeatureRefs(
            snapshot_dir=to_project_rel(snap_root / parent_sha[:12]),
            entity_table=to_project_rel(paths["entities"]),
            edge_table=to_project_rel(paths["edges"]),
            history_cutoff_sha=parent_sha,
            extra={"parent_tree_hash": tables.tree_hash},
        ),
        split_tags=SplitTags(
            temporal_fold=temporal_fold or repo_id.replace("/", "_"),
            repo_fold=repo_id,
            language="python",
        ),
        metadata={
            "labels_pending": False,
            "t3_tier": "bronze_static_proxy",
            "t4_tier": "bronze_static_proxy",
            "warning": (
                "T3/T4 are bronze static proxies, not observed failures. "
                "Do not claim behavioral prediction until gold/silver labels exist."
            ),
            "n_entities": int(len(tables.entities)),
            "n_edges": int(len(tables.edges)),
            "built_unix": int(time.time()),
        },
    )

    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    # Windows forbids ':' in filenames - sanitize sample_id for the path only.
    safe_id = sample.sample_id.replace("/", "_").replace(":", "__")
    target = samples_dir / f"{safe_id}.json"
    tmp = samples_dir / f"{safe_id}.json.tmp"
    tmp.write_text(sample.model_dump_json(indent=2), encoding="utf-8")
    tmp.replace(target)
    return sample


def build_repo_slice(
    config_path: Path,
    *,
    project_root: Path | None = None,
    out_dir: Path | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Build a versioned SCIB slice for one configured repository."""
    project_root = project_root or Path(__file__).resolve().parents[3]
    cfg = load_repo_config(config_path)
    repo = (project_root / cfg["local_path"]).resolve()
    if not (repo / ".git").exists():
        raise FileNotFoundError(f"Repository not found or not a git clone: {repo}")

    repo_id = cfg["repo_id"]
    slug = repo_id.split("/")[-1]
    out_dir = Path(out_dir or project_root / "data" / "scib" / "v0.1" / slug)
    out_dir.mkdir(parents=True, exist_ok=True)
    temporal_fold = cfg.get("temporal_fold") or f"{slug}_{cfg.get('commit_range', {}).get('since', '')[:4]}"

    commits = list_candidate_commits(repo, cfg)
    if limit is not None:
        commits = commits[:limit]

    samples: list[Sample] = []
    errors: list[dict[str, str]] = []
    for i, sha in enumerate(commits, 1):
        try:
            sample = build_labeled_sample(
                repo,
                sha,
                out_dir,
                repo_id,
                cochange_window=int(cfg.get("cochange_window", 5)),
                temporal_fold=str(temporal_fold),
            )
            samples.append(sample)
            print(f"[{i}/{len(commits)}] OK {sample.sample_id} changed={len(sample.changed_paths)}")
        except Exception as exc:  # noqa: BLE001 - collect and continue slice
            errors.append({"child_sha": sha, "error": repr(exc)})
            print(f"[{i}/{len(commits)}] FAIL {sha[:8]}: {exc}")

    manifest = {
        "repo_id": repo_id,
        "config": str(config_path),
        "n_requested": len(commits),
        "n_built": len(samples),
        "n_errors": len(errors),
        "sample_ids": [s.sample_id for s in samples],
        "errors": errors,
        "label_policy": {
            "T1": "gold_structural",
            "T2": "bronze_cochange_observational",
            "T3": "bronze_static_proxy_NOT_failures",
            "T4": "bronze_static_proxy",
        },
        "built_unix": int(time.time()),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest

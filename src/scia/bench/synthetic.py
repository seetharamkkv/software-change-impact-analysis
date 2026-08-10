"""Build the synthetic SCIB fixture repository and sample."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

from scia.graph.snapshot import build_snapshot, write_snapshot_tables
from scia.labels.structural import structural_impact_labels
from scia.labels.test_impact import label_t3_from_known_failures
from scia.paths import project_root, to_project_rel
from scia.schemas import (
    SCHEMA_VERSION,
    EntityRef,
    FeatureRefs,
    LabelSet,
    LabelTier,
    Sample,
    SplitTags,
    TaskId,
)

FIXTURE_ROOT = project_root() / "data" / "fixtures" / "synthetic_repo"
DEFAULT_OUT = project_root() / "data" / "scib" / "v0.1" / "synthetic"
# Fixed epoch for reproducible temporal placement of the synthetic fixture.
SYNTHETIC_TIMESTAMP_UNIX = 1_640_995_200  # 2022-01-01 UTC


PARENT_FILES = {
    "mod_a.py": '''\
"""Core helpers."""

def authenticate(user: str) -> bool:
    return bool(user)
''',
    "mod_b.py": '''\
"""Downstream consumer."""

from mod_a import authenticate

def login(user: str) -> str:
    if authenticate(user):
        return "ok"
    return "deny"
''',
    "test_b.py": '''\
"""Behavioral tests for mod_b."""

from mod_b import login

def test_login_ok():
    assert login("alice") == "ok"

def test_always_passes():
    """Control test: must not fail after the authenticate break."""
    assert True
''',
}

CHILD_FILES = {
    "mod_a.py": '''\
"""Core helpers."""

def authenticate(user: str) -> bool:
    # Breaking change: invert contract used by login().
    return not bool(user)
''',
    "mod_b.py": PARENT_FILES["mod_b.py"],
    "test_b.py": PARENT_FILES["test_b.py"],
}


def _git(repo: Path, *args: str) -> str:
    out = subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.STDOUT)
    return out.decode("utf-8", errors="replace").strip()


def _rmtree(path: Path) -> None:
    """Remove a tree, clearing read-only flags (needed for `.git` on Windows)."""

    def _onexc(func, p, _exc_info):
        os.chmod(p, stat.S_IWRITE)
        func(p)

    shutil.rmtree(path, onexc=_onexc)


def materialize_fixture(repo_dir: Path | None = None) -> Path:
    """Create (or recreate) the synthetic git repository with parent/child commits."""
    repo_dir = Path(repo_dir or FIXTURE_ROOT)
    if repo_dir.exists():
        _rmtree(repo_dir)
    repo_dir.mkdir(parents=True)

    subprocess.check_call(["git", "init"], cwd=repo_dir, stdout=subprocess.DEVNULL)
    subprocess.check_call(["git", "config", "user.email", "scia@example.com"], cwd=repo_dir)
    subprocess.check_call(["git", "config", "user.name", "SCIA Fixture"], cwd=repo_dir)

    for name, content in PARENT_FILES.items():
        (repo_dir / name).write_text(content, encoding="utf-8")
    subprocess.check_call(["git", "add", "."], cwd=repo_dir)
    subprocess.check_call(
        ["git", "commit", "-m", "parent: working auth/login"],
        cwd=repo_dir,
        stdout=subprocess.DEVNULL,
    )
    parent_sha = _git(repo_dir, "rev-parse", "HEAD")

    for name, content in CHILD_FILES.items():
        (repo_dir / name).write_text(content, encoding="utf-8")
    subprocess.check_call(["git", "add", "."], cwd=repo_dir)
    subprocess.check_call(
        ["git", "commit", "-m", "child: break authenticate contract"],
        cwd=repo_dir,
        stdout=subprocess.DEVNULL,
    )
    child_sha = _git(repo_dir, "rev-parse", "HEAD")

    (repo_dir / ".scia_fixture.json").write_text(
        json.dumps(
            {
                "parent_sha": parent_sha,
                "child_sha": child_sha,
                "failing_test_names": ["test_login_ok"],
                "changed_paths": ["mod_a.py"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return repo_dir


def _entity_ref_from_row(row) -> EntityRef:
    return EntityRef(
        entity_id=row["entity_id"],
        kind=row["kind"],
        qualname=row["qualname"],
        path=row["path"],
    )


def build_synthetic(
    repo_dir: Path | None = None,
    out_dir: Path | None = None,
    recreate_repo: bool = True,
) -> Sample:
    """Build the synthetic SCIB sample with known T3 ground truth."""
    if recreate_repo or not (repo_dir or FIXTURE_ROOT).exists():
        repo_dir = materialize_fixture(repo_dir)
    else:
        repo_dir = Path(repo_dir or FIXTURE_ROOT)

    meta = json.loads((repo_dir / ".scia_fixture.json").read_text(encoding="utf-8"))
    parent_sha = meta["parent_sha"]
    child_sha = meta["child_sha"]

    out_dir = Path(out_dir or DEFAULT_OUT)
    snap_dir = out_dir / "snapshots" / parent_sha[:12]
    parent_tables = build_snapshot(repo_dir, parent_sha, work_dir=snap_dir / "tree")
    paths = write_snapshot_tables(parent_tables, snap_dir)

    child_snap_dir = out_dir / "snapshots" / child_sha[:12]
    child_tables = build_snapshot(repo_dir, child_sha, work_dir=child_snap_dir / "tree")
    write_snapshot_tables(child_tables, child_snap_dir)

    changed_paths = set(meta["changed_paths"])
    changed_df = parent_tables.entities[parent_tables.entities["path"].isin(changed_paths)]
    changed_entities = [_entity_ref_from_row(r) for _, r in changed_df.iterrows()]

    cand_df = parent_tables.entities[
        parent_tables.entities["kind"].isin(["test", "function", "method", "class", "module"])
    ]
    candidates = [_entity_ref_from_row(r) for _, r in cand_df.iterrows()]

    failing_names = set(meta["failing_test_names"])
    test_rows = parent_tables.entities[parent_tables.entities["kind"] == "test"]
    failing_ids = [
        row["entity_id"] for _, row in test_rows.iterrows() if row["name"] in failing_names
    ]
    t3 = label_t3_from_known_failures(
        candidates=[c.entity_id for c in candidates if c.kind == "test"],
        failing_ids=failing_ids,
        tier=LabelTier.GOLD,
        notes="Synthetic fixture: authenticate contract inverted",
    )

    seed_ids = [c.entity_id for c in changed_entities if c.kind in {"function", "method", "module"}]
    t1_pos, t1_neg = structural_impact_labels(
        entities=parent_tables.entities,
        edges=parent_tables.edges,
        seed_ids=seed_ids,
        candidate_ids=[c.entity_id for c in candidates],
        k=3,
    )
    t1 = LabelSet(
        task=TaskId.T1_STRUCTURAL,
        positives=t1_pos,
        negatives=t1_neg,
        tier=LabelTier.GOLD,
    )

    failing_set = set(failing_ids)
    tests_edges = parent_tables.edges[parent_tables.edges["edge_type"] == "tests"]
    t4_pos = sorted(
        set(tests_edges[tests_edges["src_id"].isin(failing_set)]["dst_id"].tolist())
        & {c.entity_id for c in candidates if c.kind != "test"}
    )
    t4_cand = [c.entity_id for c in candidates if c.kind != "test"]
    t4 = LabelSet(
        task=TaskId.T4_COMPONENT_IMPACT,
        positives=t4_pos,
        negatives=sorted(set(t4_cand) - set(t4_pos)),
        tier=LabelTier.GOLD,
        notes="Mapped from failing tests via tests edges at parent snapshot",
    )

    sample = Sample(
        sample_id=f"synthetic::{parent_sha[:8]}::{child_sha[:8]}",
        repo_id="synthetic/fixture",
        parent_sha=parent_sha,
        child_sha=child_sha,
        timestamp_unix=SYNTHETIC_TIMESTAMP_UNIX,
        changed_entities=changed_entities,
        changed_paths=sorted(changed_paths),
        candidates=candidates,
        labels=[t1, t3, t4],
        feature_refs=FeatureRefs(
            snapshot_dir=to_project_rel(snap_dir),
            entity_table=to_project_rel(paths["entities"]),
            edge_table=to_project_rel(paths["edges"]),
            history_cutoff_sha=parent_sha,
            extra={
                "child_tree_hash": child_tables.tree_hash,
                "parent_tree_hash": parent_tables.tree_hash,
            },
        ),
        split_tags=SplitTags(temporal_fold="fixture", repo_fold="synthetic", language="python"),
        schema_version=SCHEMA_VERSION,
        metadata={"fixture": True},
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sample.json").write_text(sample.model_dump_json(indent=2), encoding="utf-8")
    return sample


def main() -> None:
    sample = build_synthetic()
    print(f"Wrote sample {sample.sample_id} (schema {sample.schema_version})")
    t3 = next(label for label in sample.labels if label.task == TaskId.T3_TEST_FAILURE)
    print(f"T3 positives: {t3.positives}")


if __name__ == "__main__":
    main()

"""
Expanded synthetic behavioral T3 suite (behavioral T3).

Multiple independent fixtures with observed failing tests after a contract break.
Clean gold for tabular learning - not structurally mapped mutation labels.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

from scia.graph.snapshot import build_snapshot, write_snapshot_tables
from scia.labels.structural import structural_impact_labels
from scia.schemas import (
    EntityRef,
    FeatureRefs,
    LabelSet,
    LabelTier,
    Sample,
    SplitTags,
    TaskId,
)

from scia.paths import default_python, project_root, to_project_rel

SUITE_ROOT = project_root() / "data" / "fixtures" / "synthetic_suite"
DEFAULT_OUT = project_root() / "data" / "scib" / "v0.2" / "synthetic_behavioral"
PYTHON = default_python()


SCENARIOS: list[dict] = [
    {
        "id": "auth_invert",
        "failing_tests": ["test_login_ok"],
        "parent": {
            "mod_a.py": "def authenticate(user: str) -> bool:\n    return bool(user)\n",
            "mod_b.py": (
                "from mod_a import authenticate\n\n"
                "def login(user: str) -> str:\n"
                "    return 'ok' if authenticate(user) else 'deny'\n"
            ),
            "test_b.py": (
                "from mod_b import login\n\n"
                "def test_login_ok():\n    assert login('alice') == 'ok'\n\n"
                "def test_control():\n    assert True\n"
            ),
        },
        "child": {
            "mod_a.py": "def authenticate(user: str) -> bool:\n    return not bool(user)\n",
        },
    },
    {
        "id": "login_raise",
        "failing_tests": ["test_login_ok"],
        "parent": {
            "mod_a.py": "def authenticate(user: str) -> bool:\n    return bool(user)\n",
            "mod_b.py": (
                "from mod_a import authenticate\n\n"
                "def login(user: str) -> str:\n"
                "    if not authenticate(user):\n"
                "        return 'deny'\n"
                "    return 'ok'\n"
            ),
            "test_b.py": (
                "from mod_b import login\n\n"
                "def test_login_ok():\n    assert login('alice') == 'ok'\n\n"
                "def test_control():\n    assert True\n"
            ),
        },
        "child": {
            "mod_b.py": (
                "from mod_a import authenticate\n\n"
                "def login(user: str) -> str:\n"
                "    raise RuntimeError('broken login')\n"
            ),
        },
    },
    {
        "id": "wrong_return",
        "failing_tests": ["test_login_ok", "test_login_empty"],
        "parent": {
            "mod_a.py": "def authenticate(user: str) -> bool:\n    return bool(user)\n",
            "mod_b.py": (
                "from mod_a import authenticate\n\n"
                "def login(user: str) -> str:\n"
                "    return 'ok' if authenticate(user) else 'deny'\n"
            ),
            "test_b.py": (
                "from mod_b import login\n\n"
                "def test_login_ok():\n    assert login('alice') == 'ok'\n\n"
                "def test_login_empty():\n    assert login('') == 'deny'\n\n"
                "def test_control():\n    assert True\n"
            ),
        },
        "child": {
            "mod_b.py": (
                "from mod_a import authenticate\n\n"
                "def login(user: str) -> str:\n"
                "    return 'deny' if authenticate(user) else 'ok'\n"
            ),
        },
    },
    {
        "id": "helper_crash",
        "failing_tests": ["test_format_ok"],
        "parent": {
            "util.py": "def fmt(x: int) -> str:\n    return f'n={x}'\n",
            "svc.py": "from util import fmt\n\ndef show(x: int) -> str:\n    return fmt(x)\n",
            "test_svc.py": (
                "from svc import show\n\n"
                "def test_format_ok():\n    assert show(3) == 'n=3'\n\n"
                "def test_control():\n    assert True\n"
            ),
        },
        "child": {
            "util.py": "def fmt(x: int) -> str:\n    return 1 / 0\n",
        },
    },
    {
        "id": "multi_hop",
        "failing_tests": ["test_pipeline"],
        "parent": {
            "a.py": "def seed(x):\n    return x + 1\n",
            "b.py": "from a import seed\n\ndef mid(x):\n    return seed(x) * 2\n",
            "c.py": "from b import mid\n\ndef pipe(x):\n    return mid(x)\n",
            "test_pipe.py": (
                "from c import pipe\n\n"
                "def test_pipeline():\n    assert pipe(1) == 4\n\n"
                "def test_control():\n    assert True\n"
            ),
        },
        "child": {
            "a.py": "def seed(x):\n    return x - 1\n",
        },
    },
]


def _git(repo: Path, *args: str) -> str:
    out = subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.STDOUT)
    return out.decode("utf-8", errors="replace").strip()


def _rmtree(path: Path) -> None:
    def _onexc(func, p, _exc_info):
        try:
            os.chmod(p, stat.S_IWRITE)
            func(p)
        except OSError:
            pass

    if path.exists():
        shutil.rmtree(path, onexc=_onexc)


def _write_files(repo: Path, files: dict[str, str]) -> None:
    for name, content in files.items():
        (repo / name).write_text(content, encoding="utf-8")


def _build_one(scenario: dict, out_root: Path) -> Sample:
    sid = scenario["id"]
    repo = SUITE_ROOT / sid
    _rmtree(repo)
    repo.mkdir(parents=True)
    subprocess.check_call(["git", "init"], cwd=repo, stdout=subprocess.DEVNULL)
    subprocess.check_call(["git", "config", "user.email", "scia@example.com"], cwd=repo)
    subprocess.check_call(["git", "config", "user.name", "scia"], cwd=repo)

    parent_files = dict(scenario["parent"])
    child_patch = dict(scenario["child"])
    _write_files(repo, parent_files)
    subprocess.check_call(["git", "add", "-A"], cwd=repo, stdout=subprocess.DEVNULL)
    subprocess.check_call(
        ["git", "commit", "-m", f"parent {sid}"], cwd=repo, stdout=subprocess.DEVNULL
    )
    parent_sha = _git(repo, "rev-parse", "HEAD")

    child_files = dict(parent_files)
    child_files.update(child_patch)
    _write_files(repo, child_files)
    subprocess.check_call(["git", "add", "-A"], cwd=repo, stdout=subprocess.DEVNULL)
    subprocess.check_call(
        ["git", "commit", "-m", f"child break {sid}"], cwd=repo, stdout=subprocess.DEVNULL
    )
    child_sha = _git(repo, "rev-parse", "HEAD")
    ts = int(_git(repo, "show", "-s", "--format=%ct", parent_sha))

    # Child HEAD should fail
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo)
    proc = subprocess.run(
        [str(PYTHON), "-m", "pytest", "-q", "--tb=no"],
        cwd=str(repo),
        capture_output=True,
        text=True,
        env=env,
    )
    if proc.returncode == 0:
        raise RuntimeError(f"scenario {sid}: child expected to fail pytest")

    snap_dir = out_root / "snapshots" / sid
    tables = build_snapshot(repo, parent_sha, work_dir=snap_dir / "tree")
    paths = write_snapshot_tables(tables, snap_dir)
    ents = tables.entities

    changed_paths = sorted(child_patch.keys())
    changed_df = ents[ents["path"].isin(changed_paths)]
    changed_entities = [
        EntityRef(entity_id=r.entity_id, kind=r.kind, qualname=r.qualname, path=r.path)
        for r in changed_df.itertuples()
    ]
    cands_df = ents[ents["kind"].isin(["test", "function", "method", "class", "module"])]
    candidates = [
        EntityRef(entity_id=r.entity_id, kind=r.kind, qualname=r.qualname, path=r.path)
        for r in cands_df.itertuples()
    ]
    candidate_ids = [c.entity_id for c in candidates]
    seed_ids = [
        e.entity_id for e in changed_entities if e.kind in {"function", "method", "module", "class"}
    ]
    t1_pos, t1_neg = structural_impact_labels(
        entities=ents,
        edges=tables.edges,
        seed_ids=seed_ids,
        candidate_ids=candidate_ids,
        k=3,
    )

    fail_names = set(scenario["failing_tests"])
    test_ents = ents[ents["kind"] == "test"]
    t3_pos = sorted(test_ents[test_ents["name"].isin(fail_names)]["entity_id"].tolist())
    t3_neg = sorted(test_ents[~test_ents["name"].isin(fail_names)]["entity_id"].tolist())
    if not t3_pos:
        raise RuntimeError(f"scenario {sid}: no T3 positives matched {fail_names}")

    prod = set(ents[ents["kind"] != "test"]["entity_id"])
    if not tables.edges.empty:
        te = tables.edges[tables.edges["edge_type"] == "tests"]
        linked = set(te[te["src_id"].isin(t3_pos)]["dst_id"].tolist())
        t4_pos = sorted(linked & prod)
    else:
        t4_pos = []
    t4_neg = sorted(prod - set(t4_pos))

    sample = Sample(
        sample_id=f"synthetic/behavioral::{sid}",
        repo_id=f"synthetic/behavioral/{sid}",
        parent_sha=parent_sha,
        child_sha=child_sha,
        timestamp_unix=ts,
        changed_entities=changed_entities,
        changed_paths=changed_paths,
        candidates=candidates,
        labels=[
            LabelSet(
                task=TaskId.T1_STRUCTURAL,
                positives=t1_pos,
                negatives=t1_neg,
                tier=LabelTier.GOLD,
            ),
            LabelSet(
                task=TaskId.T3_TEST_FAILURE,
                positives=t3_pos,
                negatives=t3_neg,
                tier=LabelTier.GOLD,
                notes=f"synthetic_behavioral:{sid}; child pytest fails these tests",
            ),
            LabelSet(
                task=TaskId.T4_COMPONENT_IMPACT,
                positives=t4_pos,
                negatives=t4_neg,
                tier=LabelTier.GOLD,
                notes="from tests edges of failing tests",
            ),
        ],
        feature_refs=FeatureRefs(
            snapshot_dir=to_project_rel(snap_dir),
            entity_table=to_project_rel(paths["entities"]),
            edge_table=to_project_rel(paths["edges"]),
            history_cutoff_sha=parent_sha,
        ),
        split_tags=SplitTags(
            temporal_fold="synthetic_behavioral_v02",
            repo_fold=f"synthetic/{sid}",
            language="python",
        ),
        metadata={"label_track": "behavioral_gold", "scenario": sid},
    )
    samples_dir = out_root / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    (samples_dir / f"{sid}.json").write_text(sample.model_dump_json(indent=2), encoding="utf-8")
    return sample


def build_synthetic_behavioral_suite(out_dir: Path | None = None) -> dict:
    out_dir = Path(out_dir or DEFAULT_OUT)
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_ids = []
    for sc in SCENARIOS:
        s = _build_one(sc, out_dir)
        t3 = next(l for l in s.labels if l.task == TaskId.T3_TEST_FAILURE)
        sample_ids.append(s.sample_id)
        print(f"OK {s.sample_id} t3_pos={len(t3.positives)}", flush=True)
    manifest = {
        "track": "behavioral_gold",
        "n": len(sample_ids),
        "sample_ids": sample_ids,
        "note": "Clean synthetic behavioral T3; not mutation-mapped",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    print(build_synthetic_behavioral_suite())


if __name__ == "__main__":
    main()

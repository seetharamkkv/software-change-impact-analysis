"""
Gold T3 labeling via pytest replay (benchmark setup).

Method: materialize parent tree, overlay production files from child (exclude
tests), run a fixed offline-friendly pytest suite. Failures beyond clean-parent
failures are gold T3 positives.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path

from scia.paths import default_python

DEFAULT_SUITE = [
    "tests/test_structures.py",
    "tests/test_hooks.py",
    "tests/test_help.py",
    "tests/test_utils.py",
    "tests/test_packages.py",
    "tests/test_adapters.py",
]

# Skip known environment-sensitive tests that flake across historical SHAs.
DEFAULT_PYTEST_K = (
    "not should_bypass_proxies_pass_only_hostname and not test_idna_with_version_attribute "
    "and not test_idna_without_version_attribute"
)

PYTHON = default_python()


@dataclass
class PytestRunResult:
    sha_or_tag: str
    mode: str
    failing_nodeids: list[str] = field(default_factory=list)
    passing_count: int = 0
    failing_count: int = 0
    error: str | None = None
    duration_sec: float = 0.0


def _rmtree(path: Path) -> None:
    """Best-effort delete; on Windows prefer unique dirs over fighting file locks."""

    def _onerror(func, p, _exc_info):
        try:
            os.chmod(p, stat.S_IWRITE)
            func(p)
        except OSError:
            pass

    if not path.exists():
        return
    for _ in range(3):
        try:
            shutil.rmtree(path, onerror=_onerror)
            return
        except OSError:
            time.sleep(0.5)
    # Last resort: rename aside so materialize can proceed
    trash = path.with_name(path.name + f".trash_{int(time.time())}")
    try:
        path.rename(trash)
    except OSError:
        pass


def _git(repo: Path, *args: str) -> str:
    out = subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.STDOUT)
    return out.decode("utf-8", errors="replace").strip()


def _git_bytes(repo: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.STDOUT)


def is_production_path(path: str) -> bool:
    p = path.replace("\\", "/")
    if not p.endswith(".py"):
        return False
    if p.startswith("tests/") or "/tests/" in p:
        return False
    if Path(p).name.startswith("test_"):
        return False
    if p in {"setup.py"} or p.startswith("docs/"):
        return False
    return p.startswith("src/requests/") or p.startswith("requests/")


def materialize_tree(repo: Path, sha: str, dest: Path) -> None:
    _rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    listing = _git(repo, "ls-tree", "-r", "--name-only", sha).splitlines()
    keep_prefix = ("tests/", "requests/", "src/", "src/requests/")
    keep_files = {
        "setup.py",
        "setup.cfg",
        "pyproject.toml",
        "pytest.ini",
        "tox.ini",
        "requirements-dev.txt",
        "requirements.txt",
        "MANIFEST.in",
        "README.md",
        "README.rst",
        "LICENSE",
        "NOTICE",
        "AUTHORS.rst",
        "HISTORY.md",
    }
    for rel in listing:
        if not (
            rel.endswith(".py")
            or rel in keep_files
            or rel.endswith(".cfg")
            or rel.endswith(".toml")
            or rel.endswith(".ini")
            or rel.endswith(".md")
            or rel.endswith(".rst")
            or rel.startswith(keep_prefix)
        ):
            continue
        try:
            data = _git_bytes(repo, "show", f"{sha}:{rel}")
        except subprocess.CalledProcessError:
            continue
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)


def overlay_child_production(repo: Path, child_sha: str, dest: Path, prod_paths: list[str]) -> list[str]:
    applied: list[str] = []
    child_paths = set(_git(repo, "ls-tree", "-r", "--name-only", child_sha).splitlines())
    for rel in prod_paths:
        target = dest / rel
        if rel in child_paths:
            data = _git_bytes(repo, "show", f"{child_sha}:{rel}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            applied.append(rel)
        elif target.exists():
            target.unlink()
            applied.append(rel + " (deleted)")
    return applied


def _classname_to_nodeid(classname: str, name: str, file_attr: str) -> str:
    """Build a pytest-like nodeid from junit classname/name/file."""
    file_attr = (file_attr or "").replace("\\", "/")
    parts = [p for p in classname.split(".") if p]
    if file_attr:
        path = file_attr
    elif parts:
        # tests.test_help -> tests/test_help.py
        # tests.test_utils.TestFoo -> tests/test_utils.py
        if parts[-1][:1].isupper():
            path = "/".join(parts[:-1]) + ".py"
        else:
            path = "/".join(parts) + ".py"
    else:
        path = "unknown.py"

    if parts and parts[-1][:1].isupper():
        return f"{path}::{parts[-1]}::{name}"
    return f"{path}::{name}"


def parse_junit_failures(junit_path: Path) -> tuple[list[str], int]:
    if not junit_path.exists():
        return [], 0
    root = ET.parse(junit_path).getroot()
    failing: list[str] = []
    passed = 0
    for case in root.findall(".//testcase"):
        name = case.attrib.get("name", "")
        classname = case.attrib.get("classname", "")
        file_attr = case.attrib.get("file") or ""
        failed = case.find("failure") is not None or case.find("error") is not None
        if not failed:
            passed += 1
            continue
        failing.append(_classname_to_nodeid(classname, name, file_attr))
    return sorted(set(failing)), passed


def _cache_path(cache_dir: Path, mode: str, tag: str) -> Path:
    safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", f"{mode}_{tag}")
    return cache_dir / f"{safe}.json"


def run_pytest_suite(
    work_dir: Path,
    *,
    sha_or_tag: str,
    mode: str,
    suite: list[str] | None = None,
    timeout_sec: int = 180,
    cache_dir: Path | None = None,
) -> PytestRunResult:
    suite = suite or DEFAULT_SUITE
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cp = _cache_path(cache_dir, mode, sha_or_tag)
        if cp.exists():
            return PytestRunResult(**json.loads(cp.read_text(encoding="utf-8")))

    existing = [p for p in suite if (work_dir / p).exists()]
    if not existing:
        return PytestRunResult(sha_or_tag=sha_or_tag, mode=mode, error="no suite files present")

    # Prefer PYTHONPATH over pip install -e (historical checkouts often lack README packaging files).
    env = os.environ.copy()
    if (work_dir / "src" / "requests").is_dir():
        env["PYTHONPATH"] = str((work_dir / "src").resolve())
    elif (work_dir / "requests").is_dir():
        env["PYTHONPATH"] = str(work_dir.resolve())
    else:
        return PytestRunResult(
            sha_or_tag=sha_or_tag,
            mode=mode,
            error="could not locate requests package directory",
        )

    junit = work_dir / f"junit_{mode}.xml"
    t0 = time.time()
    proc = subprocess.run(
        [
            str(PYTHON),
            "-m",
            "pytest",
            *existing,
            "-q",
            "--tb=line",
            "--continue-on-collection-errors",
            "-k",
            DEFAULT_PYTEST_K,
            f"--timeout={min(timeout_sec, 120)}",
            f"--junitxml={junit}",
        ],
        cwd=str(work_dir),
        capture_output=True,
        text=True,
        env=env,
    )
    duration = time.time() - t0
    failing, passed = parse_junit_failures(junit)
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")

    # Fallback: parse FAILED / ERROR lines
    if not failing and proc.returncode not in (0,):
        for line in out.splitlines():
            if line.startswith("FAILED "):
                failing.append(line.removeprefix("FAILED ").strip().split()[0])
            elif line.startswith("ERROR "):
                # ERROR tests/test_foo.py - ImportError...
                token = line.removeprefix("ERROR ").strip().split()[0]
                failing.append(token)

    intentional_mutant = "SCIA_MUTANT" in out
    error = None
    if proc.returncode not in (0, 1, 2) and not intentional_mutant:
        # rc=2 often collection errors; allow if we captured ERROR nodeids
        if not failing:
            error = f"pytest rc={proc.returncode}: {out[-300:]}"
    elif proc.returncode not in (0, 1) and not failing and not intentional_mutant:
        error = f"pytest rc={proc.returncode}: {out[-300:]}"

    result = PytestRunResult(
        sha_or_tag=sha_or_tag,
        mode=mode,
        failing_nodeids=sorted(set(failing)),
        passing_count=passed,
        failing_count=len(set(failing)),
        error=error,
        duration_sec=duration,
    )
    if cache_dir is not None and result.error is None:
        _cache_path(cache_dir, mode, sha_or_tag).write_text(
            json.dumps(asdict(result), indent=2), encoding="utf-8"
        )
    return result


def nodeid_to_test_name(nodeid: str) -> tuple[str, str]:
    path_part, _, rest = nodeid.partition("::")
    path = path_part.replace("\\", "/")
    name = rest.split("::")[-1]
    name = re.sub(r"\[.*\]$", "", name)
    return path, name


def map_nodeids_to_entity_ids(nodeids: list[str], entities) -> list[str]:
    if entities is None or len(entities) == 0:
        return []
    tests = entities[entities["kind"] == "test"]
    out: list[str] = []
    for nid in nodeids:
        path, name = nodeid_to_test_name(nid)
        matches = tests[(tests["path"] == path) & (tests["name"] == name)]
        if matches.empty:
            matches = tests[tests["path"].str.endswith(path) & (tests["name"] == name)]
        if matches.empty:
            # last resort: unique name
            by_name = tests[tests["name"] == name]
            if len(by_name) == 1:
                matches = by_name
        out.extend(matches["entity_id"].tolist())
    return sorted(set(out))


def gold_t3_for_commit(
    repo: Path,
    parent_sha: str,
    child_sha: str,
    changed_paths: list[str],
    *,
    work_root: Path,
    cache_dir: Path,
    suite: list[str] | None = None,
) -> dict:
    prod_paths = [p for p in changed_paths if is_production_path(p)]
    meta = {
        "parent_sha": parent_sha,
        "child_sha": child_sha,
        "prod_paths": prod_paths,
        "skipped": False,
        "skip_reason": None,
    }
    if not prod_paths:
        meta["skipped"] = True
        meta["skip_reason"] = "no_production_paths"
        return {**meta, "failing_nodeids": [], "n_gold": 0}

    tag = f"{parent_sha[:12]}__{child_sha[:12]}"
    cached = _cache_path(cache_dir, "gold_summary", tag)
    if cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))

    work_root.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Unique dirs avoid Windows file-lock collisions across runs
    run_id = f"{tag}_{int(time.time())}"

    # Clean parent (skip materialize if cached run exists)
    parent_clean_cache = _cache_path(cache_dir, "parent_clean", parent_sha)
    if parent_clean_cache.exists():
        parent_clean = PytestRunResult(**json.loads(parent_clean_cache.read_text(encoding="utf-8")))
    else:
        parent_clean_dir = work_root / f"clean_{parent_sha[:12]}_{run_id}"
        materialize_tree(repo, parent_sha, parent_clean_dir)
        parent_clean = run_pytest_suite(
            parent_clean_dir,
            sha_or_tag=parent_sha,
            mode="parent_clean",
            suite=suite,
            cache_dir=cache_dir,
        )
        _rmtree(parent_clean_dir)

    # Parent + production overlay from child
    plus_cache = _cache_path(cache_dir, "parent_plus_prod", tag)
    if plus_cache.exists():
        parent_plus = PytestRunResult(**json.loads(plus_cache.read_text(encoding="utf-8")))
    else:
        parent_plus_dir = work_root / f"prod_{run_id}"
        materialize_tree(repo, parent_sha, parent_plus_dir)
        overlay_child_production(repo, child_sha, parent_plus_dir, prod_paths)
        parent_plus = run_pytest_suite(
            parent_plus_dir,
            sha_or_tag=tag,
            mode="parent_plus_prod",
            suite=suite,
            cache_dir=cache_dir,
        )
        _rmtree(parent_plus_dir)

    parent_fail = set(parent_clean.failing_nodeids)
    prod_fail = set(parent_plus.failing_nodeids)
    gold = sorted(prod_fail - parent_fail)

    # Ambiguous only when the harness itself failed. Shared env flakes on parent
    # are subtracted via set-difference and do NOT invalidate empty/non-empty gold.
    ambiguous = False
    notes = []
    if parent_clean.error:
        notes.append(f"parent_clean_error:{parent_clean.error}")
        ambiguous = True
    if parent_plus.error:
        notes.append(f"parent_plus_error:{parent_plus.error}")
        ambiguous = True
    if parent_fail:
        notes.append(f"parent_env_failures:{len(parent_fail)}")

    result = {
        **meta,
        "failing_nodeids": gold,
        "parent_clean_failures": sorted(parent_fail),
        "parent_plus_failures": sorted(prod_fail),
        "n_gold": len(gold),
        "ambiguous": ambiguous,
        "notes": notes,
        "parent_plus_duration_sec": parent_plus.duration_sec,
        "parent_clean_duration_sec": parent_clean.duration_sec,
    }
    cached.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result

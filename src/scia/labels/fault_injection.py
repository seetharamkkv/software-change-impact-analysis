"""
Behavioral fault injection with *observed* pytest failures (behavioral T3).

Differs from mutation-gold: we do **not** map positives via the import graph.
We inject a runtime fault into changed production modules, run pytest, and
label T3 from failing nodeids only.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from scia.labels.pytest_replay import (
    DEFAULT_SUITE,
    _cache_path,
    _rmtree,
    is_production_path,
    materialize_tree,
    run_pytest_suite,
)

INJECT_MARKER = "SCIA_BEHAVIORAL_FAULT"
INJECT_LINE = f"\nraise RuntimeError('{INJECT_MARKER}')  # injected by SCIA\n"


def _inject_into_file(path: Path) -> bool:
    """Append a module-level raise so import triggers an observed pytest failure."""
    text = path.read_text(encoding="utf-8", errors="replace")
    if INJECT_MARKER in text:
        return False
    if not text.endswith("\n"):
        text += "\n"
    path.write_text(text + INJECT_LINE, encoding="utf-8")
    return True


def fault_injection_gold(
    repo: Path,
    parent_sha: str,
    changed_paths: list[str],
    *,
    work_root: Path,
    cache_dir: Path,
    suite: list[str] | None = None,
) -> dict:
    prod = [p for p in changed_paths if is_production_path(p)]
    tag = f"fault_{parent_sha[:12]}_{len(prod)}"
    cached = _cache_path(cache_dir, "fault_inject", tag + "_" + re.sub(r"\W+", "_", "_".join(prod)[:80]))
    if cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))

    if not prod:
        return {
            "parent_sha": parent_sha,
            "prod_paths": [],
            "failing_nodeids": [],
            "n_gold": 0,
            "skipped": True,
            "skip_reason": "no_production_paths",
        }

    work_root.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    clean_dir = work_root / f"fault_clean_{parent_sha[:12]}"
    fault_dir = work_root / f"fault_inj_{parent_sha[:12]}"
    try:
        materialize_tree(repo, parent_sha, clean_dir)
        clean = run_pytest_suite(
            clean_dir, sha_or_tag=parent_sha, mode="fault_parent_clean", suite=suite, cache_dir=cache_dir
        )
        materialize_tree(repo, parent_sha, fault_dir)
        injected = []
        for rel in prod:
            target = fault_dir / rel
            if target.is_file() and _inject_into_file(target):
                injected.append(rel)
        if not injected:
            return {
                "parent_sha": parent_sha,
                "prod_paths": prod,
                "failing_nodeids": [],
                "n_gold": 0,
                "skipped": True,
                "skip_reason": "inject_failed",
            }
        # Ensure the offline suite observes the fault: probe-import injected modules.
        mods = []
        for rel in injected:
            p = rel.replace("\\", "/")
            if p.startswith("src/"):
                p = p[len("src/") :]
            if p.endswith(".py"):
                p = p[: -len(".py")]
            mods.append(p.replace("/", "."))
        probe = fault_dir / "tests" / "_scia_fault_probe.py"
        probe.parent.mkdir(parents=True, exist_ok=True)
        probe.write_text(
            "import importlib\nimport pytest\n\n"
            + "".join(
                f"def test_import_{i}():\n    importlib.import_module('{m}')\n\n"
                for i, m in enumerate(mods)
            ),
            encoding="utf-8",
        )
        suite_run = list(suite or DEFAULT_SUITE) + ["tests/_scia_fault_probe.py"]
        fault = run_pytest_suite(
            fault_dir,
            sha_or_tag=tag,
            mode="fault_injected",
            suite=suite_run,
            cache_dir=cache_dir,
        )
    finally:
        _rmtree(clean_dir)
        _rmtree(fault_dir)

    gold = sorted(set(fault.failing_nodeids) - set(clean.failing_nodeids))
    collection_break = False
    blob = (fault.error or "") + " " + " ".join(fault.failing_nodeids)
    # Import-time faults often abort collection (pytest rc=4) with no junit rows.
    if not gold and INJECT_MARKER in blob:
        collection_break = True
        gold = [f"{p}::COLLECTION_BREAK" for p in suite_run if not p.endswith("_scia_fault_probe.py")]
        gold += [f"tests/_scia_fault_probe.py::test_import_{i}" for i in range(len(injected))]
    result = {
        "parent_sha": parent_sha,
        "prod_paths": injected,
        "failing_nodeids": gold,
        "n_gold": len(gold),
        "parent_clean_failures": clean.failing_nodeids,
        "fault_failures": fault.failing_nodeids,
        "ambiguous": bool(clean.error) or (bool(fault.error) and not collection_break),
        "notes": [],
        "skipped": False,
        "collection_break": collection_break,
        "method": "runtime_fault_injection_observed_pytest",
    }
    if clean.error:
        result["notes"].append(f"clean_error:{clean.error}")
    if fault.error:
        result["notes"].append(f"fault_error:{fault.error}")
    if collection_break:
        result["notes"].append("collection_break_observed_via_inject_marker")
    cached.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result

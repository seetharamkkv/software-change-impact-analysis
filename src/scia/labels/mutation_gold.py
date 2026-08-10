"""
Mutation-gold T3 labels (benchmark setup).

For each changed production module, break the module at import time on the
parent tree and run the offline pytest suite. Newly failing tests are treated
as gold behavioral dependents of that module.

This complements production-overlay replay (which is often empty on green
mainline commits) with a controlled, reproducible fault.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from scia.labels.pytest_replay import (
    DEFAULT_SUITE,
    PytestRunResult,
    _cache_path,
    _rmtree,
    is_production_path,
    materialize_tree,
    run_pytest_suite,
)

MUTANT_BANNER = (
    "\n\n# --- SCIA mutation gold ---\n"
    "raise ImportError('SCIA_MUTANT: intentional break for change-impact labeling')\n"
)


def _break_module(path: Path) -> None:
    text = path.read_text(encoding="utf-8", errors="replace")
    if "SCIA_MUTANT" in text:
        return
    path.write_text(text + MUTANT_BANNER, encoding="utf-8")


def mutant_gold_for_commit(
    repo: Path,
    parent_sha: str,
    child_sha: str,
    changed_paths: list[str],
    *,
    work_root: Path,
    cache_dir: Path,
    suite: list[str] | None = None,
) -> dict:
    prod_paths = sorted({p for p in changed_paths if is_production_path(p)})
    # Prefer non-version modules for mutation
    mutate_paths = [p for p in prod_paths if not p.endswith("__version__.py")]
    meta = {
        "parent_sha": parent_sha,
        "child_sha": child_sha,
        "prod_paths": prod_paths,
        "mutate_paths": mutate_paths,
        "method": "import_break_mutation",
        "skipped": False,
        "skip_reason": None,
    }
    if not mutate_paths:
        meta["skipped"] = True
        meta["skip_reason"] = "no_mutable_production_paths"
        return {**meta, "failing_nodeids": [], "n_gold": 0, "ambiguous": False, "notes": []}

    tag = f"{parent_sha[:12]}__{child_sha[:12]}"
    cached = _cache_path(cache_dir, "mutant_gold_summary", tag)
    if cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))

    suite = suite or DEFAULT_SUITE
    work_root.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Clean parent baseline (reuse pytest_replay cache if present)
    parent_clean_cache = _cache_path(cache_dir, "parent_clean", parent_sha)
    if parent_clean_cache.exists():
        parent_clean = PytestRunResult(**json.loads(parent_clean_cache.read_text(encoding="utf-8")))
    else:
        clean_dir = work_root / f"mut_clean_{parent_sha[:12]}_{int(time.time())}"
        materialize_tree(repo, parent_sha, clean_dir)
        parent_clean = run_pytest_suite(
            clean_dir,
            sha_or_tag=parent_sha,
            mode="parent_clean",
            suite=suite,
            cache_dir=cache_dir,
        )
        _rmtree(clean_dir)

    mutant_dir = work_root / f"mutant_{tag}_{int(time.time())}"
    materialize_tree(repo, parent_sha, mutant_dir)
    applied = []
    for rel in mutate_paths:
        target = mutant_dir / rel
        if target.exists():
            _break_module(target)
            applied.append(rel)

    mutant_run = run_pytest_suite(
        mutant_dir,
        sha_or_tag=f"mutant_{tag}",
        mode="mutant_import_break",
        suite=suite,
        cache_dir=cache_dir,
    )
    _rmtree(mutant_dir)

    parent_fail = set(parent_clean.failing_nodeids)
    mut_fail = set(mutant_run.failing_nodeids)
    gold = sorted(mut_fail - parent_fail)

    notes = []
    if parent_clean.error:
        notes.append(f"parent_clean_error:{parent_clean.error}")
    if mutant_run.error:
        notes.append(f"mutant_error:{mutant_run.error}")
    if parent_fail:
        notes.append(f"parent_env_failures:{len(parent_fail)}")

    # Intentional import-break may surface as collection ERROR files; that is success.
    intentional_ok = (not mutant_run.error) or ("SCIA_MUTANT" in (mutant_run.error or ""))
    collection_break = False
    if intentional_ok and not gold and applied:
        # Do not invent structural positives from the static graph.
        notes.append("collection_break_without_nodeids")
        collection_break = True
        ambiguous = True
    else:
        ambiguous = bool(parent_clean.error) or (
            bool(mutant_run.error) and "SCIA_MUTANT" not in (mutant_run.error or "")
        )

    result = {
        **meta,
        "mutate_paths_applied": applied,
        "failing_nodeids": gold,
        "parent_clean_failures": sorted(parent_fail),
        "mutant_failures": sorted(mut_fail),
        "n_gold": len(gold),
        "ambiguous": ambiguous,
        "notes": notes,
        "mutant_duration_sec": mutant_run.duration_sec,
        "collection_break": collection_break,
        "skipped_no_observed_nodeids": collection_break and not gold,
    }
    cached.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result

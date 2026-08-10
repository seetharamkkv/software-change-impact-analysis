#!/usr/bin/env python
"""
Systems latency benches on real medium checkouts + optional synth 10k.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
import tracemalloc
from pathlib import Path


from scia.index.incremental import RepoIndexer, _iter_py_files  # noqa: E402
from scia.schemas import TaskId  # noqa: E402
from scia.serve.pipeline import analyze_repo  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "eval_runs"

REAL_REPOS = [
    ("requests", ROOT / "data/repos/requests"),
    ("flask", ROOT / "data/repos/flask"),
    ("httpx", ROOT / "data/repos/httpx"),
    ("click", ROOT / "data/repos/click"),
]


def _count_py(repo: Path) -> int:
    return len(_iter_py_files(repo))


def _bench(repo: Path, label: str, *, history_commits: int = 100) -> dict:
    index_dir = ROOT / "data" / "repos" / "_worktrees" / f"e4_index_{label}"
    if index_dir.exists():
        shutil.rmtree(index_dir, ignore_errors=True)
    n_py = _count_py(repo)
    indexer = RepoIndexer(repo, index_dir=index_dir, max_history_commits=history_commits)

    tracemalloc.start()
    t0 = time.perf_counter()
    cold = indexer.cold_index()
    cold_s = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    py_files = _iter_py_files(repo)
    prod = [
        p
        for p in py_files
        if "test" not in p.as_posix().lower()
        and "docs" not in p.parts
        and "examples" not in p.parts
    ]
    target = (prod or py_files)[min(2, len(prod or py_files) - 1)]
    rel = target.relative_to(repo).as_posix()
    original = target.read_text(encoding="utf-8", errors="replace")
    try:
        inc_times = []
        for i in range(5):
            target.write_text(original + f"\n# scia e4 {i}\n", encoding="utf-8")
            t1 = time.perf_counter()
            indexer.incremental_update([rel])
            inc_times.append(time.perf_counter() - t1)

        pred_times = []
        for _ in range(5):
            t2 = time.perf_counter()
            analyze_repo(
                repo,
                changed_paths=[rel],
                index_dir=index_dir,
                tasks=[TaskId.T3_TEST_FAILURE, TaskId.T4_COMPONENT_IMPACT],
                top_k=10,
            )
            pred_times.append(time.perf_counter() - t2)
    finally:
        target.write_text(original, encoding="utf-8")

    disk = sum(p.stat().st_size for p in index_dir.rglob("*") if p.is_file())
    inc_sorted = sorted(inc_times)
    pred_sorted = sorted(pred_times)
    return {
        "label": label,
        "repo": str(repo),
        "n_py_files": n_py,
        "cold_entities": cold.store.meta.n_entities,
        "cold_edges": cold.store.meta.n_edges,
        "cold_index_s": cold_s,
        "incremental_p50_s": inc_sorted[len(inc_sorted) // 2],
        "incremental_p95_s": inc_sorted[int(0.95 * (len(inc_sorted) - 1))],
        "predict_p50_s": pred_sorted[len(pred_sorted) // 2],
        "predict_p95_s": pred_sorted[int(0.95 * (len(pred_sorted) - 1))],
        "peak_tracemalloc_mb": peak / (1024 * 1024),
        "index_disk_mb": disk / (1024 * 1024),
        "touched_path": rel,
    }


def _synth_10k() -> dict:
    td = Path(tempfile.mkdtemp(prefix="scia_e4_10k_"))
    dest = td / "synth10k"
    dest.mkdir(parents=True)
    pkg = dest / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    n = 10000
    for i in range(n):
        dep = f"from pkg.m{(i - 1):05d} import f{(i - 1):05d}\n" if i else ""
        (pkg / f"m{i:05d}.py").write_text(
            f"{dep}def f{i:05d}(x):\n    return x + {i}\n",
            encoding="utf-8",
        )
    (dest / "test_smoke.py").write_text(
        "from pkg.m00000 import f00000\n\ndef test_ok():\n    assert f00000(1)==1\n",
        encoding="utf-8",
    )
    for args in (
        ["git", "-C", str(dest), "init"],
        ["git", "-C", str(dest), "config", "user.email", "scia@example.com"],
        ["git", "-C", str(dest), "config", "user.name", "scia"],
        ["git", "-C", str(dest), "add", "-A"],
        ["git", "-C", str(dest), "commit", "-m", "init"],
    ):
        subprocess.check_call(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        return _bench(dest, "synth_~10k", history_commits=5)
    finally:
        shutil.rmtree(td, ignore_errors=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, repo in REAL_REPOS:
        if not (repo / ".git").exists():
            print(f"skip missing {label}", flush=True)
            continue
        print(f"Bench real repo: {label} ({_count_py(repo)} py files)", flush=True)
        try:
            rows.append(_bench(repo, label))
            print(
                f"  cold={rows[-1]['cold_index_s']:.2f}s inc_p50={rows[-1]['incremental_p50_s']:.2f}s "
                f"pred_p50={rows[-1]['predict_p50_s']:.2f}s",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  FAIL {exc!r}", flush=True)
            rows.append({"label": label, "error": repr(exc)})

    if os.environ.get("SCIA_SKIP_10K") != "1":
        print("Bench synth ~10k (optional)...", flush=True)
        try:
            rows.append(_synth_10k())
            print(
                f"  cold={rows[-1]['cold_index_s']:.2f}s inc_p50={rows[-1]['incremental_p50_s']:.2f}s",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  10k FAIL {exc!r}", flush=True)
            rows.append({"label": "synth_~10k", "error": repr(exc)})

    for r in rows:
        if "cold_index_s" in r and r["cold_index_s"] > 0:
            r["inc_over_cold_p50"] = r["incremental_p50_s"] / r["cold_index_s"]

    payload = {
        "runs": rows,
        "bottleneck_notes": (
            "Cold index dominated by full-tree parse + edge resolve. "
            "Incremental path reparses dirty files only; cost grows with dirty set and "
            "resolve_edges over the full entity table. Predict cost grows with frontier size "
            "(k-hop + tests) and history lookups. On real library repos (~hundreds–thousands of "
            ".py files), incremental remains << cold when a single file is edited."
        ),
    }
    out_json = OUT / "systems_latency.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()

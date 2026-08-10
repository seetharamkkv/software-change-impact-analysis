#!/usr/bin/env python
"""Systems benchmarks: cold index, incremental, predict latency/memory."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
import tracemalloc
from pathlib import Path


from scia.index.incremental import RepoIndexer  # noqa: E402
from scia.schemas import TaskId  # noqa: E402
from scia.serve.pipeline import analyze_repo  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "systems"
FIXTURE = ROOT / "data" / "fixtures" / "synthetic_repo"


def _git(repo: Path, *args: str) -> None:
    subprocess.check_call(
        ["git", "-C", str(repo), *args],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _synth_repo(n_files: int, dest: Path) -> Path:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    pkg = dest / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    for i in range(n_files):
        dep = f"from pkg.m{(i - 1):04d} import f{(i - 1):04d}\n" if i else ""
        (pkg / f"m{i:04d}.py").write_text(
            f"{dep}def f{i:04d}(x):\n    return x + {i}\n",
            encoding="utf-8",
        )
    (dest / "test_smoke.py").write_text(
        "from pkg.m0000 import f0000\n\ndef test_ok():\n    assert f0000(1) == 1\n",
        encoding="utf-8",
    )
    _git(dest, "init")
    _git(dest, "config", "user.email", "scia@example.com")
    _git(dest, "config", "user.name", "scia")
    _git(dest, "add", "-A")
    _git(dest, "commit", "-m", "init")
    return dest


def _bench_repo(repo: Path, label: str, n_files: int) -> dict:
    index_dir = repo / ".scia" / "index"
    if index_dir.exists():
        shutil.rmtree(index_dir)
    indexer = RepoIndexer(repo, index_dir=index_dir, max_history_commits=50)

    tracemalloc.start()
    t0 = time.perf_counter()
    cold = indexer.cold_index()
    cold_s = time.perf_counter() - t0
    _, cold_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    py_files = sorted(
        p for p in repo.rglob("*.py") if ".git" not in p.parts and ".scia" not in p.parts
    )
    if not py_files:
        raise RuntimeError(f"no python files in {repo}")
    target = py_files[min(1, len(py_files) - 1)]
    target.write_text(target.read_text(encoding="utf-8") + "\n# scia bump\n", encoding="utf-8")
    rel = target.relative_to(repo).as_posix()

    inc_times = []
    for _ in range(5):
        target.write_text(target.read_text(encoding="utf-8") + "\n", encoding="utf-8")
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

    disk = sum(p.stat().st_size for p in index_dir.rglob("*") if p.is_file())
    inc_sorted = sorted(inc_times)
    pred_sorted = sorted(pred_times)
    return {
        "label": label,
        "n_py_files": n_files if label != "synthetic_fixture" else len(py_files),
        "cold_index_s": cold_s,
        "cold_entities": cold.store.meta.n_entities,
        "cold_edges": cold.store.meta.n_edges,
        "incremental_p50_s": inc_sorted[len(inc_sorted) // 2],
        "incremental_p95_s": inc_sorted[int(0.95 * (len(inc_sorted) - 1))],
        "predict_p50_s": pred_sorted[len(pred_sorted) // 2],
        "predict_p95_s": pred_sorted[int(0.95 * (len(pred_sorted) - 1))],
        "peak_tracemalloc_mb": cold_peak / (1024 * 1024),
        "index_disk_mb": disk / (1024 * 1024),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    rows.append(_bench_repo(FIXTURE, "synthetic_fixture", n_files=3))

    with tempfile.TemporaryDirectory(prefix="scia_bench_") as td:
        base = Path(td)
        for n, label in [(50, "synth_~50"), (200, "synth_~200"), (1000, "synth_~1k")]:
            repo = _synth_repo(n, base / label)
            rows.append(_bench_repo(repo, label, n_files=n))

    out_json = OUT / "systems_bench.json"
    out_json.write_text(json.dumps({"runs": rows}, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()

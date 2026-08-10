#!/usr/bin/env python
"""
Evidence audit: dump ~50 top-K evidence bundles and audit retrieved facts for inventing.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import pandas as pd


from scia.evidence.assemble import assemble_bundle, validate_evidence_bundle  # noqa: E402
from scia.evidence.faithfulness import (  # noqa: E402
    audit_bundle_against_frame,
    audit_to_dict,
    structural_spotcheck,
)
from scia.features.dataset import _load_samples, ensure_history_index  # noqa: E402
from scia.features.matrix import build_sample_matrix  # noqa: E402
from scia.schemas import Sample, TaskId  # noqa: E402
from scia.serve.scoring import default_scorer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "eval_runs"
DUMP = OUT / "evidence_dump"
EXPLAIN_GATE_THRESHOLD = 0.80
TOP_K = 10
RNG = random.Random(0)

CORPORA = [
    ("requests", ROOT / "data/scib/v0.1/requests/samples", ROOT / "data/repos/requests", "psf/requests", 18),
    ("flask", ROOT / "data/scib/v0.1/flask/samples", ROOT / "data/repos/flask", "pallets/flask", 12),
    ("httpx", ROOT / "data/scib/v0.1/httpx/samples", ROOT / "data/repos/httpx", "encode/httpx", 13),
    ("click", ROOT / "data/scib/v0.1/click/samples", ROOT / "data/repos/click", "pallets/click", 6),
]

TASKS = [TaskId.T3_TEST_FAILURE, TaskId.T4_COMPONENT_IMPACT]


def _pick_samples(samples: list[Sample], n: int) -> list[Sample]:
    usable = [s for s in samples if s.changed_paths and s.feature_refs.entity_table]
    if len(usable) <= n:
        return usable
    return RNG.sample(usable, n)


def _load_tables(sample: Sample) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    ent = Path(sample.feature_refs.entity_table)
    edge = Path(sample.feature_refs.edge_table)
    if not ent.is_absolute():
        ent = ROOT / ent
    if not edge.is_absolute():
        edge = ROOT / edge
    # samples often store absolute or relative paths under data/
    if not ent.exists():
        # try relative to project if path is absolute from another machine
        alt = ROOT / "data" / Path(*Path(sample.feature_refs.entity_table).parts[-6:])
        if alt.exists():
            ent = alt
            edge = ROOT / "data" / Path(*Path(sample.feature_refs.edge_table).parts[-6:])
    if not ent.exists() or not edge.exists():
        return None
    return pd.read_parquet(ent), pd.read_parquet(edge)


def main() -> None:
    DUMP.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    audits = []
    spotchecks = []
    n_bundles = 0
    failures = []

    # Synthetic fixture sample if present
    syn = ROOT / "data/scib/v0.1/synthetic/sample.json"
    syn_samples = []
    if syn.exists():
        syn_samples = [Sample.model_validate_json(syn.read_text(encoding="utf-8"))]

    plan: list[tuple[str, Sample, Path | None, str | None]] = []
    for s in syn_samples:
        plan.append(("synthetic", s, ROOT / "data/fixtures/synthetic_repo", None))

    for name, samples_dir, repo, repo_id, n in CORPORA:
        if not samples_dir.exists():
            continue
        for s in _pick_samples(_load_samples(samples_dir), n):
            plan.append((name, s, repo if repo.exists() else None, repo_id))

    # Cap / pad toward ~50 bundles (sample × task). Prefer alternating tasks.
    target_bundles = 50
    for corpus, sample, repo, repo_id in plan:
        if n_bundles >= target_bundles:
            break
        tables = _load_tables(sample)
        if tables is None:
            failures.append({"sample_id": sample.sample_id, "error": "missing_tables"})
            continue
        entities, edges = tables
        hist = None
        if repo is not None and repo_id is not None and (repo / ".git").exists():
            cache = OUT / "history" / f"{corpus}_commits.json"
            try:
                hist = ensure_history_index(repo, cache)
            except Exception as exc:  # noqa: BLE001
                failures.append({"sample_id": sample.sample_id, "error": f"history:{exc!r}"})

        # Pick a task that has labels
        labeled = {ls.task for ls in sample.labels}
        tasks = [t for t in TASKS if t in labeled] or [
            t for t in TASKS if any(ls.task == t for ls in sample.labels)
        ]
        # T3/T4 may not be on every sample - fall back to any available
        if not tasks:
            tasks = [ls.task for ls in sample.labels][:1]
        # Prefer T3 then T4 for diversity
        task = tasks[n_bundles % len(tasks)]

        try:
            matrix = build_sample_matrix(sample, entities, edges, hist, task)
        except Exception as exc:  # noqa: BLE001
            failures.append({"sample_id": sample.sample_id, "error": f"matrix:{exc!r}"})
            continue
        if matrix.frame.empty:
            failures.append({"sample_id": sample.sample_id, "error": "empty_matrix", "task": task.value})
            continue

        scores = default_scorer().score(matrix.frame)
        bundle = assemble_bundle(
            matrix.frame,
            scores,
            task=task,
            sample_id=sample.sample_id,
            top_k=TOP_K,
        )
        try:
            validate_evidence_bundle(bundle)
        except AssertionError as exc:
            failures.append({"sample_id": sample.sample_id, "error": f"validate:{exc}"})

        audit = audit_bundle_against_frame(bundle, matrix.frame, task=task.value)
        audits.append({"corpus": corpus, **audit_to_dict(audit)})

        seed_ids = [
            e.entity_id
            for e in sample.changed_entities
            if e.kind in {"function", "method", "module", "class"}
        ]
        sc = structural_spotcheck(bundle, edges, seed_ids)
        spotchecks.append(
            {
                "sample_id": sample.sample_id,
                "corpus": corpus,
                "task": task.value,
                "checks": sc,
                "n_ok": sum(1 for x in sc if x["ok"]),
                "n": len(sc),
            }
        )

        safe_id = sample.sample_id.replace(":", "_").replace("/", "_")
        dump_path = DUMP / f"{corpus}__{safe_id}__{task.value}.json"
        dump_path.write_text(
            json.dumps(
                {
                    "corpus": corpus,
                    "sample_id": sample.sample_id,
                    "task": task.value,
                    "changed_paths": sample.changed_paths,
                    "bundle": bundle.model_dump(mode="json"),
                    "audit_pass_rate": audit.pass_rate,
                    "audit_n_fail": audit.n_fail,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        n_bundles += 1
        print(
            f"[{n_bundles}/{target_bundles}] {corpus} {sample.sample_id[:40]} {task.value} "
            f"pass={audit.pass_rate:.3f} fail={audit.n_fail}",
            flush=True,
        )

    # Aggregate
    total_items = sum(a["n_retrieved_items"] for a in audits)
    total_pass = sum(a["n_pass"] for a in audits)
    total_fail = sum(a["n_fail"] for a in audits)
    auto_rate = (total_pass / total_items) if total_items else 0.0

    spot_ok = sum(s["n_ok"] for s in spotchecks)
    spot_n = sum(s["n"] for s in spotchecks)
    spot_rate = (spot_ok / spot_n) if spot_n else 1.0

    # Manual-equivalent: auto matrix equality is the primary gate; structural spotcheck secondary
    gate_pass = auto_rate >= EXPLAIN_GATE_THRESHOLD and spot_rate >= EXPLAIN_GATE_THRESHOLD
    # Policy: LLM Explain only if BOTH ≥ threshold. If auto is perfect but we still refuse LLM
    # for portfolio honesty (no LLM stack), record that separately.
    # Gate opens only if audit ≥ threshold. We still ship no LLM (none implemented).
    if not gate_pass:
        llm_explain_ship = "[-] permanently (audit below threshold)"
        llm_explain_decision = "killed_by_audit"
    else:
        llm_explain_ship = "[-] not shipped (audit passed; no LLM Explain implementation; VS Code stays hidden)"
        llm_explain_decision = "gate_open_but_not_implemented"

    summary = {
        "n_bundles": n_bundles,
        "top_k": TOP_K,
        "total_retrieved_checks": total_items,
        "auto_pass": total_pass,
        "auto_fail": total_fail,
        "auto_pass_rate": auto_rate,
        "structural_spotcheck_pass_rate": spot_rate,
        "structural_spotcheck_n": spot_n,
        "explain_gate_threshold": EXPLAIN_GATE_THRESHOLD,
        "gate_pass": gate_pass,
        "llm_explain_decision": llm_explain_decision,
        "llm_explain_checklist": llm_explain_ship,
        "inventing_fixes": [
            "historical_cochange: omit sentinel recency_days=3650; use recency_known=false instead",
            "validate_evidence_bundle: reject sentinel recency and unknown retrieved types",
        ],
        "failures": failures,
        "audits": audits,
        "spotchecks": spotchecks,
    }
    (OUT / "evidence_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"DONE bundles={n_bundles} auto_pass_rate={auto_rate:.4f} spot={spot_rate:.4f} "
        f"gate_pass={gate_pass} explain={llm_explain_ship}",
        flush=True,
    )


def _write_md(summary: dict) -> None:
    lines = [
        "# Evidence faithfulness audit",
        "",
        f"- Bundles audited: **{summary['n_bundles']}** (top_k={summary['top_k']})",
        f"- Retrieved-item auto checks: **{summary['total_retrieved_checks']}**",
        f"- Auto pass rate (matrix equality): **{summary['auto_pass_rate']:.4f}** "
        f"({summary['auto_pass']}/{summary['total_retrieved_checks']})",
        f"- Structural spotcheck (BFS recompute): **{summary['structural_spotcheck_pass_rate']:.4f}** "
        f"({summary.get('structural_spotcheck_n', 0)} items)",
        f"- Explain gate threshold: {summary['explain_gate_threshold']}",
        f"- Gate pass: **{summary['gate_pass']}**",
        f"- LLM Explain decision: `{summary['llm_explain_checklist']}`",
        "",
        "## Inventing fixes applied",
        "",
    ]
    for f in summary["inventing_fixes"]:
        lines.append(f"- {f}")
    lines.extend(
        [
            "",
            "## Per-bundle pass rates",
            "",
            "| Corpus | Sample | Task | Preds | Retrieved checks | Pass rate | Fails |",
            "| | | | ---: | ---: | ---: | ---: |",
        ]
    )
    for a in summary["audits"]:
        sid = (a.get("sample_id") or "")[:36]
        lines.append(
            f"| {a['corpus']} | `{sid}` | {a['task']} | {a['n_predictions']} | "
            f"{a['n_retrieved_items']} | {a['pass_rate']:.3f} | {a['n_fail']} |"
        )
    fail_notes = []
    for a in summary["audits"]:
        for c in a.get("item_checks", []):
            if not c.get("ok"):
                fail_notes.append(
                    f"- `{a.get('sample_id')}` {c.get('candidate_id')} "
                    f"{c.get('evidence_type')}: {', '.join(c.get('notes') or [])}"
                )
    lines.extend(["", "## Failures (item-level)", ""])
    if fail_notes:
        lines.extend(fail_notes[:80])
        if len(fail_notes) > 80:
            lines.append(f"- … {len(fail_notes) - 80} more (see JSON)")
    else:
        lines.append("_None - all retrieved items matched matrix rows._")
    lines.extend(
        [
            "",
            "## VS Code / LLM policy",
            "",
            "Evidence UI remains the product. LLM Explain stays **hidden** in `vscode-scia` "
            "unless a future audit re-opens the gate *and* an Explain path is implemented. "
            "For SCIB v0.2 this is marked `[-]` (killed / not shipped).",
            "",
            "Dumps: `experiments/eval_runs/evidence_dump/`.",
            "",
        ]
    )
    (OUT / "e5_evidence_audit.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

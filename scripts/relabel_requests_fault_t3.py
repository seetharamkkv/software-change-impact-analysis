#!/usr/bin/env python
"""
Fault-injection T3: relabel requests slice with observed fault-injection T3 (v0.2 track).

Writes to data/scib/v0.2/requests_behavioral/ (does not overwrite mutation v0.1).
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pandas as pd


from scia.labels.fault_injection import fault_injection_gold  # noqa: E402
from scia.labels.pytest_replay import map_nodeids_to_entity_ids  # noqa: E402
from scia.schemas import LabelSet, LabelTier, Sample, TaskId  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "data" / "repos" / "requests"
SRC = ROOT / "data" / "scib" / "v0.1" / "requests"
OUT = ROOT / "data" / "scib" / "v0.2" / "requests_behavioral"
WORK = ROOT / "data" / "repos" / "_worktrees" / "requests_fault"
CACHE = OUT / "fault_cache"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # Copy snapshots so feature_refs remain valid (reuse v0.1 snapshot paths OR copy)
    # Keep feature_refs pointing at v0.1 snapshots (read-only) - OK
    samples_out = OUT / "samples"
    if samples_out.exists():
        shutil.rmtree(samples_out)
    samples_out.mkdir(parents=True)

    rows = []
    files = sorted((SRC / "samples").glob("*.json"))
    n_with = 0
    n_pos = 0
    for i, path in enumerate(files, 1):
        sample = Sample.model_validate_json(path.read_text(encoding="utf-8"))
        print(f"[{i}/{len(files)}] {sample.sample_id}", flush=True)
        entities = pd.read_parquet(Path(sample.feature_refs.entity_table))
        edges = pd.read_parquet(Path(sample.feature_refs.edge_table))
        test_cands = [c.entity_id for c in sample.candidates if c.kind == "test"]

        gold = fault_injection_gold(
            REPO,
            sample.parent_sha,
            sample.changed_paths,
            work_root=WORK,
            cache_dir=CACHE,
        )
        pos_ids = map_nodeids_to_entity_ids(gold.get("failing_nodeids", []), entities)
        pos_ids = [p for p in pos_ids if p in set(test_cands)]
        # Collection-break / file-level nodeids → all test entities in those files
        if not pos_ids and gold.get("failing_nodeids"):
            for nid in gold["failing_nodeids"]:
                fpath = nid.split("::")[0].replace("\\", "/")
                hits = [
                    c.entity_id
                    for c in sample.candidates
                    if c.kind == "test" and c.path == fpath
                ]
                pos_ids.extend(hits)
            pos_ids = sorted(set(pos_ids))
        # Still empty but marker observed: suite files that could not run
        if not pos_ids and gold.get("collection_break"):
            suite_files = {
                nid.split("::")[0].replace("\\", "/")
                for nid in gold.get("failing_nodeids", [])
                if "COLLECTION_BREAK" in nid
            }
            pos_ids = sorted(
                c.entity_id
                for c in sample.candidates
                if c.kind == "test" and c.path in suite_files
            )

        tier = LabelTier.GOLD if pos_ids else LabelTier.BRONZE
        t3 = LabelSet(
            task=TaskId.T3_TEST_FAILURE,
            positives=sorted(pos_ids),
            negatives=sorted(set(test_cands) - set(pos_ids)),
            tier=tier,
            notes=(
                f"source=fault_injection_observed; nodeids={len(gold.get('failing_nodeids', []))}; "
                f"mapped={len(pos_ids)}; skipped={gold.get('skipped')}"
            ),
        )
        prod_ids = {c.entity_id for c in sample.candidates if c.kind != "test"}
        if pos_ids and not edges.empty:
            te = edges[edges["edge_type"] == "tests"]
            t4_pos = sorted(set(te[te["src_id"].isin(pos_ids)]["dst_id"].tolist()) & prod_ids)
        else:
            t4_pos = []
        t4 = LabelSet(
            task=TaskId.T4_COMPONENT_IMPACT,
            positives=t4_pos,
            negatives=sorted(prod_ids - set(t4_pos)),
            tier=tier,
            notes="from behavioral T3 tests edges",
        )
        keep = [
            l
            for l in sample.labels
            if l.task not in {TaskId.T3_TEST_FAILURE, TaskId.T4_COMPONENT_IMPACT}
        ]
        sample.labels = keep + [t3, t4]
        sample.metadata["label_track"] = "behavioral_fault_injection"
        sample.metadata["t3_tier"] = "gold_fault_injection" if pos_ids else "empty"
        sample.metadata.pop("warning", None)
        safe = sample.sample_id.replace("/", "_").replace(":", "__")
        (samples_out / f"{safe}.json").write_text(sample.model_dump_json(indent=2), encoding="utf-8")
        rows.append(
            {
                "sample_id": sample.sample_id,
                "n_nodeids": len(gold.get("failing_nodeids", [])),
                "n_mapped": len(pos_ids),
                "skipped": gold.get("skipped"),
            }
        )
        if pos_ids:
            n_with += 1
            n_pos += len(pos_ids)
        print(f"  mapped_pos={len(pos_ids)} nodeids={len(gold.get('failing_nodeids', []))}", flush=True)

    summary = {
        "track": "behavioral_fault_injection",
        "n_samples": len(rows),
        "n_with_positive_t3": n_with,
        "n_positive_labels_total": n_pos,
        "rows": rows,
    }
    (OUT / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in summary if k != "rows"}, indent=2), flush=True)


if __name__ == "__main__":
    main()

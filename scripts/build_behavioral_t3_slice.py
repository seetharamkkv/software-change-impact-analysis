#!/usr/bin/env python
"""
Build SCIB samples for mined behavioral breaks + wire into v0.2.

Requires data/scib/v0.2/behavioral_breaks/requests.json from mine_behavioral_breaks.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd


from scia.bench.samples import build_labeled_sample  # noqa: E402
from scia.labels.pytest_replay import map_nodeids_to_entity_ids  # noqa: E402
from scia.schemas import LabelSet, LabelTier, Sample, TaskId  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "data" / "repos" / "requests"
BREAKS = ROOT / "data" / "scib" / "v0.2" / "behavioral_breaks" / "requests.json"
OUT = ROOT / "data" / "scib" / "v0.2" / "requests_behavioral"


def main() -> None:
    if not BREAKS.exists():
        raise SystemExit(f"No breaks file: {BREAKS} - run scripts/mine_behavioral_breaks.py first")
    payload = json.loads(BREAKS.read_text(encoding="utf-8"))
    breaks = payload.get("breaks", [])
    if not breaks:
        raise SystemExit("breaks list empty")

    OUT.mkdir(parents=True, exist_ok=True)
    built = []
    for i, br in enumerate(breaks, 1):
        child = br["child_sha"]
        print(f"[{i}/{len(breaks)}] build sample {child[:12]} n_gold={br['n_gold']}", flush=True)
        sample = build_labeled_sample(
            REPO,
            child,
            OUT,
            "psf/requests",
            cochange_window=5,
            temporal_fold="requests_behavioral_v02",
        )
        entities = pd.read_parquet(Path(sample.feature_refs.entity_table))
        edges = pd.read_parquet(Path(sample.feature_refs.edge_table))
        test_cands = [c.entity_id for c in sample.candidates if c.kind == "test"]
        pos_ids = map_nodeids_to_entity_ids(br["failing_nodeids"], entities)
        pos_ids = [p for p in pos_ids if p in set(test_cands)]
        # If nodeid map fails, keep nodeids in notes but still mark empty carefully
        t3 = LabelSet(
            task=TaskId.T3_TEST_FAILURE,
            positives=sorted(pos_ids),
            negatives=sorted(set(test_cands) - set(pos_ids)),
            tier=LabelTier.GOLD,
            notes=(
                f"source=behavioral_break; nodeids={len(br['failing_nodeids'])}; "
                f"mapped={len(pos_ids)}; child={child[:12]}"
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
            tier=LabelTier.GOLD,
            notes="Derived from behavioral T3 via tests edges",
        )
        keep = [l for l in sample.labels if l.task not in {TaskId.T3_TEST_FAILURE, TaskId.T4_COMPONENT_IMPACT}]
        sample.labels = keep + [t3, t4]
        sample.metadata["label_track"] = "behavioral_gold"
        sample.metadata["behavioral_nodeids"] = br["failing_nodeids"]
        sample.metadata.pop("warning", None)
        safe = sample.sample_id.replace("/", "_").replace(":", "__")
        path = OUT / "samples" / f"{safe}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(sample.model_dump_json(indent=2), encoding="utf-8")
        built.append(
            {
                "sample_id": sample.sample_id,
                "n_t3": len(pos_ids),
                "n_nodeids": len(br["failing_nodeids"]),
            }
        )

    manifest = {
        "repo_id": "psf/requests",
        "track": "behavioral_gold",
        "n_built": len(built),
        "samples": built,
        "source_breaks": str(BREAKS),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(built)} samples → {OUT}", flush=True)


if __name__ == "__main__":
    main()

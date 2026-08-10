#!/usr/bin/env python
"""
Gold T3: relabel for the requests SCIB slice.

Label sources (in order):
1. Production-overlay pytest replay (mainline often yields 0 new failures)
2. Import-break mutation gold on changed production modules (controlled positives)

"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd


from scia.labels.behavioral_proxy import label_t3_t4_static_proxy  # noqa: E402
from scia.labels.mutation_gold import mutant_gold_for_commit  # noqa: E402
from scia.labels.pytest_replay import (  # noqa: E402
    gold_t3_for_commit,
    map_nodeids_to_entity_ids,
)
from scia.labels.test_impact import label_t3_from_known_failures  # noqa: E402
from scia.schemas import LabelSet, LabelTier, Sample, TaskId  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "data" / "repos" / "requests"
SLICE = ROOT / "data" / "scib" / "v0.1" / "requests"
WORK = ROOT / "data" / "repos" / "_worktrees" / "requests_replay"
CACHE = SLICE / "pytest_cache"
OUT_SUMMARY = SLICE / "gold_t3_summary.json"


def _atomic_write_json(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _replace_labels(sample: Sample, new_labels: list) -> Sample:
    keep = [l for l in sample.labels if l.task not in {TaskId.T3_TEST_FAILURE, TaskId.T4_COMPONENT_IMPACT}]
    sample.labels = keep + new_labels
    return sample


def _derive_t4(sample: Sample, entities, edges, failing_ids: list[str], tier: LabelTier) -> LabelSet:
    tests_edges = edges[edges["edge_type"] == "tests"] if not edges.empty else edges
    prod_ids = {c.entity_id for c in sample.candidates if c.kind != "test"}
    if failing_ids and not tests_edges.empty:
        t4_pos = sorted(set(tests_edges[tests_edges["src_id"].isin(failing_ids)]["dst_id"].tolist()) & prod_ids)
        return LabelSet(
            task=TaskId.T4_COMPONENT_IMPACT,
            positives=t4_pos,
            negatives=sorted(prod_ids - set(t4_pos)),
            tier=tier,
            notes="Derived from gold T3 via tests edges at parent",
        )
    # Fallback: changed production entities
    changed = {e.entity_id for e in sample.changed_entities if e.kind != "test"}
    t4_pos = sorted(changed & prod_ids)
    return LabelSet(
        task=TaskId.T4_COMPONENT_IMPACT,
        positives=t4_pos,
        negatives=sorted(prod_ids - set(t4_pos)),
        tier=tier,
        notes="Fallback T4 = changed production entities",
    )


def main() -> None:
    files = sorted((SLICE / "samples").glob("*.json"))
    if not files:
        raise SystemExit(f"No samples in {SLICE / 'samples'}")

    summary_rows = []
    n_pos = 0
    n_with_pos = 0

    for i, path in enumerate(files, 1):
        sample = Sample.model_validate_json(path.read_text(encoding="utf-8"))
        print(f"[{i}/{len(files)}] {sample.sample_id}", flush=True)

        entities = pd.read_parquet(Path(sample.feature_refs.entity_table))
        edges = pd.read_parquet(Path(sample.feature_refs.edge_table))
        test_cands = [c.entity_id for c in sample.candidates if c.kind == "test"]

        overlay = gold_t3_for_commit(
            REPO,
            sample.parent_sha,
            sample.child_sha,
            sample.changed_paths,
            work_root=WORK,
            cache_dir=CACHE,
        )

        source = "overlay"
        gold = overlay
        if overlay.get("skipped") or overlay.get("n_gold", 0) == 0:
            mutant = mutant_gold_for_commit(
                REPO,
                sample.parent_sha,
                sample.child_sha,
                sample.changed_paths,
                work_root=WORK,
                cache_dir=CACHE,
            )
            if mutant.get("skipped"):
                # keep bronze static proxy
                t3_proxy, t4_proxy = label_t3_t4_static_proxy(
                    entities,
                    edges,
                    [e.entity_id for e in sample.changed_entities],
                    [(c.entity_id, c.kind) for c in sample.candidates],
                )
                sample = _replace_labels(sample, [t3_proxy, t4_proxy])
                sample.metadata["t3_tier"] = "bronze_static_proxy"
                sample.metadata["gold_t3_overlay"] = overlay
                sample.metadata["gold_t3_mutant"] = mutant
                _atomic_write_json(path, sample.model_dump_json(indent=2))
                summary_rows.append(
                    {
                        "sample_id": sample.sample_id,
                        "source": "bronze_proxy",
                        "n_gold_entities": 0,
                        "tier": "bronze",
                    }
                )
                print("    skipped both overlay+mutant -> bronze proxy", flush=True)
                continue
            if mutant.get("n_gold", 0) > 0 or not overlay.get("skipped"):
                gold = mutant
                source = "mutation"

        nodeids = gold.get("failing_nodeids", [])
        if gold.get("skipped_no_observed_nodeids") or (
            gold.get("collection_break") and not nodeids
        ):
            print("    skip mutation sample: no observed failing nodeids", flush=True)
            continue
        failing_ids = map_nodeids_to_entity_ids(
            [n for n in nodeids if not n.startswith("MUTANT_MODULE::")],
            entities,
        )
        if not failing_ids:
            print("    skip: nodeids did not map to test entities", flush=True)
            continue

        tier = LabelTier.SILVER if gold.get("ambiguous") else LabelTier.GOLD
        t3 = label_t3_from_known_failures(
            candidates=test_cands,
            failing_ids=failing_ids,
            tier=tier,
            notes=(
                f"source={source}; nodeids={len(nodeids)}; "
                f"mapped={len(failing_ids)}; ambiguous={gold.get('ambiguous')}; "
                f"notes={gold.get('notes')}"
            ),
        )
        t4 = _derive_t4(sample, entities, edges, failing_ids, t3.tier)

        sample = _replace_labels(sample, [t3, t4])
        sample.metadata["t3_tier"] = t3.tier.value
        sample.metadata["t4_tier"] = t4.tier.value
        sample.metadata["gold_t3_source"] = source
        sample.metadata["gold_t3"] = gold
        sample.metadata["label_policy"] = f"t3_{source}_gold"
        sample.metadata.pop("warning", None)
        _atomic_write_json(path, sample.model_dump_json(indent=2))

        n_pos += len(t3.positives)
        if t3.positives:
            n_with_pos += 1
        summary_rows.append(
            {
                "sample_id": sample.sample_id,
                "source": source,
                "n_gold_nodeids": gold.get("n_gold"),
                "n_gold_entities": len(t3.positives),
                "tier": t3.tier.value,
                "ambiguous": gold.get("ambiguous"),
            }
        )
        print(
            f"    source={source} nodeids={gold.get('n_gold')} mapped={len(t3.positives)} tier={t3.tier.value}",
            flush=True,
        )

    OUT_SUMMARY.write_text(
        json.dumps(
            {
                "n_samples": len(files),
                "n_with_positive_t3": n_with_pos,
                "n_gold_positive_labels_total": n_pos,
                "rows": summary_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    man_path = SLICE / "manifest.json"
    if man_path.exists():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        man["label_policy"] = {
            "T1": "gold_structural",
            "T2": "bronze_cochange_observational",
            "T3": "gold_overlay_or_mutation (bronze if skipped)",
            "T4": "derived_from_T3_or_changed_fallback",
        }
        man["gold_t3_summary"] = str(OUT_SUMMARY)
        man_path.write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_SUMMARY}", flush=True)
    print(f"Samples with T3 positives: {n_with_pos}/{len(files)}; total positive labels: {n_pos}", flush=True)


if __name__ == "__main__":
    main()

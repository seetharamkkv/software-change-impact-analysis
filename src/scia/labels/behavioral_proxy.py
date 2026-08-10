"""
Bronze T3/T4 proxies from static test↔code links at parent snapshot.

These are NOT gold behavioral labels. They exist so benchmark setup can exercise the
full sample schema and audit process before CI replay is wired.
"""

from __future__ import annotations

import pandas as pd

from scia.schemas import LabelSet, LabelTier, TaskId


def label_t3_t4_static_proxy(
    entities: pd.DataFrame,
    edges: pd.DataFrame,
    changed_entity_ids: list[str],
    candidates: list[tuple[str, str]],
) -> tuple[LabelSet, LabelSet]:
    """
    T3 positives: tests with a `tests` edge into a changed production entity,
    or into any entity on a changed path's module neighborhood via imports.

    T4 positives: production entities pointed to by those T3 tests via `tests` edges.
    """
    cand_ids = [c[0] for c in candidates]
    kind_by_id = {c[0]: c[1] for c in candidates}
    test_cands = [cid for cid in cand_ids if kind_by_id.get(cid) == "test"]
    prod_cands = [cid for cid in cand_ids if kind_by_id.get(cid) != "test"]

    changed = set(changed_entity_ids)
    tests_edges = edges[edges["edge_type"] == "tests"] if not edges.empty else edges

    # Direct: test -tests-> changed entity
    direct = set()
    if not tests_edges.empty and changed:
        direct = set(
            tests_edges[tests_edges["dst_id"].isin(changed)]["src_id"].tolist()
        ) & set(test_cands)

    # Fallback: tests that import a module containing a changed entity
    changed_paths = set(
        entities[entities["entity_id"].isin(changed)]["path"].tolist()
    ) if len(entities) else set()
    changed_modules = set(
        entities[
            (entities["kind"] == "module") & (entities["path"].isin(changed_paths))
        ]["entity_id"].tolist()
    ) if len(entities) else set()

    import_edges = edges[edges["edge_type"] == "imports"] if not edges.empty else edges
    via_import = set()
    if not import_edges.empty and changed_modules:
        test_to_module: dict[str, str] = {}
        for t in test_cands:
            tpath = entities.loc[entities["entity_id"] == t, "path"]
            if tpath.empty:
                continue
            path = tpath.iloc[0]
            mods = entities[(entities["kind"] == "module") & (entities["path"] == path)]
            if not mods.empty:
                test_to_module[t] = mods.iloc[0]["entity_id"]
        importing = set(
            import_edges[import_edges["dst_id"].isin(changed_modules)]["src_id"].tolist()
        )
        via_import = {t for t, m in test_to_module.items() if m in importing}

    t3_pos = sorted(direct | via_import)
    t3_neg = sorted(set(test_cands) - set(t3_pos))
    t3 = LabelSet(
        task=TaskId.T3_TEST_FAILURE,
        positives=t3_pos,
        negatives=t3_neg,
        tier=LabelTier.BRONZE,
        notes=(
            "BRONZE PROXY — static test linkage to changed entities/modules at T; "
            "NOT observed test failures. Replace with gold/silver before claiming behavioral results."
        ),
    )

    if t3_pos and not tests_edges.empty:
        t4_pos = sorted(
            set(tests_edges[tests_edges["src_id"].isin(t3_pos)]["dst_id"].tolist())
            & set(prod_cands)
        )
    else:
        # fallback: changed production entities themselves
        t4_pos = sorted(set(prod_cands) & changed)

    t4 = LabelSet(
        task=TaskId.T4_COMPONENT_IMPACT,
        positives=t4_pos,
        negatives=sorted(set(prod_cands) - set(t4_pos)),
        tier=LabelTier.BRONZE,
        notes="BRONZE PROXY — derived from static T3 proxy / changed seeds; not CI-confirmed.",
    )
    return t3, t4

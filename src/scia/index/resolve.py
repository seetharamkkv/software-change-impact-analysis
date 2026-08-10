"""Resolve import targets and tests edges from entity/edge tables (no re-parse)."""

from __future__ import annotations

import pandas as pd


def resolve_edges(entities: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    """Resolve placeholder imports and materialize tests edges."""
    if entities.empty:
        return edges if not edges.empty else pd.DataFrame(columns=["src_id", "dst_id", "edge_type"])

    module_by_qual: dict[str, str] = {}
    for row in entities.itertuples(index=False):
        if row.kind == "module":
            module_by_qual[row.qualname] = row.entity_id
            module_by_qual[row.name] = row.entity_id

    resolved_rows: list[dict] = []
    if not edges.empty:
        for row in edges.itertuples(index=False):
            if row.edge_type == "imports" and str(row.dst_id).startswith("import::"):
                name = str(row.dst_id).removeprefix("import::")
                target = module_by_qual.get(name) or module_by_qual.get(name.split(".")[-1])
                if target:
                    resolved_rows.append(
                        {"src_id": row.src_id, "dst_id": target, "edge_type": "imports"}
                    )
            elif row.edge_type != "tests":
                # drop stale tests; recompute below
                resolved_rows.append(
                    {"src_id": row.src_id, "dst_id": row.dst_id, "edge_type": row.edge_type}
                )

    # tests edges: test entity → functions in imported modules
    module_to_funcs: dict[str, list[str]] = {}
    path_to_module: dict[str, str] = {}
    for row in entities.itertuples(index=False):
        if row.kind == "module":
            path_to_module[row.path] = row.entity_id
        if row.kind in {"function", "method", "class"}:
            mid = path_to_module.get(row.path)
            if mid:
                module_to_funcs.setdefault(mid, []).append(row.entity_id)

    # fix path_to_module first pass incomplete for functions before modules in iteration
    path_to_module = {
        row.path: row.entity_id for row in entities.itertuples(index=False) if row.kind == "module"
    }
    module_to_funcs = {}
    for row in entities.itertuples(index=False):
        if row.kind in {"function", "method", "class"}:
            mid = path_to_module.get(row.path)
            if mid:
                module_to_funcs.setdefault(mid, []).append(row.entity_id)

    imports = [r for r in resolved_rows if r["edge_type"] == "imports"]
    tests = entities[entities["kind"] == "test"]
    for t in tests.itertuples(index=False):
        tm = path_to_module.get(t.path)
        if not tm:
            continue
        for imp in imports:
            if imp["src_id"] == tm:
                for fid in module_to_funcs.get(imp["dst_id"], []):
                    resolved_rows.append(
                        {"src_id": t.entity_id, "dst_id": fid, "edge_type": "tests"}
                    )

    if not resolved_rows:
        return pd.DataFrame(columns=["src_id", "dst_id", "edge_type"])
    out = pd.DataFrame(resolved_rows).drop_duplicates()
    return out

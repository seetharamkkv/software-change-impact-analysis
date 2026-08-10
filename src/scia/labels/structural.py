"""T1 structural reachability labels / predictions."""

from __future__ import annotations

import networkx as nx
import pandas as pd


def build_digraph(edges: pd.DataFrame, edge_types: set[str] | None = None) -> nx.DiGraph:
    g = nx.DiGraph()
    if edges.empty:
        return g
    df = edges
    if edge_types is not None:
        df = df[df["edge_type"].isin(edge_types)]
    for _, row in df.iterrows():
        g.add_edge(row["src_id"], row["dst_id"], edge_type=row["edge_type"])
    return g


def reachable_from(seeds: list[str], edges: pd.DataFrame, k: int = 3) -> set[str]:
    """
    Nodes reachable within k hops.

    Uses undirected view of dependency edges so callers of a changed function
    (incoming calls/imports/tests) are included — matching change-impact intuition.
    """
    if not seeds:
        return set()
    rel_types = {"imports", "calls", "defines", "contains", "tests"}
    g = build_digraph(edges, edge_types=rel_types).to_undirected()
    reached: set[str] = set()
    for s in seeds:
        if s not in g:
            continue
        lengths = nx.single_source_shortest_path_length(g, s, cutoff=k)
        reached.update(lengths.keys())
    return reached


def structural_impact_labels(
    entities: pd.DataFrame,
    edges: pd.DataFrame,
    seed_ids: list[str],
    candidate_ids: list[str],
    k: int = 3,
) -> tuple[list[str], list[str]]:
    reached = reachable_from(seed_ids, edges, k=k)
    pos = sorted(set(candidate_ids) & reached)
    neg = sorted(set(candidate_ids) - reached)
    return pos, neg

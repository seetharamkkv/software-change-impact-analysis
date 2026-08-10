"""Candidate frontier construction for online prediction."""

from __future__ import annotations

import networkx as nx
import pandas as pd

from scia.labels.structural import build_digraph


def build_frontier(
    entities: pd.DataFrame,
    edges: pd.DataFrame,
    seed_ids: list[str],
    *,
    k_hop: int = 2,
    max_historical: int = 50,
    historical_partner_ids: list[str] | None = None,
    include_tests: bool = True,
) -> list[str]:
    """
    Frontier = seeds ∪ k-hop structural neighborhood ∪ top historical partners.
    Optionally restrict to / include tests for T3-style ranking.
    """
    frontier: set[str] = set(seed_ids)
    if not entities.empty:
        g = build_digraph(
            edges, edge_types={"imports", "calls", "defines", "contains", "tests"}
        ).to_undirected()
        for s in seed_ids:
            if s not in g:
                continue
            for node, _d in nx.single_source_shortest_path_length(g, s, cutoff=k_hop).items():
                frontier.add(node)

    if historical_partner_ids:
        frontier.update(historical_partner_ids[:max_historical])

    known = set(entities["entity_id"].tolist()) if not entities.empty else set()
    out = [e for e in frontier if e in known]
    if include_tests and not entities.empty:
        tests = entities[entities["kind"] == "test"]["entity_id"].tolist()
        # keep tests that are already in frontier OR linked via tests edge to seeds
        if not edges.empty and seed_ids:
            te = edges[edges["edge_type"] == "tests"]
            linked = set(te[te["dst_id"].isin(seed_ids)]["src_id"].tolist())
            for t in tests:
                if t in frontier or t in linked:
                    if t not in out:
                        out.append(t)
    return out

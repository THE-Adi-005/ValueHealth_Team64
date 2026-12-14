"""Anti-chaining Greedy Average-Linkage Agglomerative Clustering with component-size guards."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import networkx as nx
import numpy as np


def _split_oversized_component(
    nodes: list[str],
    edges: list[tuple[str, str, float]],
    base_tau: float,
    tau_merge: float,
    max_comp_size: int,
    max_cluster_size: int,
) -> list[list[str]]:
    """Fracture components exceeding max_comp_size by raising edge floor incrementally."""
    step_tau = base_tau + 0.10
    sub_nodes = sorted(nodes)
    current_edges = edges

    while step_tau <= max(tau_merge, base_tau + 0.40):
        g = nx.Graph()
        g.add_nodes_from(sub_nodes)
        filtered = [(u, v, p) for u, v, p in current_edges if p >= step_tau]
        for u, v, _ in filtered:
            g.add_edge(u, v)
        comps = [sorted(c) for c in nx.connected_components(g)]
        if all(len(c) <= max_comp_size for c in comps):
            return sorted(comps, key=lambda c: c[0])
        step_tau += 0.10

    # Deterministic bounded-size fallback if an adversarial component remains > max_comp_size
    g_final = nx.Graph()
    g_final.add_nodes_from(sub_nodes)
    for u, v, p in current_edges:
        if p >= tau_merge:
            g_final.add_edge(u, v)
    out: list[list[str]] = []
    for comp in sorted((sorted(c) for c in nx.connected_components(g_final)), key=lambda c: c[0]):
        for start in range(0, len(comp), max_cluster_size):
            out.append(comp[start : start + max_cluster_size])
    return out


def _greedy_average_linkage_component(
    comp_nodes: list[str],
    pair_probs: dict[tuple[str, str], float],
    vetoed_pairs: set[tuple[str, str]],
    tau_merge: float,
    max_cluster_size: int,
) -> list[list[str]]:
    """Run deterministic Greedy Average-Linkage Agglomerative Clustering inside one component.

    Non-candidate pairs carry imputed probability 0.0; vetoed cross-pairs block merging (-inf).
    """
    m = len(comp_nodes)
    if m <= 1:
        return [comp_nodes]

    idx_of = {rid: i for i, rid in enumerate(comp_nodes)}
    clusters: dict[int, list[int]] = {i: [i] for i in range(m)}

    # Symmetric cross-cluster sum and veto matrices
    cross_sum = np.zeros((m, m), dtype=np.float64)
    cross_veto = np.zeros((m, m), dtype=bool)

    for i in range(m):
        u = comp_nodes[i]
        for j in range(i + 1, m):
            v = comp_nodes[j]
            key = (u, v) if u < v else (v, u)
            if key in vetoed_pairs:
                cross_veto[i, j] = True
                cross_veto[j, i] = True
            elif key in pair_probs:
                p = pair_probs[key]
                cross_sum[i, j] = p
                cross_sum[j, i] = p

    active = sorted(clusters.keys())
    while len(active) > 1:
        best_avg = -1.0
        best_pair: tuple[int, int] | None = None

        for a_idx in range(len(active)):
            ci = active[a_idx]
            si = len(clusters[ci])
            for b_idx in range(a_idx + 1, len(active)):
                cj = active[b_idx]
                sj = len(clusters[cj])
                if si + sj > max_cluster_size:
                    continue
                if cross_veto[ci, cj]:
                    continue
                avg = float(cross_sum[ci, cj]) / float(si * sj)
                if avg > best_avg:
                    best_avg = avg
                    best_pair = (ci, cj)

        if best_pair is None or best_avg < tau_merge:
            break

        ci, cj = best_pair
        clusters[ci].extend(clusters[cj])
        del clusters[cj]
        active.remove(cj)

        for ck in active:
            if ck == ci:
                continue
            cross_sum[ci, ck] += cross_sum[cj, ck]
            cross_sum[ck, ci] = cross_sum[ci, ck]
            if cross_veto[cj, ck]:
                cross_veto[ci, ck] = True
                cross_veto[ck, ci] = True

    groups = [sorted(comp_nodes[idx] for idx in idxs) for idxs in clusters.values()]
    return sorted(groups, key=lambda g: g[0])


def cluster_greedy_average_linkage(
    record_ids: Iterable[str],
    pairs: list[tuple[str, str]],
    probs: np.ndarray | list[float],
    veto_mask: np.ndarray | list[bool],
    tau_cand: float = 0.20,
    tau_merge: float = 0.55,
    max_comp_size: int = 150,
    max_cluster_size: int = 20,
    prefix: str = "ENT_P2",
) -> tuple[dict[str, str], dict[str, int]]:
    """Partition candidate graph into components and cluster each via greedy average linkage."""
    all_nodes = sorted(set(record_ids))
    pair_probs: dict[tuple[str, str], float] = {}
    vetoed_pairs: set[tuple[str, str]] = set()

    g = nx.Graph()
    g.add_nodes_from(all_nodes)

    for (r1, r2), p_val, is_veto in zip(pairs, probs, veto_mask):
        key = (r1, r2) if r1 < r2 else (r2, r1)
        p = float(p_val)
        if bool(is_veto):
            vetoed_pairs.add(key)
            continue
        if p > 0.0:
            pair_probs[key] = p
        if p >= tau_cand:
            g.add_edge(key[0], key[1], weight=p)

    # Index edges by node for oversized-component splitting if needed
    node_edges: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
    for u, v, data in g.edges(data=True):
        w = float(data["weight"])
        node_edges[u].append((u, v, w))
        node_edges[v].append((u, v, w))

    final_groups: list[list[str]] = []
    oversized_splits = 0

    for comp in sorted((sorted(c) for c in nx.connected_components(g)), key=lambda c: c[0]):
        if len(comp) == 1:
            final_groups.append(comp)
        elif len(comp) > max_comp_size:
            oversized_splits += 1
            comp_set = set(comp)
            sub_edges_set: set[tuple[str, str, float]] = set()
            for u in comp:
                for eu, ev, ew in node_edges[u]:
                    if eu in comp_set and ev in comp_set:
                        k0, k1 = (eu, ev) if eu < ev else (ev, eu)
                        sub_edges_set.add((k0, k1, ew))
            sub_comps = _split_oversized_component(
                comp,
                sorted(sub_edges_set),
                base_tau=tau_cand,
                tau_merge=tau_merge,
                max_comp_size=max_comp_size,
                max_cluster_size=max_cluster_size,
            )
            for sc in sub_comps:
                final_groups.extend(
                    _greedy_average_linkage_component(
                        sc,
                        pair_probs=pair_probs,
                        vetoed_pairs=vetoed_pairs,
                        tau_merge=tau_merge,
                        max_cluster_size=max_cluster_size,
                    )
                )
        else:
            final_groups.extend(
                _greedy_average_linkage_component(
                    comp,
                    pair_probs=pair_probs,
                    vetoed_pairs=vetoed_pairs,
                    tau_merge=tau_merge,
                    max_cluster_size=max_cluster_size,
                )
            )

    final_groups.sort(key=lambda grp: grp[0])
    labels: dict[str, str] = {}
    for idx, grp in enumerate(final_groups, start=1):
        eid = f"{prefix}_{idx:07d}"
        for rid in grp:
            labels[rid] = eid

    stats = {
        "n_records": len(all_nodes),
        "n_entities": len(final_groups),
        "oversized_components_split": oversized_splits,
        "vetoed_edges": len(vetoed_pairs),
    }
    return labels, stats

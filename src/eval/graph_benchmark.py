"""Stretch Benchmark: Compare PostgreSQL WITH RECURSIVE connected components vs NetworkX."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import networkx as nx
import psycopg

from src.ingestion.loader import get_psycopg_dsn
from src.matching.blocking import generate_candidate_pairs_for_split
from src.matching.features import fetch_records_for_split
from src.matching.model import load_model_artifact, score_pairs_with_artifact


def run_graph_benchmark(
    split: str = "dev",
    model_path: Path = Path("models/matcher_v1.joblib"),
    out_json: Path = Path("docs/graph_benchmark.json"),
    max_nodes: int = 2000,
) -> dict[str, Any]:
    """Compare SQL WITH RECURSIVE connected components against NetworkX on identical edges."""
    artifact = load_model_artifact(model_path)
    tau = float(artifact["tau_merge"])

    with psycopg.connect(get_psycopg_dsn()) as conn:
        pairs, _ = generate_candidate_pairs_for_split(conn, split=split)
        rec_map = fetch_records_for_split(conn, split=split)

    # Restrict to deterministic first max_nodes records so recursive CTE stays fast and apples-to-apples
    sub_nodes = sorted(rec_map.keys())[:max_nodes]
    sub_set = set(sub_nodes)
    sub_pairs = [(a, b) for a, b in pairs if a in sub_set and b in sub_set]

    _, probs, veto_mask = score_pairs_with_artifact(artifact, sub_pairs, rec_map)
    active_edges = [
        (a, b) for (a, b), p, veto in zip(sub_pairs, probs, veto_mask) if (not veto) and float(p) >= tau
    ]

    # 1. In-memory NetworkX connected components
    t_nx0 = time.perf_counter()
    g = nx.Graph()
    g.add_nodes_from(sub_nodes)
    g.add_edges_from(active_edges)
    nx_comps = list(nx.connected_components(g))
    nx_sec = round(time.perf_counter() - t_nx0, 4)

    # 2. PostgreSQL WITH RECURSIVE connected components in temp tables
    with psycopg.connect(get_psycopg_dsn()) as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute("CREATE TEMP TABLE _tmp_nodes (node_id TEXT PRIMARY KEY) ON COMMIT DROP;")
                cur.execute("CREATE TEMP TABLE _tmp_edges (u TEXT NOT NULL, v TEXT NOT NULL) ON COMMIT DROP;")
                cur.executemany("INSERT INTO _tmp_nodes (node_id) VALUES (%s);", [(n,) for n in sub_nodes])
                directed_edges = [(u, v) for u, v in active_edges] + [(v, u) for u, v in active_edges]
                if directed_edges:
                    cur.executemany("INSERT INTO _tmp_edges (u, v) VALUES (%s, %s);", directed_edges)
                cur.execute("CREATE INDEX _idx_tmp_edges_u ON _tmp_edges (u);")

                t_sql0 = time.perf_counter()
                cur.execute(
                    """
                    WITH RECURSIVE reach(start_node, node_id) AS (
                        SELECT node_id, node_id FROM _tmp_nodes
                        UNION
                        SELECT r.start_node, e.v
                        FROM reach r
                        JOIN _tmp_edges e ON e.u = r.node_id
                    )
                    SELECT COUNT(DISTINCT comp_root) FROM (
                        SELECT start_node, MIN(node_id) AS comp_root
                        FROM reach
                        GROUP BY start_node
                    ) t;
                    """
                )
                sql_comp_count = int(cur.fetchone()[0])
                sql_sec = round(time.perf_counter() - t_sql0, 4)
            raise psycopg.Rollback()

    report = {
        "split": split,
        "subgraph_nodes": len(sub_nodes),
        "thresholded_edges": len(active_edges),
        "tau_merge": tau,
        "networkx_components": len(nx_comps),
        "sql_recursive_components": sql_comp_count,
        "counts_match": len(nx_comps) == sql_comp_count,
        "networkx_sec": nx_sec,
        "sql_recursive_sec": sql_sec,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark SQL WITH RECURSIVE vs NetworkX connected components.")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--max-nodes", type=int, default=2000)
    args = parser.parse_args()
    print(json.dumps(run_graph_benchmark(split=args.split, max_nodes=args.max_nodes), indent=2))


if __name__ == "__main__":
    main()

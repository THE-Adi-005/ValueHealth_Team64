"""Split-isolated multi-pass PostgreSQL blocking with adaptive block caps and pair budget."""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Any

import psycopg
from rapidfuzz import fuzz

from src.ingestion.loader import get_psycopg_dsn


def _pairs_from_buckets(
    buckets: dict[Any, list[str]],
    max_block_cap: int,
    overflow_buckets: dict[Any, list[str]] | None = None,
) -> set[tuple[str, str]]:
    """Emit deduplicated unordered pairs (r1 < r2), refining oversized blocks via secondary keys."""
    pairs: set[tuple[str, str]] = set()
    for key, rids in buckets.items():
        n = len(rids)
        if n < 2:
            continue
        if n <= max_block_cap:
            rids_sorted = sorted(rids)
            for i in range(n):
                a = rids_sorted[i]
                for j in range(i + 1, n):
                    pairs.add((a, rids_sorted[j]))
        elif overflow_buckets is not None:
            # Handled via finer secondary key buckets passed separately
            continue
    if overflow_buckets is not None:
        for _, rids in overflow_buckets.items():
            n = len(rids)
            if 2 <= n <= max_block_cap:
                rids_sorted = sorted(rids)
                for i in range(n):
                    a = rids_sorted[i]
                    for j in range(i + 1, n):
                        pairs.add((a, rids_sorted[j]))
    return pairs


def generate_candidate_pairs_for_split(
    conn: psycopg.Connection[Any],
    split: str,
    relative_cap_ratio: float = 0.001,
    min_cap: int = 30,
    fuzzy_threshold: float = 0.58,
    max_pair_budget: int | None = None,
    allowed_record_ids: set[str] | None = None,
) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    """Generate split-isolated candidate pairs using 5 indexed/hybrid passes within budget.

    Passes 1-4 run split-isolated SQL self-joins leveraging composite B-tree indexes.
    Pass 5 executes bounded fuzzy surname/full-name recovery within (birth_year, last_initial)
    buckets so bulk blocking finishes in seconds while keeping pg_trgm GIN for live/incremental lookup.
    """
    t0 = time.perf_counter()
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM source_records WHERE split = %s;", (split,))
        n_split = int(cur.fetchone()[0])

    if n_split < 2:
        return [], {"split": split, "n_records": n_split, "total_pairs": 0}

    cap = max(min_cap, int(relative_cap_ratio * n_split))

    pass_stats: dict[str, int] = {}
    all_pairs: set[tuple[str, str]] = set()

    def _sql_join_pass(sql: str, params: tuple[Any, ...], pass_name: str) -> set[tuple[str, str]]:
        t_p = time.perf_counter()
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        if allowed_record_ids is not None:
            found = {(a, b) for a, b in rows if a in allowed_record_ids and b in allowed_record_ids}
        else:
            found = set(rows)
        pass_stats[pass_name] = len(found)
        pass_stats[f"{pass_name}_sec"] = round(time.perf_counter() - t_p, 3)  # type: ignore[assignment]
        return found

    # Pass 1: Split + Phonetic Surname + Birth Year (capped + overflow refined by first initial)
    pass1_sql = """
    WITH key_counts AS (
        SELECT dmeta_last, birth_year, COUNT(*) AS cnt
        FROM source_records
        WHERE split = %s AND dmeta_last IS NOT NULL AND birth_year IS NOT NULL
        GROUP BY dmeta_last, birth_year
    ),
    normal_pairs AS (
        SELECT a.record_id AS r1, b.record_id AS r2
        FROM source_records a
        JOIN key_counts k ON a.dmeta_last = k.dmeta_last AND a.birth_year = k.birth_year
        JOIN source_records b ON b.split = a.split
                             AND b.dmeta_last = a.dmeta_last
                             AND b.birth_year = a.birth_year
                             AND a.record_id < b.record_id
        WHERE a.split = %s AND k.cnt BETWEEN 2 AND %s
    ),
    overflow_keys AS (
        SELECT a.dmeta_last, a.birth_year, LEFT(a.first_name_norm, 1) AS f_init, COUNT(*) AS cnt
        FROM source_records a
        JOIN key_counts k ON a.dmeta_last = k.dmeta_last AND a.birth_year = k.birth_year
        WHERE a.split = %s AND k.cnt > %s AND a.first_name_norm IS NOT NULL
        GROUP BY a.dmeta_last, a.birth_year, LEFT(a.first_name_norm, 1)
        HAVING COUNT(*) BETWEEN 2 AND %s
    ),
    overflow_pairs AS (
        SELECT a.record_id AS r1, b.record_id AS r2
        FROM source_records a
        JOIN overflow_keys ok ON a.dmeta_last = ok.dmeta_last
                             AND a.birth_year = ok.birth_year
                             AND LEFT(a.first_name_norm, 1) = ok.f_init
        JOIN source_records b ON b.split = a.split
                             AND b.dmeta_last = a.dmeta_last
                             AND b.birth_year = a.birth_year
                             AND LEFT(b.first_name_norm, 1) = ok.f_init
                             AND a.record_id < b.record_id
        WHERE a.split = %s
    )
    SELECT r1, r2 FROM normal_pairs
    UNION
    SELECT r1, r2 FROM overflow_pairs;
    """
    all_pairs |= _sql_join_pass(pass1_sql, (split, split, cap, split, cap, cap, split), "pass1_dmeta_last_byear")

    # Pass 2: Split + Exact DOB + Phonetic First Name (catches surname changes / typos)
    pass2_sql = """
    WITH key_counts AS (
        SELECT dob_norm, dmeta_first, COUNT(*) AS cnt
        FROM source_records
        WHERE split = %s AND dob_norm IS NOT NULL AND dmeta_first IS NOT NULL
        GROUP BY dob_norm, dmeta_first
        HAVING COUNT(*) BETWEEN 2 AND %s
    )
    SELECT a.record_id, b.record_id
    FROM source_records a
    JOIN key_counts k ON a.dob_norm = k.dob_norm AND a.dmeta_first = k.dmeta_first
    JOIN source_records b ON b.split = a.split
                         AND b.dob_norm = a.dob_norm
                         AND b.dmeta_first = a.dmeta_first
                         AND a.record_id < b.record_id
    WHERE a.split = %s;
    """
    all_pairs |= _sql_join_pass(pass2_sql, (split, cap, split), "pass2_dob_dmeta_first")

    # Pass 3a: Split + Exact Normalized Phone
    pass3a_sql = """
    WITH key_counts AS (
        SELECT phone_norm
        FROM source_records
        WHERE split = %s AND phone_norm IS NOT NULL
        GROUP BY phone_norm
        HAVING COUNT(*) BETWEEN 2 AND %s
    )
    SELECT a.record_id, b.record_id
    FROM source_records a
    JOIN key_counts k ON a.phone_norm = k.phone_norm
    JOIN source_records b ON b.split = a.split
                         AND b.phone_norm = a.phone_norm
                         AND a.record_id < b.record_id
    WHERE a.split = %s;
    """
    all_pairs |= _sql_join_pass(pass3a_sql, (split, cap, split), "pass3a_phone")

    # Pass 3b: Split + Normalized Member ID (exact) + Masked 4-char suffix with birth_year
    pass3b_sql = """
    WITH key_counts AS (
        SELECT member_id_norm
        FROM source_records
        WHERE split = %s AND member_id_norm IS NOT NULL
        GROUP BY member_id_norm
        HAVING COUNT(*) BETWEEN 2 AND %s
    )
    SELECT a.record_id, b.record_id
    FROM source_records a
    JOIN key_counts k ON a.member_id_norm = k.member_id_norm
    JOIN source_records b ON b.split = a.split
                         AND b.member_id_norm = a.member_id_norm
                         AND a.record_id < b.record_id
    WHERE a.split = %s;
    """
    all_pairs |= _sql_join_pass(pass3b_sql, (split, cap, split), "pass3b_member_id")

    # Pass 4: Split + Postal Code + Phonetic Surname (catches DOB typos/missing DOB)
    pass4_sql = """
    WITH key_counts AS (
        SELECT postal_code, dmeta_last
        FROM source_records
        WHERE split = %s AND postal_code IS NOT NULL AND dmeta_last IS NOT NULL
        GROUP BY postal_code, dmeta_last
        HAVING COUNT(*) BETWEEN 2 AND %s
    )
    SELECT a.record_id, b.record_id
    FROM source_records a
    JOIN key_counts k ON a.postal_code = k.postal_code AND a.dmeta_last = k.dmeta_last
    JOIN source_records b ON b.split = a.split
                         AND b.postal_code = a.postal_code
                         AND b.dmeta_last = a.dmeta_last
                         AND a.record_id < b.record_id
    WHERE a.split = %s;
    """
    all_pairs |= _sql_join_pass(pass4_sql, (split, cap, split), "pass4_postal_dmeta_last")

    # Pass 5 (In-Memory Bounded Fuzzy Recovery + Masked Member-ID Suffix + Swapped DOB):
    # Catches typos that break Metaphone, name swaps, and DD<->MM DOB transpositions cleanly within budget.
    t_p5 = time.perf_counter()
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT record_id, full_name_norm, first_name_norm, last_name_norm,
                   birth_year, birth_month, birth_day, postal_code, member_id_norm
            FROM source_records
            WHERE split = %s;
            """,
            (split,),
        )
        rows = cur.fetchall()

    mid_suffix_buckets: dict[tuple[str, int], list[str]] = defaultdict(list)
    dob_swap_buckets: dict[tuple[int, int, int, str], list[str]] = defaultdict(list)
    fuzzy_buckets: dict[tuple[int, str], list[tuple[str, str]]] = defaultdict(list)
    postal_fuzzy_buckets: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    swap_name_buckets: dict[tuple[int, str], list[tuple[str, str]]] = defaultdict(list)

    for rid, full_name, first_n, last_n, byear, bmon, bday, postal, mid in rows:
        if allowed_record_ids is not None and rid not in allowed_record_ids:
            continue
        if mid and len(mid) >= 4 and byear is not None:
            mid_suffix_buckets[(mid[-4:], int(byear))].append(rid)
        if byear is not None and bmon is not None and bday is not None and last_n:
            a, b = min(int(bmon), int(bday)), max(int(bmon), int(bday))
            if b <= 12:
                dob_swap_buckets[(int(byear), a, b, last_n[:2])].append(rid)
        if byear is not None and full_name and last_n:
            fuzzy_buckets[(int(byear), last_n[0])].append((rid, full_name))
        if postal and full_name and last_n:
            postal_fuzzy_buckets[(str(postal), last_n[0])].append((rid, full_name))
        if byear is not None and first_n and last_n and full_name:
            # First/Last initial sorted key catches swapped "Last First" pairs
            init_pair = "".join(sorted([first_n[0], last_n[0]]))
            swap_name_buckets[(int(byear), init_pair)].append((rid, full_name))

    p5_pairs: set[tuple[str, str]] = set()
    p5_pairs |= _pairs_from_buckets(mid_suffix_buckets, max_block_cap=cap)
    p5_pairs |= _pairs_from_buckets(dob_swap_buckets, max_block_cap=cap)

    thresh_100 = fuzzy_threshold * 100.0
    for bucket_map in (fuzzy_buckets, postal_fuzzy_buckets, swap_name_buckets):
        for _, items in bucket_map.items():
            m = len(items)
            if m < 2 or m > cap * 3:
                continue
            items_sorted = sorted(items, key=lambda x: x[0])
            for i in range(m):
                rid1, name1 = items_sorted[i]
                for j in range(i + 1, m):
                    rid2, name2 = items_sorted[j]
                    pair = (rid1, rid2)
                    if pair in all_pairs or pair in p5_pairs:
                        continue
                    if fuzz.token_sort_ratio(name1, name2) >= thresh_100:
                        p5_pairs.add(pair)

    pass_stats["pass5_fuzzy_and_swaps"] = len(p5_pairs)
    pass_stats["pass5_sec"] = round(time.perf_counter() - t_p5, 3)  # type: ignore[assignment]
    all_pairs |= p5_pairs

    sorted_pairs = sorted(all_pairs)
    if max_pair_budget is not None and len(sorted_pairs) > max_pair_budget:
        raise RuntimeError(
            f"Candidate pair budget exceeded for split={split}: {len(sorted_pairs)} > {max_pair_budget}"
        )

    pass_stats["total_unique_pairs"] = len(sorted_pairs)
    pass_stats["block_cap_used"] = cap
    pass_stats["total_sec"] = round(time.perf_counter() - t0, 3)  # type: ignore[assignment]
    return sorted_pairs, pass_stats


def query_single_record_candidates(
    conn: psycopg.Connection[Any],
    rec: dict[str, Any],
    split: str = "train",
    trigram_threshold: float = 0.45,
    trigram_limit: int = 25,
) -> list[dict[str, Any]]:
    """Retrieve candidate matches for one incoming record via indexed Postgres lookups (API & incremental)."""
    candidates: dict[str, dict[str, Any]] = {}

    def _add_rows(rows: list[tuple[Any, ...]]) -> None:
        for row in rows:
            rid = row[0]
            if rid != rec.get("record_id") and rid not in candidates:
                candidates[rid] = {
                    "record_id": rid,
                    "source_system": row[1],
                    "first_name_norm": row[2],
                    "middle_name_norm": row[3],
                    "last_name_norm": row[4],
                    "full_name_norm": row[5],
                    "dmeta_first": row[6],
                    "dmeta_last": row[7],
                    "dob_norm": row[8],
                    "birth_year": row[9],
                    "birth_month": row[10],
                    "birth_day": row[11],
                    "gender_norm": row[12],
                    "phone_norm": row[13],
                    "address_norm": row[14],
                    "house_number_norm": row[15],
                    "postal_code": row[16],
                    "member_id_norm": row[17],
                }

    cols = """
        record_id, source_system, first_name_norm, middle_name_norm, last_name_norm,
        full_name_norm, dmeta_first, dmeta_last, dob_norm, birth_year, birth_month,
        birth_day, gender_norm, phone_norm, address_norm, house_number_norm, postal_code, member_id_norm
    """

    with conn.cursor() as cur:
        if rec.get("dmeta_last") and rec.get("birth_year"):
            cur.execute(
                f"SELECT {cols} FROM source_records WHERE split = %s AND dmeta_last = %s AND birth_year = %s LIMIT 100;",
                (split, rec["dmeta_last"], rec["birth_year"]),
            )
            _add_rows(cur.fetchall())

        if rec.get("dob_norm") and rec.get("dmeta_first"):
            cur.execute(
                f"SELECT {cols} FROM source_records WHERE split = %s AND dob_norm = %s AND dmeta_first = %s LIMIT 100;",
                (split, rec["dob_norm"], rec["dmeta_first"]),
            )
            _add_rows(cur.fetchall())

        if rec.get("phone_norm"):
            cur.execute(
                f"SELECT {cols} FROM source_records WHERE split = %s AND phone_norm = %s LIMIT 50;",
                (split, rec["phone_norm"]),
            )
            _add_rows(cur.fetchall())

        if rec.get("member_id_norm"):
            cur.execute(
                f"SELECT {cols} FROM source_records WHERE split = %s AND member_id_norm = %s LIMIT 50;",
                (split, rec["member_id_norm"]),
            )
            _add_rows(cur.fetchall())

        if rec.get("postal_code") and rec.get("dmeta_last"):
            cur.execute(
                f"SELECT {cols} FROM source_records WHERE split = %s AND postal_code = %s AND dmeta_last = %s LIMIT 50;",
                (split, rec["postal_code"], rec["dmeta_last"]),
            )
            _add_rows(cur.fetchall())

    if rec.get("full_name_norm"):
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute("SELECT set_config('pg_trgm.similarity_threshold', %s, true);", (str(trigram_threshold),))
                cur.execute(
                    f"""
                    SELECT {cols}
                    FROM source_records
                    WHERE split = %s AND full_name_norm %% %s
                    ORDER BY full_name_norm <-> %s
                    LIMIT %s;
                    """,
                    (split, rec["full_name_norm"], rec["full_name_norm"], trigram_limit),
                )
                _add_rows(cur.fetchall())

    return list(candidates.values())

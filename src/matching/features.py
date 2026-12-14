"""Vectorized domain pairwise feature extraction (non-circular, zero ground-truth leakage)."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

import numpy as np
import psycopg
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler, Levenshtein

# Intentionally keeps ONLY shared nicknames; excludes generator-only nicknames to avoid circularity.
_SHARED_GROUPS: tuple[tuple[str, ...], ...] = (
    ("william", "bill", "will"),
    ("robert", "bob", "rob"),
    ("elizabeth", "liz", "beth"),
    ("james", "jim", "jimmy"),
    ("patricia", "pat", "trish"),
    ("michael", "mike"),
    ("jennifer", "jen", "jenny"),
    ("richard", "rick", "dick"),
    ("susan", "sue"),
    ("thomas", "tom"),
    ("joseph", "joe"),
    ("christopher", "chris"),
)

NICKNAME_ROOT: dict[str, str] = {
    variant: group[0] for group in _SHARED_GROUPS for variant in group
}

FEATURE_NAMES: tuple[str, ...] = (
    "first_jw",
    "last_jw",
    "full_jw",
    "full_token_sort",
    "full_token_set",
    "dmeta_first_eq",
    "dmeta_last_eq",
    "first_initial_eq",
    "middle_initial_match",
    "nickname_match",
    "name_swapped_score",
    "dob_exact",
    "birth_year_eq",
    "birth_year_abs_diff",
    "dob_dm_swapped",
    "dob_str_sim",
    "dob_conflict",
    "phone_exact",
    "phone_sim",
    "postal_eq",
    "house_number_eq",
    "house_number_conflict",
    "address_token_set",
    "member_id_exact",
    "member_id_suffix_match",
    "member_id_conflict",
    "gender_match",
    "gender_conflict",
    "num_matching_fields",
    "num_conflicting_fields",
    "num_both_present",
    "twin_risk_flag",
)

FEATURE_INDEX: dict[str, int] = {name: i for i, name in enumerate(FEATURE_NAMES)}


def fetch_records_for_split(conn: psycopg.Connection[Any], split: str) -> dict[str, dict[str, Any]]:
    """Load normalized observable fields for one split from Postgres (never loads ground truth)."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT record_id, source_system, first_name_norm, middle_name_norm, last_name_norm,
                   full_name_norm, dmeta_first, dmeta_last, dob_norm, birth_year, birth_month,
                   birth_day, gender_norm, phone_norm, address_norm, house_number_norm,
                   postal_code, member_id_norm, extra_attributes
            FROM source_records
            WHERE split = %s;
            """,
            (split,),
        )
        rows = cur.fetchall()

    cols = (
        "record_id",
        "source_system",
        "first_name_norm",
        "middle_name_norm",
        "last_name_norm",
        "full_name_norm",
        "dmeta_first",
        "dmeta_last",
        "dob_norm",
        "birth_year",
        "birth_month",
        "birth_day",
        "gender_norm",
        "phone_norm",
        "address_norm",
        "house_number_norm",
        "postal_code",
        "member_id_norm",
        "extra_attributes",
    )
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        rec = dict(zip(cols, row))
        out[rec["record_id"]] = _prep_rec(rec)
    return out


def _prep_rec(rec: dict[str, Any]) -> dict[str, Any]:
    """Precompute compact tuple fields on a record for fast pair scoring."""
    dob = rec.get("dob_norm")
    if isinstance(dob, str) and dob:
        dob_str = dob.replace("-", "")
    elif isinstance(dob, date):
        dob_str = dob.strftime("%Y%m%d")
    else:
        dob_str = ""

    f = rec.get("first_name_norm") or ""
    m = rec.get("middle_name_norm") or ""
    l = rec.get("last_name_norm") or ""
    full = rec.get("full_name_norm") or ""
    df = rec.get("dmeta_first") or ""
    dl = rec.get("dmeta_last") or ""
    ph = rec.get("phone_norm") or ""
    addr = rec.get("address_norm") or ""
    hno = rec.get("house_number_norm") or ""
    post = rec.get("postal_code") or ""
    mid = rec.get("member_id_norm") or ""
    g = rec.get("gender_norm") or "U"

    by = rec.get("birth_year")
    bm = rec.get("birth_month")
    bd = rec.get("birth_day")
    if dob_str and by is None and len(dob_str) == 8:
        by = int(dob_str[:4])
        bm = int(dob_str[4:6])
        bd = int(dob_str[6:8])

    return {
        "record_id": rec["record_id"],
        "first": f,
        "first_init": f[0] if f else "",
        "first_nick": NICKNAME_ROOT.get(f, ""),
        "middle_init": m[0] if m else "",
        "last": l,
        "full": full,
        "df": df,
        "dl": dl,
        "dob_str": dob_str,
        "by": int(by) if by is not None else -1,
        "bm": int(bm) if bm is not None else -1,
        "bd": int(bd) if bd is not None else -1,
        "gender": g,
        "phone": ph,
        "addr": addr,
        "hno": hno,
        "postal": post,
        "mid": mid,
        "mid_last4": mid[-4:] if len(mid) >= 4 else "",
    }


def ensure_prepped(rec: dict[str, Any]) -> dict[str, Any]:
    """Ensure a record dictionary has prepped fast keys."""
    if "dob_str" in rec and "first_nick" in rec:
        return rec
    return _prep_rec(rec)


def extract_pair_features(
    pairs: list[tuple[str, str]],
    rec_map: dict[str, dict[str, Any]],
) -> np.ndarray:
    """Compute float32 feature matrix (N_pairs, N_features) using RapidFuzz C++ kernels."""
    n = len(pairs)
    n_feat = len(FEATURE_NAMES)
    X = np.zeros((n, n_feat), dtype=np.float32)
    if n == 0:
        return X

    jw = JaroWinkler.similarity
    tsort = fuzz.token_sort_ratio
    tset = fuzz.token_set_ratio
    lev = Levenshtein.distance

    prepped = {k: ensure_prepped(v) for k, v in rec_map.items()}

    for i, (r1, r2) in enumerate(pairs):
        a = prepped[r1]
        b = prepped[r2]

        f1, f2 = a["first"], b["first"]
        l1, l2 = a["last"], b["last"]
        full1, full2 = a["full"], b["full"]

        first_jw = jw(f1, f2) if (f1 and f2) else -1.0
        last_jw = jw(l1, l2) if (l1 and l2) else -1.0
        full_jw = jw(full1, full2) if (full1 and full2) else -1.0
        full_tsort = (tsort(full1, full2) / 100.0) if (full1 and full2) else -1.0
        full_tset = (tset(full1, full2) / 100.0) if (full1 and full2) else -1.0

        df1, df2 = a["df"], b["df"]
        dl1, dl2 = a["dl"], b["dl"]
        df_eq = 1.0 if (df1 and df2 and df1 == df2) else (0.0 if (df1 and df2) else -1.0)
        dl_eq = 1.0 if (dl1 and dl2 and dl1 == dl2) else (0.0 if (dl1 and dl2) else -1.0)

        fi1, fi2 = a["first_init"], b["first_init"]
        first_init_eq = 1.0 if (fi1 and fi2 and fi1 == fi2) else (0.0 if (fi1 and fi2) else -1.0)

        mi1, mi2 = a["middle_init"], b["middle_init"]
        mid_init_eq = 1.0 if (mi1 and mi2 and mi1 == mi2) else (0.0 if (mi1 and mi2) else -1.0)

        nk1, nk2 = a["first_nick"], b["first_nick"]
        nick_match = 1.0 if (nk1 and nk2 and nk1 == nk2 and f1 != f2) else 0.0

        if f1 and l1 and f2 and l2:
            swap_score = 0.5 * (jw(f1, l2) + jw(l1, f2))
        else:
            swap_score = -1.0

        d1, d2 = a["dob_str"], b["dob_str"]
        by1, by2 = a["by"], b["by"]
        bm1, bm2 = a["bm"], b["bm"]
        bd1, bd2 = a["bd"], b["bd"]

        if d1 and d2:
            dob_exact = 1.0 if d1 == d2 else 0.0
            by_eq = 1.0 if by1 == by2 else 0.0
            by_diff = float(min(100, abs(by1 - by2)))
            dm_swapped = 1.0 if (by1 == by2 and bm1 == bd2 and bd1 == bm2 and bm1 != bd1) else 0.0
            dob_dist = lev(d1, d2)
            dob_sim = 1.0 - (dob_dist / 8.0)
            dob_conflict = 1.0 if (dob_exact == 0.0 and dm_swapped == 0.0 and dob_dist > 1) else 0.0
        else:
            dob_exact = -1.0
            by_eq = -1.0
            by_diff = -1.0
            dm_swapped = 0.0
            dob_sim = -1.0
            dob_conflict = 0.0

        p1, p2 = a["phone"], b["phone"]
        if p1 and p2:
            phone_exact = 1.0 if p1 == p2 else 0.0
            phone_sim = jw(p1, p2)
        else:
            phone_exact = -1.0
            phone_sim = -1.0

        po1, po2 = a["postal"], b["postal"]
        postal_eq = 1.0 if (po1 and po2 and po1 == po2) else (0.0 if (po1 and po2) else -1.0)

        h1, h2 = a["hno"], b["hno"]
        if h1 and h2:
            hno_eq = 1.0 if h1 == h2 else 0.0
            hno_conflict = 1.0 if h1 != h2 else 0.0
        else:
            hno_eq = -1.0
            hno_conflict = 0.0

        ad1, ad2 = a["addr"], b["addr"]
        addr_tset = (tset(ad1, ad2) / 100.0) if (ad1 and ad2) else -1.0

        m1, m2 = a["mid"], b["mid"]
        m4_1, m4_2 = a["mid_last4"], b["mid_last4"]
        if m1 and m2:
            mid_exact = 1.0 if m1 == m2 else 0.0
            mid_suffix = 1.0 if (m1.endswith(m2) or m2.endswith(m1) or (m4_1 and m4_1 == m4_2)) else 0.0
            mid_conflict = 1.0 if (len(m1) >= 6 and len(m2) >= 6 and m4_1 != m4_2) else 0.0
        else:
            mid_exact = -1.0
            mid_suffix = -1.0
            mid_conflict = 0.0

        g1, g2 = a["gender"], b["gender"]
        if g1 in ("M", "F") and g2 in ("M", "F"):
            g_match = 1.0 if g1 == g2 else 0.0
            g_conflict = 1.0 if g1 != g2 else 0.0
        else:
            g_match = -1.0
            g_conflict = 0.0

        n_match = (
            (1.0 if (first_jw >= 0.88 or df_eq == 1.0 or nick_match == 1.0) else 0.0)
            + (1.0 if (last_jw >= 0.88 or dl_eq == 1.0) else 0.0)
            + (1.0 if (dob_exact == 1.0 or dm_swapped == 1.0) else 0.0)
            + (1.0 if phone_exact == 1.0 else 0.0)
            + (1.0 if postal_eq == 1.0 else 0.0)
            + (1.0 if mid_suffix == 1.0 else 0.0)
        )
        n_conflict = g_conflict + hno_conflict + dob_conflict + mid_conflict
        n_both = (
            (1.0 if (f1 and f2) else 0.0)
            + (1.0 if (l1 and l2) else 0.0)
            + (1.0 if (d1 and d2) else 0.0)
            + (1.0 if (p1 and p2) else 0.0)
            + (1.0 if (ad1 and ad2) else 0.0)
            + (1.0 if (m1 and m2) else 0.0)
            + (1.0 if g_match >= 0.0 else 0.0)
        )

        twin_risk = (
            1.0
            if (dob_exact == 1.0 and (postal_eq == 1.0 or phone_exact == 1.0) and 0.0 <= first_jw < 0.75)
            else 0.0
        )

        row = X[i]
        row[0] = first_jw
        row[1] = last_jw
        row[2] = full_jw
        row[3] = full_tsort
        row[4] = full_tset
        row[5] = df_eq
        row[6] = dl_eq
        row[7] = first_init_eq
        row[8] = mid_init_eq
        row[9] = nick_match
        row[10] = swap_score
        row[11] = dob_exact
        row[12] = by_eq
        row[13] = by_diff
        row[14] = dm_swapped
        row[15] = dob_sim
        row[16] = dob_conflict
        row[17] = phone_exact
        row[18] = phone_sim
        row[19] = postal_eq
        row[20] = hno_eq
        row[21] = hno_conflict
        row[22] = addr_tset
        row[23] = mid_exact
        row[24] = mid_suffix
        row[25] = mid_conflict
        row[26] = g_match
        row[27] = g_conflict
        row[28] = n_match
        row[29] = n_conflict
        row[30] = n_both
        row[31] = twin_risk

    return X


def compute_hard_veto_mask(X: np.ndarray) -> np.ndarray:
    """Return boolean mask for near-impossible compound contradictions (never standalone address/DOB)."""
    if len(X) == 0:
        return np.zeros(0, dtype=bool)
    g_conf = X[:, FEATURE_INDEX["gender_conflict"]] == 1.0
    f_jw = X[:, FEATURE_INDEX["first_jw"]]
    mid_eq = X[:, FEATURE_INDEX["member_id_exact"]] == 1.0
    dob_eq = X[:, FEATURE_INDEX["dob_exact"]] == 1.0
    phone_eq = X[:, FEATURE_INDEX["phone_exact"]] == 1.0

    # Opposite reliable gender (M vs F) without exact member ID, AND either low first name or non-matching DOB+phone
    compound_gender_veto = g_conf & (~mid_eq) & (((f_jw >= 0.0) & (f_jw < 0.70)) | ((~dob_eq) & (~phone_eq)))
    return compound_gender_veto

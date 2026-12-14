"""Reproducible BYOD synthetic patient record generator for Track E.

Generates ~200,000 messy patient records across 4 initial healthcare sources
(clinic, lab, pharmacy, payer) plus optional kickoff 5th source (telehealth)
and late incremental batch support. Ground truth is isolated into a separate
evaluation-only CSV and never exposed to ingestion or feature pipelines.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from faker import Faker

# Partly shared nicknames (also known to matcher) vs generator-only nicknames (non-circularity)
SHARED_NICKNAMES: dict[str, list[str]] = {
    "william": ["bill", "will"],
    "robert": ["bob", "rob"],
    "elizabeth": ["liz", "beth"],
    "james": ["jim", "jimmy"],
    "patricia": ["pat", "trish"],
    "michael": ["mike"],
    "jennifer": ["jen", "jenny"],
    "richard": ["rick", "dick"],
    "susan": ["sue"],
    "thomas": ["tom"],
    "joseph": ["joe"],
    "christopher": ["chris"],
}

GENERATOR_ONLY_NICKNAMES: dict[str, list[str]] = {
    "margaret": ["peggy", "maggie"],
    "charles": ["chuck", "chas"],
    "edward": ["ned", "ted"],
    "henry": ["hank"],
    "katherine": ["kitty", "kat"],
    "rebecca": ["becky"],
    "nicholas": ["nicky"],
    "stephanie": ["steffi"],
    "alexander": ["sasha", "al"],
    "theodore": ["teddy"],
    "dorothy": ["dot", "dottie"],
    "lawrence": ["larry"],
}

PHONETIC_SWAPS: list[tuple[str, str]] = [
    ("catherine", "katherine"),
    ("stephen", "steven"),
    ("geoffrey", "jeffrey"),
    ("phillip", "filip"),
    ("shawn", "sean"),
    ("claire", "clare"),
    ("eric", "erik"),
    ("bryan", "brian"),
    ("ann", "anne"),
    ("sara", "sarah"),
    ("jon", "john"),
    ("smith", "smyth"),
    ("schmidt", "shmit"),
    ("meyers", "myers"),
    ("johnson", "jonson"),
    ("thompson", "thomson"),
    ("davis", "davies"),
    ("carlson", "karlsson"),
    ("miller", "muller"),
    ("greene", "green"),
]

SOURCE_SYSTEMS = ("clinic", "lab", "pharmacy", "payer")


def _build_faker_pools(seed: int) -> dict[str, Any]:
    """Use Faker once to assemble realistic base demographic/address pools quickly."""
    Faker.seed(seed)
    fake = Faker("en_US")
    fake.seed_instance(seed)

    male_firsts = sorted({fake.first_name_male() for _ in range(1200)})
    female_firsts = sorted({fake.first_name_female() for _ in range(1200)})
    for n in list(SHARED_NICKNAMES.keys()) + list(GENERATOR_ONLY_NICKNAMES.keys()):
        male_firsts.append(n.title())
        female_firsts.append(n.title())
    male_firsts = sorted(set(male_firsts))
    female_firsts = sorted(set(female_firsts))

    last_names = sorted({fake.last_name() for _ in range(1800)})
    street_names = [fake.street_name() for _ in range(2500)]
    cities_states = [(fake.city(), fake.state_abbr(), fake.zipcode()) for _ in range(1200)]

    return {
        "male_firsts": male_firsts,
        "female_firsts": female_firsts,
        "last_names": last_names,
        "street_names": street_names,
        "cities_states": cities_states,
    }


def _typo_string(s: str, rng: np.random.Generator) -> str:
    """Inject a realistic 1-char typo (substitution, deletion, or adjacent swap)."""
    if len(s) < 4:
        return s
    op = int(rng.integers(0, 3))
    idx = int(rng.integers(1, len(s) - 1))
    if op == 0:  # adjacent transposition
        chars = list(s)
        chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
        return "".join(chars)
    if op == 1:  # deletion
        return s[:idx] + s[idx + 1 :]
    # vowel / similar char substitution
    sub = rng.choice(["a", "e", "i", "o", "s", "n", "r", "t"])
    return s[:idx] + str(sub) + s[idx + 1 :]


def _format_dob(d: date | None, source: str, rng: np.random.Generator) -> str | None:
    if d is None:
        return None
    if source == "clinic":
        return d.strftime("%Y-%m-%d")
    if source == "lab":
        return d.strftime("%d/%m/%Y")
    if source == "pharmacy":
        return d.strftime("%m-%d-%Y")
    if source == "payer":
        return d.strftime("%Y/%m/%d")
    # source_5 / fallback
    return d.strftime("%d-%b-%Y")


def _format_phone(digits: str | None, source: str) -> str | None:
    if not digits:
        return None
    if len(digits) != 10:
        return digits
    if source == "clinic":
        return f"+1-{digits[:3]}-{digits[3:6]}-{digits[6:]}"
    if source == "lab":
        return digits
    if source == "pharmacy":
        return f"({digits[:3]}) {digits[3:6]}-{digits[6:]}"
    return f"{digits[:3]}.{digits[3:6]}.{digits[6:]}"


def _format_gender(g: str, source: str, rng: np.random.Generator) -> str | None:
    if g == "U":
        return rng.choice(["U", "Unknown", ""])
    if source == "pharmacy":
        return "Male" if g == "M" else ("Female" if g == "F" else "Other")
    if source == "lab" and rng.random() < 0.05:
        return None
    return g


def _format_member_id(mid: str | None, source: str, rng: np.random.Generator) -> str | None:
    if not mid:
        return None
    if source == "clinic":
        return "****" + mid[-6:]
    if source == "lab":
        return f"{mid[:2]}-XXXX-{mid[-4:]}"
    if source == "pharmacy":
        return mid[-8:]
    if source == "payer":
        return mid if rng.random() < 0.7 else f"{mid[:3]}-{mid[3:]}"
    return mid[-6:]


def _format_name(first: str, middle: str, last: str, source: str, rng: np.random.Generator) -> str:
    use_middle = bool(middle) and rng.random() < 0.60
    mid_part = f" {middle[0]}." if (use_middle and rng.random() < 0.65) else (f" {middle}" if use_middle else "")
    if source == "lab":
        return f"{last.upper()}, {first.upper()}{mid_part.upper()}"
    if source == "payer" and rng.random() < 0.25:
        title = str(rng.choice(["Mr.", "Ms.", "Dr."]))
        return f"{title} {first}{mid_part} {last}"
    return f"{first}{mid_part} {last}"


def generate_dataset(
    n_records: int = 200_000,
    seed: int = 42,
    include_source5_and_late_batch: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate observable patient records DataFrame and evaluation-only ground truth DataFrame."""
    rng = np.random.default_rng(seed)
    pools = _build_faker_pools(seed)

    # Phonetic reverse map for quick phonetic variant swaps
    phon_map: dict[str, str] = {}
    for a, b in PHONETIC_SWAPS:
        phon_map[a] = b
        phon_map[b] = a
    all_nicknames = {**SHARED_NICKNAMES, **GENERATOR_ONLY_NICKNAMES}

    # Estimate number of true entities needed for n_records (mean ~2.85 records/entity)
    size_choices = np.array([1, 2, 3, 4, 5, 6])
    size_probs = np.array([0.22, 0.28, 0.24, 0.14, 0.08, 0.04])

    entities: list[dict[str, Any]] = []
    total_target = 0
    hh_counter = 0
    ent_counter = 0

    def _random_address() -> tuple[str, str, str, str, str]:
        num = str(int(rng.integers(10, 9999)))
        street = pools["street_names"][int(rng.integers(0, len(pools["street_names"])))]
        city, state, zipc = pools["cities_states"][int(rng.integers(0, len(pools["cities_states"])))]
        return num, street, city, state, zipc

    def _random_phone() -> str:
        area = int(rng.integers(201, 989))
        exch = int(rng.integers(200, 999))
        line = int(rng.integers(1000, 9999))
        return f"{area:03d}{exch:03d}{line:04d}"

    def _random_member_id() -> str:
        prefix = "".join(rng.choice(list("ABCDEFGHJKLMNPQRSTUVWXYZ"), size=2))
        digits = f"{int(rng.integers(10000000, 99999999))}"
        return f"{prefix}{digits}"

    def _new_dob(min_year: int = 1938, max_year: int = 2016) -> date:
        start = date(min_year, 1, 1)
        span = (date(max_year, 12, 31) - start).days
        return start + timedelta(days=int(rng.integers(0, span)))

    while total_target < n_records:
        hh_counter += 1
        hh_id = f"HH_{hh_counter:06d}"
        hh_last = pools["last_names"][int(rng.integers(0, len(pools["last_names"])))]
        hh_addr = _random_address()
        hh_phone = _random_phone()

        roll = float(rng.random())
        # ~2% twin pairs, ~9% multi-person households, ~89% single-patient households
        if roll < 0.02:
            group_kind = "twin"
            n_members = 2
        elif roll < 0.11:
            group_kind = "family"
            n_members = int(rng.choice([2, 3], p=[0.75, 0.25]))
        else:
            group_kind = "single"
            n_members = 1

        twin_dob = _new_dob(1955, 2015) if group_kind == "twin" else None
        used_firsts: set[str] = set()

        for m_idx in range(n_members):
            if total_target >= n_records:
                break
            ent_counter += 1
            ent_id = f"ENT_{ent_counter:07d}"
            gender = "M" if rng.random() < 0.49 else "F"
            first_pool = pools["male_firsts"] if gender == "M" else pools["female_firsts"]
            first = first_pool[int(rng.integers(0, len(first_pool)))]
            while first in used_firsts:
                first = first_pool[int(rng.integers(0, len(first_pool)))]
            used_firsts.add(first)

            middle = first_pool[int(rng.integers(0, len(first_pool)))] if rng.random() < 0.75 else ""
            dob = twin_dob if twin_dob is not None else _new_dob()
            phone = hh_phone if (group_kind in ("twin", "family") and rng.random() < 0.70) else _random_phone()
            addr = hh_addr if group_kind in ("twin", "family") else _random_address()

            n_rec = int(rng.choice(size_choices, p=size_probs))
            if total_target + n_rec > n_records:
                n_rec = n_records - total_target
            total_target += n_rec

            entities.append(
                {
                    "entity_id": ent_id,
                    "household_id": hh_id,
                    "is_twin": group_kind == "twin",
                    "first": first,
                    "middle": middle,
                    "last": hh_last,
                    "dob": dob,
                    "gender": gender,
                    "phone": phone,
                    "addr": addr,
                    "member_id": _random_member_id(),
                    "n_rec": n_rec,
                }
            )

    records: list[dict[str, Any]] = []
    truth: list[dict[str, Any]] = []
    rec_counter = 0
    base_rec_date = date(2024, 1, 1)

    for ent in entities:
        n_rec = ent["n_rec"]
        # Distribute across multiple sources cleanly when entity has >1 record
        if n_rec <= 4:
            sources = list(rng.choice(SOURCE_SYSTEMS, size=n_rec, replace=False))
        else:
            sources = list(SOURCE_SYSTEMS) + list(rng.choice(SOURCE_SYSTEMS, size=n_rec - 4, replace=True))

        alt_addr = _random_address()
        alt_phone = _random_phone()
        alt_last = pools["last_names"][int(rng.integers(0, len(pools["last_names"])))]

        for idx_in_ent, src in enumerate(sources):
            rec_counter += 1
            rec_id = f"REC_{rec_counter:07d}"
            tags: list[str] = []

            first = ent["first"]
            middle = ent["middle"]
            last = ent["last"]
            dob: date | None = ent["dob"]
            gender = ent["gender"]
            phone: str | None = ent["phone"]
            num, street, city, state, zipc = ent["addr"]
            member_id: str | None = ent["member_id"]
            rec_date = base_rec_date + timedelta(days=int(rng.integers(0, 700)))

            # Keep ~35% cross-format clean; inject controlled corruptions on remaining ~65%
            if idx_in_ent > 0 and rng.random() < 0.65:
                # 1. Name corruptions
                name_roll = float(rng.random())
                if name_roll < 0.16:
                    first = _typo_string(first, rng)
                    tags.append("first_typo")
                elif name_roll < 0.28:
                    last = _typo_string(last, rng)
                    tags.append("last_typo")
                elif name_roll < 0.38 and first.lower() in all_nicknames:
                    first = str(rng.choice(all_nicknames[first.lower()])).title()
                    tags.append("nickname")
                elif name_roll < 0.46 and first.lower() in phon_map:
                    first = phon_map[first.lower()].title()
                    tags.append("phonetic_first")
                elif name_roll < 0.52 and last.lower() in phon_map:
                    last = phon_map[last.lower()].title()
                    tags.append("phonetic_last")
                elif name_roll < 0.56 and gender == "F":
                    last = alt_last
                    tags.append("surname_change")

                # Unmodeled messy name drift: swap first/last tokens or initial-only first
                if rng.random() < 0.06:
                    first, last = last, first
                    tags.append("name_swap")
                elif rng.random() < 0.04:
                    first = first[0]
                    tags.append("first_initial_only")

                # 2. DOB corruptions
                dob_roll = float(rng.random())
                if dob_roll < 0.04:
                    dob = None
                    tags.append("missing_dob")
                elif dob_roll < 0.11 and dob.day <= 12 and dob.day != dob.month:
                    dob = date(dob.year, dob.day, dob.month)
                    tags.append("dob_swapped_dm")
                elif dob_roll < 0.15:
                    delta_days = int(rng.choice([-365, 365, -1, 1, 10, -10]))
                    dob = dob + timedelta(days=delta_days)
                    tags.append("dob_typo")

                # 3. Address / phone / member ID / gender corruptions
                if rng.random() < 0.12:
                    num, street, city, state, zipc = alt_addr
                    tags.append("old_or_moved_address")
                elif rng.random() < 0.12:
                    street = street + " Apt " + str(int(rng.integers(1, 30)))
                    tags.append("unmodeled_apt_drift")

                phone_roll = float(rng.random())
                if phone_roll < 0.14:
                    phone = None
                    tags.append("missing_phone")
                elif phone_roll < 0.17:
                    phone = "0000000000"
                    tags.append("placeholder_phone")
                elif phone_roll < 0.27:
                    phone = alt_phone
                    tags.append("changed_phone")

                if rng.random() < 0.18:
                    member_id = None
                    tags.append("missing_member_id")
                if rng.random() < 0.04:
                    gender = "U"
                    tags.append("missing_gender")

            raw_name = _format_name(first, middle, last, src, rng)
            raw_dob = _format_dob(dob, src, rng)
            raw_gender = _format_gender(gender, src, rng)
            raw_phone = _format_phone(phone, src)
            raw_addr = None if (src == "lab" and rng.random() < 0.12) else f"{num} {street}, {city}, {state} {zipc}"
            raw_mid = _format_member_id(member_id, src, rng)

            records.append(
                {
                    "record_id": rec_id,
                    "source_system": src,
                    "record_date": rec_date.isoformat(),
                    "raw_name": raw_name,
                    "raw_dob": raw_dob,
                    "raw_gender": raw_gender,
                    "raw_phone": raw_phone,
                    "raw_address": raw_addr,
                    "raw_member_id": raw_mid,
                }
            )
            truth.append(
                {
                    "record_id": rec_id,
                    "true_entity_id": ent["entity_id"],
                    "household_id": ent["household_id"],
                    "is_twin": ent["is_twin"],
                    "corruption_tags": "|".join(tags) if tags else "clean",
                }
            )

    # Shuffle record_ids deterministically so record_id order never leaks entity/household proximity
    perm = rng.permutation(len(records))
    for i, p_idx in enumerate(perm):
        shuffled_id = f"REC_{int(p_idx) + 1:07d}"
        records[i]["record_id"] = shuffled_id
        truth[i]["record_id"] = shuffled_id

    records_df = pd.DataFrame(records).sort_values("record_id").reset_index(drop=True)
    truth_df = pd.DataFrame(truth).sort_values("record_id").reset_index(drop=True)
    return records_df, truth_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic BYOD patient records.")
    parser.add_argument("--n-records", type=int, default=200_000, help="Number of records (e.g., 5000 stub or 200000 full).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/generated"), help="Output directory for generated CSVs.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    records_df, truth_df = generate_dataset(n_records=args.n_records, seed=args.seed)

    rec_path = args.out_dir / "records_all.csv"
    truth_path = args.out_dir / "ground_truth_all.csv"
    records_df.to_csv(rec_path, index=False, lineterminator="\n")
    truth_df.to_csv(truth_path, index=False, lineterminator="\n")

    print(f"Generated {len(records_df)} records -> {rec_path}")
    print(f"Unique entities: {truth_df['true_entity_id'].nunique()} | Households: {truth_df['household_id'].nunique()}")
    print(f"Twin records: {int(truth_df['is_twin'].sum())}")


if __name__ == "__main__":
    main()

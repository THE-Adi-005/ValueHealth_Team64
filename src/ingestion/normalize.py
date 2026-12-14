"""Deterministic normalization, placeholder nulling, and phonetic key extraction."""

from __future__ import annotations

import re
import unicodedata
from datetime import date, datetime
from typing import Any

import jellyfish

from src.ingestion.adapters import SourceAdapterRegistry, build_default_registry

PLACEHOLDER_STRINGS = frozenset(
    {
        "",
        "na",
        "n/a",
        "none",
        "null",
        "nan",
        "unknown",
        "unk",
        "test",
        "dummy",
        "missing",
        "-",
        "--",
        "---",
    }
)

PLACEHOLDER_PHONES = frozenset(
    {
        "0000000000",
        "9999999999",
        "1234567890",
        "0123456789",
        "1111111111",
        "2222222222",
        "3333333333",
        "4444444444",
        "5555555555",
        "6666666666",
        "7777777777",
        "8888888888",
    }
)

PLACEHOLDER_DOBS = frozenset({date(1900, 1, 1), date(1901, 1, 1)})

TITLE_PREFIXES = frozenset({"mr", "mrs", "ms", "miss", "dr", "prof", "rev"})
NAME_SUFFIXES = frozenset({"jr", "sr", "ii", "iii", "iv", "md", "phd"})

ADDRESS_ABBREV = {
    "st": "street",
    "str": "street",
    "rd": "road",
    "ave": "avenue",
    "av": "avenue",
    "blvd": "boulevard",
    "dr": "drive",
    "ln": "lane",
    "ct": "court",
    "pl": "place",
    "cir": "circle",
    "pkwy": "parkway",
    "apt": "unit",
    "ste": "unit",
    "suite": "unit",
    "unit": "unit",
    "n": "north",
    "s": "south",
    "e": "east",
    "w": "west",
}


def _clean_raw(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    if s.lower() in PLACEHOLDER_STRINGS:
        return None
    return s


def _ascii_fold(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def normalize_name(raw_name: Any, name_is_last_first: bool = False) -> dict[str, str | None]:
    """Normalize name tokens and compute jellyfish Metaphone phonetic keys."""
    s = _clean_raw(raw_name)
    if not s:
        return {
            "first_name_norm": None,
            "middle_name_norm": None,
            "last_name_norm": None,
            "full_name_norm": None,
            "dmeta_first": None,
            "dmeta_last": None,
        }

    folded = _ascii_fold(s).lower()
    # Handle "LAST, FIRST MIDDLE" explicitly before stripping punctuation
    if "," in folded:
        parts = [p.strip() for p in folded.split(",", 1)]
        if len(parts) == 2 and parts[0] and parts[1]:
            folded = f"{parts[1]} {parts[0]}"
    elif name_is_last_first:
        toks_raw = re.findall(r"[a-z]+", folded)
        if len(toks_raw) >= 2:
            folded = " ".join(toks_raw[1:] + [toks_raw[0]])

    tokens = re.findall(r"[a-z]+", folded)
    while tokens and tokens[0] in TITLE_PREFIXES:
        tokens.pop(0)
    while tokens and tokens[-1] in NAME_SUFFIXES:
        tokens.pop()

    if not tokens:
        return {
            "first_name_norm": None,
            "middle_name_norm": None,
            "last_name_norm": None,
            "full_name_norm": None,
            "dmeta_first": None,
            "dmeta_last": None,
        }

    if len(tokens) == 1:
        first, middle, last = tokens[0], None, None
    elif len(tokens) == 2:
        first, middle, last = tokens[0], None, tokens[1]
    else:
        first, middle, last = tokens[0], " ".join(tokens[1:-1]), tokens[-1]

    full_name_norm = " ".join(tokens)
    dmeta_first = jellyfish.metaphone(first) if (first and len(first) >= 2) else None
    dmeta_last = jellyfish.metaphone(last) if (last and len(last) >= 2) else None

    return {
        "first_name_norm": first,
        "middle_name_norm": middle,
        "last_name_norm": last,
        "full_name_norm": full_name_norm,
        "dmeta_first": dmeta_first or None,
        "dmeta_last": dmeta_last or None,
    }


def normalize_dob(
    raw_dob: Any,
    date_formats: tuple[str, ...] = ("%Y-%m-%d", "%d/%m/%Y", "%m-%d-%Y", "%Y/%m/%d"),
) -> tuple[date | None, int | None, int | None, int | None]:
    """Parse DOB using source-specific formats first; return (date, year, month, day)."""
    s = _clean_raw(raw_dob)
    if not s:
        return None, None, None, None

    all_formats = list(dict.fromkeys([*date_formats, "%Y-%m-%d", "%d/%m/%Y", "%m-%d-%Y", "%Y/%m/%d", "%d-%b-%Y"]))
    parsed: date | None = None
    for fmt in all_formats:
        try:
            parsed = datetime.strptime(s, fmt).date()
            break
        except ValueError:
            continue

    if parsed is None or parsed in PLACEHOLDER_DOBS or not (1900 < parsed.year <= 2030):
        return None, None, None, None

    return parsed, parsed.year, parsed.month, parsed.day


def normalize_record_date(
    raw_date: Any,
    date_formats: tuple[str, ...] = ("%Y-%m-%d", "%d/%m/%Y", "%m-%d-%Y", "%Y/%m/%d"),
) -> date | None:
    """Parse event/record date safely."""
    s = _clean_raw(raw_date)
    if not s:
        return None
    for fmt in dict.fromkeys([*date_formats, "%Y-%m-%d", "%d/%m/%Y", "%m-%d-%Y", "%Y/%m/%d"]):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def normalize_gender(raw_gender: Any) -> str:
    """Normalize gender into strict ('M', 'F', 'O', 'U') domain."""
    s = _clean_raw(raw_gender)
    if not s:
        return "U"
    low = s.lower()
    if low in ("m", "male", "man"):
        return "M"
    if low in ("f", "female", "woman"):
        return "F"
    if low in ("o", "other", "non-binary", "nb"):
        return "O"
    return "U"


def normalize_phone(raw_phone: Any) -> str | None:
    """Normalize phone to trailing 10 digits while nulling junk placeholders."""
    s = _clean_raw(raw_phone)
    if not s:
        return None
    digits = re.sub(r"\D", "", s)
    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]
    elif len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    if len(digits) < 7:
        return None
    if len(digits) > 10:
        digits = digits[-10:]
    if digits in PLACEHOLDER_PHONES or len(set(digits)) == 1:
        return None
    return digits


def normalize_address(raw_addr: Any) -> dict[str, str | None]:
    """Normalize street address tokens and extract house number + postal code."""
    s = _clean_raw(raw_addr)
    if not s:
        return {"address_norm": None, "house_number_norm": None, "postal_code": None}

    folded = _ascii_fold(s).lower().replace("#", " unit ")
    raw_tokens = re.findall(r"[a-z0-9]+", folded)
    if not raw_tokens:
        return {"address_norm": None, "house_number_norm": None, "postal_code": None}

    house_number = raw_tokens[0] if raw_tokens[0].isdigit() else None

    postal_code = None
    if len(raw_tokens[-1]) in (5, 6) and raw_tokens[-1].isdigit():
        postal_code = raw_tokens[-1]

    norm_tokens = [ADDRESS_ABBREV.get(tok, tok) for tok in raw_tokens]
    return {
        "address_norm": " ".join(norm_tokens),
        "house_number_norm": house_number,
        "postal_code": postal_code,
    }


def normalize_member_id(raw_mid: Any) -> str | None:
    """Normalize partial insurance member ID, stripping mask characters and junk."""
    s = _clean_raw(raw_mid)
    if not s:
        return None
    upper = _ascii_fold(s).upper()
    # Strip explicit masking characters (* and runs of 3+ X masking characters)
    unmasked = re.sub(r"\*+", "", upper)
    unmasked = re.sub(r"X{3,}", "", unmasked)
    cleaned = re.sub(r"[^A-Z0-9]", "", unmasked)
    if len(cleaned) < 4 or len(set(cleaned)) == 1:
        return None
    return cleaned


def normalize_record(
    raw_row: dict[str, Any],
    registry: SourceAdapterRegistry | None = None,
    split: str | None = None,
    batch_id: str = "initial",
) -> dict[str, Any]:
    """Run adapter extraction + deterministic normalization for one source record."""
    reg = registry or build_default_registry()
    extracted = reg.extract_raw_record(raw_row)

    name_parts = normalize_name(
        extracted.get("raw_name"),
        name_is_last_first=bool(extracted.get("name_is_last_first", False)),
    )
    dob_norm, b_year, b_month, b_day = normalize_dob(
        extracted.get("raw_dob"),
        date_formats=extracted.get("date_formats", ("%Y-%m-%d",)),
    )
    rec_date = normalize_record_date(
        extracted.get("record_date"),
        date_formats=extracted.get("record_date_formats", ("%Y-%m-%d",)),
    )
    addr_parts = normalize_address(extracted.get("raw_address"))

    return {
        "record_id": str(extracted["record_id"]),
        "source_system": str(extracted["source_system"]),
        "split": str(split or raw_row.get("split") or "train"),
        "batch_id": str(raw_row.get("batch_id") or batch_id),
        "record_date": rec_date,
        "raw_name": _clean_raw(extracted.get("raw_name")),
        "raw_dob": _clean_raw(extracted.get("raw_dob")),
        "raw_gender": _clean_raw(extracted.get("raw_gender")),
        "raw_phone": _clean_raw(extracted.get("raw_phone")),
        "raw_address": _clean_raw(extracted.get("raw_address")),
        "raw_member_id": _clean_raw(extracted.get("raw_member_id")),
        "extra_attributes": extracted.get("extra_attributes") or {},
        **name_parts,
        "dob_norm": dob_norm,
        "birth_year": b_year,
        "birth_month": b_month,
        "birth_day": b_day,
        "gender_norm": normalize_gender(extracted.get("raw_gender")),
        "phone_norm": normalize_phone(extracted.get("raw_phone")),
        **addr_parts,
        "member_id_norm": normalize_member_id(extracted.get("raw_member_id")),
    }

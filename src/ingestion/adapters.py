"""Config-driven source adapter registry for heterogeneous healthcare feeds.

Each source system can specify custom column mappings, date formats, name ordering,
and extra fields (routed to JSONB extra_attributes) so a new kickoff source plugs
in via registration without modifying core ingestion or matching logic.
"""

import math
from dataclasses import dataclass, field
from typing import Any


def _is_missing(val: Any) -> bool:
    """Return True if value is None, empty string, or float NaN."""
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    if isinstance(val, str) and val.strip() == "":
        return True
    return False


@dataclass(frozen=True)
class SourceAdapterSpec:
    """Declarative format contract for a single patient data source."""

    source_system: str
    field_map: dict[str, str]
    date_formats: tuple[str, ...]
    record_date_formats: tuple[str, ...] = ("%Y-%m-%d", "%d/%m/%Y", "%m-%d-%Y", "%Y/%m/%d")
    name_is_last_first: bool = False
    extra_fields: tuple[str, ...] = field(default_factory=tuple)


class SourceAdapterRegistry:
    """Registry mapping source_system names to format adapters."""

    def __init__(self) -> None:
        self._adapters: dict[str, SourceAdapterSpec] = {}

    def register(self, spec: SourceAdapterSpec) -> None:
        """Register or update a source adapter spec."""
        self._adapters[spec.source_system.lower()] = spec

    def get(self, source_system: str) -> SourceAdapterSpec:
        """Fetch adapter spec by source name; fall back to generic spec if unregistered."""
        key = (source_system or "").strip().lower()
        if key in self._adapters:
            return self._adapters[key]
        return SourceAdapterSpec(
            source_system=key or "unknown",
            field_map={
                "record_id": "record_id",
                "record_date": "record_date",
                "raw_name": "raw_name",
                "raw_dob": "raw_dob",
                "raw_gender": "raw_gender",
                "raw_phone": "raw_phone",
                "raw_address": "raw_address",
                "raw_member_id": "raw_member_id",
            },
            date_formats=("%Y-%m-%d", "%d/%m/%Y", "%m-%d-%Y", "%Y/%m/%d"),
        )

    def list_sources(self) -> list[str]:
        """Return registered source system names."""
        return sorted(self._adapters.keys())

    def extract_raw_record(self, row: dict[str, Any], source_system: str | None = None) -> dict[str, Any]:
        """Map a raw source row into canonical raw fields plus extra_attributes JSON."""
        src = (source_system or str(row.get("source_system") or "")).strip().lower()
        spec = self.get(src)

        extracted: dict[str, Any] = {
            "source_system": src or spec.source_system,
            "name_is_last_first": spec.name_is_last_first,
            "date_formats": spec.date_formats,
            "record_date_formats": spec.record_date_formats,
        }
        consumed_cols = {"source_system", "split", "batch_id"}

        for canonical_key, raw_col in spec.field_map.items():
            consumed_cols.add(raw_col)
            extracted[canonical_key] = row.get(raw_col)

        extra: dict[str, Any] = {}
        for extra_col in spec.extra_fields:
            if extra_col in row and not _is_missing(row[extra_col]):
                extra[extra_col] = row[extra_col]
                consumed_cols.add(extra_col)

        # Preserve any unforeseen source columns cleanly in extra_attributes
        excluded = {"true_entity_id", "household_id", "is_twin", "corruption_tags"}
        for k, v in row.items():
            if k not in consumed_cols and k not in excluded and not _is_missing(v):
                extra[k] = v

        extracted["extra_attributes"] = extra
        return extracted


def build_default_registry() -> SourceAdapterRegistry:
    """Create registry preloaded with the 4 initial synthetic healthcare sources."""
    registry = SourceAdapterRegistry()

    standard_map = {
        "record_id": "record_id",
        "record_date": "record_date",
        "raw_name": "raw_name",
        "raw_dob": "raw_dob",
        "raw_gender": "raw_gender",
        "raw_phone": "raw_phone",
        "raw_address": "raw_address",
        "raw_member_id": "raw_member_id",
    }

    registry.register(
        SourceAdapterSpec(
            source_system="clinic",
            field_map=standard_map,
            date_formats=("%Y-%m-%d", "%d/%m/%Y", "%m-%d-%Y"),
            name_is_last_first=False,
        )
    )
    registry.register(
        SourceAdapterSpec(
            source_system="lab",
            field_map=standard_map,
            date_formats=("%d/%m/%Y", "%Y-%m-%d", "%m-%d-%Y"),
            name_is_last_first=True,
        )
    )
    registry.register(
        SourceAdapterSpec(
            source_system="pharmacy",
            field_map=standard_map,
            date_formats=("%m-%d-%Y", "%Y-%m-%d", "%d/%m/%Y"),
            name_is_last_first=False,
        )
    )
    registry.register(
        SourceAdapterSpec(
            source_system="payer",
            field_map=standard_map,
            date_formats=("%Y/%m/%d", "%Y-%m-%d", "%d/%m/%Y"),
            name_is_last_first=False,
        )
    )
    return registry

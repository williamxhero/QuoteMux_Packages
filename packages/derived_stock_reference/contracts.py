"""The bounded SHSE retained-history source contract, without admission authority."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Mapping

FORMAT_VERSION = "markethub-stock-authority-bundle-derived-shse-v1"
PROVIDER = "derived_stock_reference"
CONTRACT_VERSION = "derived-shse-accepted-history-v1"
SELECTION_POLICY = "official_membership_retained_accepted_historical_catalog_dates"
SOURCE_ANCHOR_POLICY = "oldest_selected_owned_identity_observation"
EVIDENCE_LOCATOR_POLICY = "descriptive_only_hash_bound_inputs_and_host_authenticated_parent"
SCOPE = {"exchanges": ["SHSE"], "security_type": "A_SHARE", "lifecycle": ["L", "P", "D"]}
FIELDS = ("market", "code", "name", "industry", "listing_board", "listed_date", "delisted_date", "area", "list_status")
OWNED_FIELDS = tuple(sorted(("market", "code", "name", "list_status", "listing_board", "listed_date", "delisted_date")))
PARENT_INPUT_ID = "122175b6d7c52fd2fd685f48e63d4d6087f29695f9e3f832b762311429fa86db"
PARENT_CONTENT_SHA256 = "9b7480474328068c1931aa90e7cfbd379a227910d1d6e1d907ecdc3e800ccbf1"
SOURCE_REFRESHED_AT = "2026-11-04T04:53:32.837777+00:00"
HISTORICAL_FRESH_THROUGH = "2026-11-03"
MEMBERSHIP_FRESH_THROUGH = "2026-11-09"
OFFICIAL_FILE_SHA256 = "654dc4f3f3d073542eba877f306d9ebff2b601e343a7e9c97eb8d44e91844d00"
OFFICIAL_CONTENT_SHA256 = "f9971634dbe14023da3ab7d8e2537be87548da8ed5434bfb19e81ce1109dbb8d"
BRIDGE_FILE_SHA256 = "b618552f34e3c2985eceefa83cf256a5a0331e89ebbd2c2726672d6d241403d8"
NATIVE_ITEMS_SHA256 = "60ff7b9e9ce9fc0c6826519d4593dd3752194d3891e66457750b6072f513f848"
DOCUMENT_SHA256S = frozenset(("3299233efc4361e152a62f85e10fcd26c6a6920feb4edcee742516fe9bd40e1d",
                             "81da5a556284c6553407b653601d2a9963837deb77cc1e3dd3c764312c7f130d"))
SUPPLIED_SHA256S = DOCUMENT_SHA256S | {OFFICIAL_FILE_SHA256, BRIDGE_FILE_SHA256, NATIVE_ITEMS_SHA256}
CLAIM_IDS = frozenset(("distinct_named_absorber_and_absorbed", "predecessor_listing_2000_07_19",
                       "successor_group_listing_2006_10_26", "bounded_directory_parent_current_group_binding"))


class DerivedStockReferenceError(ValueError):
    """Supplied evidence or source content does not satisfy this exact profile."""


@dataclass(frozen=True)
class HistoricalParentSnapshot:
    """Normalized input only. Construction confers no authentication or acceptance.

    The host must authenticate actual immutable storage in its own transaction.
    Documentary native-export bytes cannot substitute for that host obligation.
    Items contain all nine normalized fields in the original global code order.
    """
    input_id: str
    provider: str
    format_version: str | None
    contract_version: str | None
    content_sha256: str
    candidate_count: int
    source_refreshed_at_utc: str
    fresh_through: str
    items: tuple[Mapping[str, object], ...]


def canonical_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def canonical_sha256(value: object) -> str:
    return sha256(canonical_bytes(value)).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise DerivedStockReferenceError(message)


def json_value(raw: bytes) -> object:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "duplicate JSON key")
            result[key] = value
        return result
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique,
                      parse_constant=lambda value: require(False, "nonfinite JSON number"))

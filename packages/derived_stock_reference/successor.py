"""Pure preparation of a new bounded SHSE source's explicit inputs; no admission."""
from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from hashlib import sha256
import re
from typing import Mapping

from quotemux_packages.exchange_official import ExchangeCaptureError, validate_authority_capture
from quotemux_packages.derived_stock_reference.contracts import (
    BRIDGE_FILE_SHA256, DOCUMENT_SHA256S, HISTORICAL_FRESH_THROUGH,
    HistoricalParentSnapshot, NATIVE_ITEMS_SHA256, OFFICIAL_CONTENT_SHA256,
    OFFICIAL_FILE_SHA256, PROVIDER, SCOPE, SELECTION_POLICY, SOURCE_REFRESHED_AT,
    DerivedStockReferenceError, canonical_bytes, canonical_sha256, json_value, require,
)
from quotemux_packages.derived_stock_reference.source import prepare_stock_authority


_FORMAT = "derived-shse-successor-source-inputs-v1"
_SHANGHAI = timezone(timedelta(hours=8))
_EVENT_KEY = ("SHSE", "600018")


@dataclass(frozen=True)
class CalendarClockEvidence:
    """Caller-supplied, externally reviewed observation, never an auth token.

    The pure constructor checks consistency and derives the required session.
    It cannot authenticate these clocks, receipt hashes, or an HTTP transport.
    The host must independently authenticate all of them before any admission.
    Rows are the complete actual eight-day bounded SHSE/SSE calendar result.
    """

    actual_clock_start_utc: str
    actual_clock_end_utc: str
    calendar_rows: tuple[Mapping[str, object], ...]
    observation_receipt_sha256: str
    independent_readback_sha256: str


def _utc(value: object) -> datetime:
    require(type(value) is str, "original canonical UTC clock text required")
    result = datetime.fromisoformat(value)
    require(result.utcoffset() == timedelta(0) and result.isoformat() == value,
            "original canonical UTC clock text required")
    return result


def _day(value: object) -> date:
    require(type(value) is str, "canonical calendar date text required")
    result = date.fromisoformat(value)
    require(result.isoformat() == value, "canonical calendar date text required")
    return result


def _cutoff(clock: datetime) -> date:
    local = clock.astimezone(_SHANGHAI)
    return local.date() if local.time() >= time(15, 30) else local.date() - timedelta(days=1)


def _calendar(evidence: CalendarClockEvidence):
    require(type(evidence) is CalendarClockEvidence, "explicit calendar/actual-clock evidence required")
    require(all(type(value) is str and re.fullmatch("[0-9a-f]{64}", value)
                for value in (evidence.observation_receipt_sha256, evidence.independent_readback_sha256)),
            "explicit observation and independent-readback hashes required")
    first, last = _utc(evidence.actual_clock_start_utc), _utc(evidence.actual_clock_end_utc)
    require(timedelta(0) <= last - first <= timedelta(seconds=45), "bounded original clock interval required")
    cutoff = _cutoff(first)
    require(_cutoff(last) == cutoff, "calendar cutoff crossed during observation")
    require(type(evidence.calendar_rows) is tuple and 8 <= len(evidence.calendar_rows) <= 16,
            "complete original eight-day calendar rows required")
    groups = {}
    for row in evidence.calendar_rows:
        require(type(row) is dict and set(row) == {"exchange", "trade_date", "is_open"}
                and row["exchange"] in {"SSE", "SHSE"} and type(row["is_open"]) is bool,
                "invalid original calendar row")
        day = _day(row["trade_date"])
        require(cutoff - timedelta(days=7) <= day <= cutoff, "calendar row outside actual cutoff interval")
        aliases = groups.setdefault(day, {})
        require(row["exchange"] not in aliases, "duplicate calendar alias")
        aliases[row["exchange"]] = row["is_open"]
    require(set(groups) == {cutoff - timedelta(days=index) for index in range(8)},
            "missing original calendar day")
    require(all(len(set(aliases.values())) == 1 for aliases in groups.values()), "conflicting calendar aliases")
    basis = []
    required = None
    for index in range(8):
        day = cutoff - timedelta(days=index)
        aliases = groups[day]
        opened = next(iter(aliases.values()))
        basis.append({"trade_date": day.isoformat(), "aliases": sorted(aliases), "is_open": opened})
        if opened:
            required = day
            break
    require(required is not None, "no observed open session in calendar bound")
    payload = {"schema": "derived-shse-calendar-clock-evidence-v1",
        "actual_clock_start_utc": evidence.actual_clock_start_utc,
        "actual_clock_end_utc": evidence.actual_clock_end_utc,
        "calendar_rows": [dict(row) for row in evidence.calendar_rows],
        "observation_receipt_sha256": evidence.observation_receipt_sha256,
        "independent_readback_sha256": evidence.independent_readback_sha256}
    return first, required, {"cutoff_date": cutoff.isoformat(),
        "required_membership_fresh_through": required.isoformat(), "rows": list(reversed(basis))}, payload


def _rows(capture):
    rows = {}
    for partition in capture["partitions"]:
        for page in partition["pages"]:
            if page["purpose"] != "page":
                continue
            raw = base64.b64decode(page["raw_base64"], validate=True)
            for index, row in enumerate(json_value(raw)["result"]):
                key = ("SHSE", row["A_STOCK_CODE"])
                require(key not in rows, "second official lifecycle row/episode requires a new review")
                rows[key] = {"row": row, "page": page,
                    "reference": {"partition_id": partition["partition_id"],
                        "page_no": page["pagination"]["page_no"], "row_index": index,
                        "raw_sha256": page["raw_sha256"]}}
    items = {(item["market"], item["code"]): item for item in capture["items"]}
    require(len(items) == len(capture["items"]) and set(items) == set(rows), "complete raw/item closure required")
    for key, item in items.items():
        require(item["evidence_refs"] == [rows[key]["reference"]], "new official item/raw-page reference mismatch")
    return items, rows


def _rebound_bridge(old_bridge, capture, capture_raw, items, rows):
    old_child = old_bridge["sse_directory_child"]
    item, row = items[_EVENT_KEY], rows[_EVENT_KEY]
    require({key: value for key, value in item.items() if key != "evidence_refs"}
            == {key: value for key, value in old_child["normalized_item_preserved"].items() if key != "evidence_refs"},
            "600018 bounded relation does not authorize a new identity/lifecycle conclusion")
    legal_fields = ("A_STOCK_CODE", "COMPANY_CODE", "FULL_NAME", "COMPANY_ABBR", "SEC_NAME_CN",
                    "SEC_NAME_FULL", "LIST_DATE", "DELIST_DATE", "LIST_BOARD", "STOCK_TYPE")
    require(all(row["row"][field] == old_child["raw_row_preserved"][field] for field in legal_fields),
            "600018 legal-party/date binding changed")
    require(set(old_child) == {"capture", "capture_canonical_sha256", "contract_version", "item_key",
        "normalized_item_preserved", "provider", "raw_page", "raw_page_request", "raw_row_preserved",
        "raw_row_reference", "source_observation_interval"}, "unknown old event capture locator field")
    bridge = json_value(canonical_bytes(old_bridge))
    page = row["page"]
    capture_hash = sha256(capture_raw).hexdigest()
    bridge["sse_directory_child"] = {
        "capture": {"bytes": len(capture_raw), "path": "sha256:" + capture_hash, "sha256": capture_hash},
        "capture_canonical_sha256": capture["capture_sha256"],
        "contract_version": capture["contract_version"], "item_key": {"market": "SHSE", "code": "600018"},
        "normalized_item_preserved": item, "provider": capture["provider"],
        "raw_page": {"bytes": page["raw_bytes"], "path": "sha256:" + page["raw_sha256"], "sha256": page["raw_sha256"]},
        "raw_page_request": {key: value for key, value in page.items() if key != "raw_base64"},
        "raw_row_preserved": row["row"], "raw_row_reference": row["reference"],
        "source_observation_interval": {"started_at_utc": capture["capture_started_at_utc"],
            "completed_at_utc": capture["capture_completed_at_utc"]}}
    require(all(bridge[key] == value for key, value in old_bridge.items() if key != "sse_directory_child"),
            "new capture must preserve all old legal facts, anchors and document descriptors")
    require(bridge["same_security"] is bridge["unchanged_issuer"] is None
            and bridge["predecessor_effective_cancellation_date"] is None
            and bridge["predecessor_effective_delisted_date"] is None,
            "bounded event bridge cannot establish continuity or an effective cancellation date")
    return bridge


def prepare_stock_authority_successor(*, supplied_bytes: Mapping[str, bytes],
        parent_snapshot: HistoricalParentSnapshot, next_capture_bytes: bytes,
        calendar_evidence: CalendarClockEvidence, claimed_membership_fresh_through: str) -> dict[str, object]:
    """Prepare hash-bound inputs for later profile construction, without a profile.

    Existing prepare validates the entire old reviewed lineage/documents first.
    The next capture is independently replayed. Calendar freshness is derived
    from explicit observed clocks/rows, never from caller approval or local time.
    Self-consistency cannot authenticate transport/clock declarations or the host
    parent: this function emits neither a successor projection nor an admission.
    """
    try:
        baseline = prepare_stock_authority(supplied_bytes=supplied_bytes, parent_snapshot=parent_snapshot)
        require(type(next_capture_bytes) is bytes and next_capture_bytes, "next complete raw capture bytes required")
        capture = validate_authority_capture(json_value(next_capture_bytes))
        require(capture["scope"] == SCOPE, "complete SHSE A-share L/P/D scope required")
        capture_hash = sha256(next_capture_bytes).hexdigest()
        require(capture_hash != OFFICIAL_FILE_SHA256 and capture["capture_sha256"] != OFFICIAL_CONTENT_SHA256,
                "old capture cannot be promoted to a successor")
        original_capture = json_value(supplied_bytes[OFFICIAL_FILE_SHA256])
        started, completed = _utc(capture["capture_started_at_utc"]), _utc(capture["capture_completed_at_utc"])
        require(started > _utc(original_capture["capture_completed_at_utc"]), "new capture interval must follow old capture")
        clock, required, basis, calendar_payload = _calendar(calendar_evidence)
        require(_day(claimed_membership_fresh_through) == required,
                "claimed membership fresh-through differs from actual calendar requirement")
        session_closed = datetime.combine(required, time(15, 30), tzinfo=_SHANGHAI).astimezone(timezone.utc)
        require(session_closed <= started <= completed <= clock,
                "capture interval is stale, crosses the required session close or exceeds actual observed clock")
        items, rows = _rows(capture)
        previous = {(item["market"], item["code"]): item for item in original_capture["items"]}
        parent = {(item["market"], item["code"]): item for item in parent_snapshot.items}
        require(set(previous) <= set(items), "previous complete official identity set lost members")
        for key, item in items.items():
            historical = parent.get(key)
            require(historical is not None, "new official item is missing from the historical parent")
            require(item["list_status"] == historical["list_status"], "new official lifecycle conflicts with historical parent")
            if item["listed_date"] != historical["listed_date"]:
                require(key == _EVENT_KEY and historical["listed_date"] == "2006-10-26"
                    and item["listed_date"] == "2000-07-19", "second unresolved listed-date episode forbidden")
            if key in previous:
                require(all(item[field] == previous[key][field]
                    for field in ("listed_date", "delisted_date", "list_status")),
                    "new lifecycle/date change requires separate legal review")
            else:
                require(item["delisted_date"] == historical["delisted_date"],
                        "new unresolved termination-date disagreement forbidden")
        old_bridge = json_value(supplied_bytes[BRIDGE_FILE_SHA256])
        bridge = _rebound_bridge(old_bridge, capture, next_capture_bytes, items, rows)
        bridge_bytes, calendar_bytes = canonical_bytes(bridge), canonical_bytes(calendar_payload)
        inputs = dict(supplied_bytes)
        for raw in (next_capture_bytes, bridge_bytes, calendar_bytes):
            inputs[sha256(raw).hexdigest()] = raw
        metadata = {"provider": PROVIDER, "scope": json_value(canonical_bytes(SCOPE)),
            "selection_policy": SELECTION_POLICY, "source_refreshed_at": SOURCE_REFRESHED_AT,
            "fresh_through": HISTORICAL_FRESH_THROUGH, "membership_fresh_through": required.isoformat(),
            "official_item_count": len(items), "calendar_basis": basis,
            "official_source_started_at_utc": capture["capture_started_at_utc"],
            "official_source_refreshed_at_utc": capture["capture_completed_at_utc"]}
        bindings = {"reviewed_baseline_input_id": baseline["input_id"],
            "reviewed_baseline_bundle_sha256": baseline["bundle_sha256"],
            "historical_native_items_sha256": NATIVE_ITEMS_SHA256,
            "old_bridge_file_sha256": BRIDGE_FILE_SHA256,
            "document_sha256s": sorted(DOCUMENT_SHA256S),
            "next_capture_file_sha256": capture_hash, "next_capture_content_sha256": capture["capture_sha256"],
            "rebound_bridge_file_sha256": sha256(bridge_bytes).hexdigest(),
            "rebound_bridge_content_sha256": canonical_sha256(bridge),
            "calendar_clock_evidence_sha256": sha256(calendar_bytes).hexdigest(),
            "supplied_inputs": {digest: {"bytes": len(raw), "sha256": digest}
                for digest, raw in sorted(inputs.items())}}
        body = {"format_version": _FORMAT, "status": "SOURCE_PREPARED_UNADMITTED",
            "profile_metadata": metadata, "input_bindings": bindings, "issuer_event_bridge": bridge,
            "projection_generated": False, "host_parent_authenticated": False,
            "external_clock_or_transport_authenticated": False, "admission_allowed": False,
            "G0": False, "G1": False}
        return body | {"preparation_sha256": canonical_sha256(body), "hash_bound_inputs": inputs}
    except DerivedStockReferenceError:
        raise
    except (ExchangeCaptureError, TypeError, ValueError, KeyError, OverflowError, RecursionError) as exc:
        raise DerivedStockReferenceError("invalid bounded SHSE successor source inputs") from exc

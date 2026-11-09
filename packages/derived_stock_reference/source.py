"""Pure source-owned selection from explicit bytes and normalized history."""
from __future__ import annotations

import base64
from collections import Counter
from datetime import date, datetime
from hashlib import sha256
from typing import Mapping

from quotemux_packages.exchange_official import validate_authority_capture
from quotemux_packages.derived_stock_reference.contracts import (
    BRIDGE_FILE_SHA256, CLAIM_IDS, CONTRACT_VERSION, DOCUMENT_SHA256S,
    EVIDENCE_LOCATOR_POLICY, FIELDS, FORMAT_VERSION, HISTORICAL_FRESH_THROUGH,
    HistoricalParentSnapshot, MEMBERSHIP_FRESH_THROUGH, NATIVE_ITEMS_SHA256,
    OFFICIAL_CONTENT_SHA256, OFFICIAL_FILE_SHA256, OWNED_FIELDS, PARENT_CONTENT_SHA256,
    PARENT_INPUT_ID, PROVIDER, SCOPE, SELECTION_POLICY, SOURCE_ANCHOR_POLICY,
    SOURCE_REFRESHED_AT, SUPPLIED_SHA256S, DerivedStockReferenceError,
    canonical_sha256, json_value, require,
)


def _date(value: object, *, required: bool) -> None:
    require(type(value) is str, "historical date must be canonical text")
    if value == "":
        require(not required, "missing required historical date")
    else:
        require(date.fromisoformat(value).isoformat() == value, "noncanonical historical date")


def _supplied(supplied_bytes: Mapping[str, bytes]) -> dict[str, bytes]:
    require(isinstance(supplied_bytes, Mapping), "explicit hash-bound supplied bytes are required")
    require(set(supplied_bytes) == SUPPLIED_SHA256S, "missing or unknown supplied evidence hash")
    result = {}
    for digest, raw in supplied_bytes.items():
        require(type(digest) is str and type(raw) is bytes and sha256(raw).hexdigest() == digest,
                "substituted supplied evidence bytes/hash mismatch")
        result[digest] = raw
    return result


def _history(snapshot: HistoricalParentSnapshot, native_raw: bytes):
    require(type(snapshot) is HistoricalParentSnapshot, "normalized historical-parent snapshot is required")
    require((snapshot.input_id, snapshot.provider, snapshot.format_version, snapshot.contract_version,
             snapshot.content_sha256, snapshot.candidate_count, snapshot.source_refreshed_at_utc, snapshot.fresh_through)
            == (PARENT_INPUT_ID, "tushare", None, None, PARENT_CONTENT_SHA256, 5922,
                SOURCE_REFRESHED_AT, HISTORICAL_FRESH_THROUGH), "historical-parent profile metadata mismatch")
    require(type(snapshot.candidate_count) is int and type(snapshot.items) is tuple and len(snapshot.items) == 5922,
            "complete normalized historical-parent snapshot is required")
    native_lines = native_raw.splitlines()
    require(len(native_lines) == len(snapshot.items), "incomplete native documentary row vector")
    items, refs, native_items = [], {}, {}
    for number, (item, line) in enumerate(zip(snapshot.items, native_lines, strict=True)):
        require(isinstance(item, Mapping) and set(item) == set(FIELDS)
                and all(type(item[field]) is str for field in FIELDS), "historical item must contain nine normalized text fields")
        value = dict(item)
        require(value["list_status"] in {"L", "P", "D"}, "invalid historical lifecycle")
        _date(value["listed_date"], required=True)
        _date(value["delisted_date"], required=value["list_status"] == "D")
        require((value["list_status"] == "D" and value["listed_date"] <= value["delisted_date"])
                or (value["list_status"] in {"L", "P"} and value["delisted_date"] == ""),
                "historical date/lifecycle mismatch or termination reset")
        native = json_value(line)
        require(type(native) is dict and set(native) == {"input_id", *FIELDS}
                and native["input_id"] == PARENT_INPUT_ID, "native documentary item binding mismatch")
        normalized = {field: (native[field] or "") if field in {"listed_date", "delisted_date"}
                      else native[field] for field in FIELDS}
        require(normalized == value, "historical snapshot differs from pinned documentary item")
        key = value["market"], value["code"]
        require(key not in refs, "duplicate historical identity")
        refs[key] = {"item_key": {"market": key[0], "code": key[1]}, "item_sha256": canonical_sha256(value),
                     "native_row_index": number, "native_row_sha256": sha256(line).hexdigest()}
        native_items[key] = native
        items.append(value)
    require([item["code"] for item in items] == sorted(item["code"] for item in items)
            and len({item["code"] for item in items}) == 5922, "original global code ordering/uniqueness required")
    require(canonical_sha256(items) == snapshot.content_sha256, "complete historical-parent content mismatch")
    identity = {"provider": snapshot.provider, "content_sha256": snapshot.content_sha256,
                "fresh_through": snapshot.fresh_through, "source_refreshed_at_utc": snapshot.source_refreshed_at_utc}
    require(canonical_sha256(identity) == snapshot.input_id, "historical-parent input identity mismatch")
    return {(item["market"], item["code"]): item for item in items}, refs, native_items


def _official(raw: bytes):
    capture = validate_authority_capture(json_value(raw))
    require(capture["capture_sha256"] == OFFICIAL_CONTENT_SHA256 and capture["scope"] == SCOPE,
            "exact original SHSE official child required")
    require(len(capture["items"]) == 2466
            and Counter(item["list_status"] for item in capture["items"]) == {"L": 2318, "D": 148},
            "complete SHSE L/P/D contribution required")
    raw_rows = {}
    for part in capture["partitions"]:
        for page in part["pages"]:
            if page["purpose"] != "page":
                continue
            rows = json_value(base64.b64decode(page["raw_base64"], validate=True))["result"]
            for number, row in enumerate(rows):
                key = "SHSE", row["A_STOCK_CODE"]
                require(key not in raw_rows, "second official lifecycle episode")
                raw_rows[key] = {"raw": row, "reference": {"partition_id": part["partition_id"],
                    "page_no": page["pagination"]["page_no"], "row_index": number, "raw_sha256": page["raw_sha256"]},
                    "row_source_refreshed_at_utc": page["completed_at_utc"]}
    for item in capture["items"]:
        key = item["market"], item["code"]
        require(item["evidence_refs"] == [raw_rows[key]["reference"]], "original official row reference mismatch")
        raw_rows[key]["item_sha256"] = canonical_sha256(item)
    return capture, raw_rows


def _bridge(raw: bytes, supplied: Mapping[str, bytes], snapshot: HistoricalParentSnapshot,
            native_items, official_items, raw_rows):
    bridge = json_value(raw)
    require(bridge["same_security"] is None and bridge["unchanged_issuer"] is None
            and bridge["predecessor_effective_cancellation_date"] is None, "event bridge overclaims continuity or cancellation")
    key = "SHSE", "600018"
    accepted = bridge["accepted_parent_child"]
    metadata = accepted["parent_metadata_preserved"]
    require(accepted["item_preserved"] == native_items[key]
            and metadata["input_id"] == snapshot.input_id and metadata["provider"] == snapshot.provider
            and metadata["content_sha256"] == snapshot.content_sha256
            and metadata["source_refreshed_at"] == snapshot.source_refreshed_at_utc
            and metadata["fresh_through"] == snapshot.fresh_through
            and metadata["candidate_count"] == snapshot.candidate_count, "bounded event historical child mismatch")
    official = bridge["sse_directory_child"]
    require(official["normalized_item_preserved"] == official_items[key]
            and official["raw_row_preserved"] == raw_rows[key]["raw"]
            and official["raw_row_reference"] == raw_rows[key]["reference"], "bounded event official child mismatch")
    require({claim["claim_id"] for claim in bridge["qualified_evidence_claims"]} == CLAIM_IDS,
            "bounded typed event claims mismatch")
    require({source["sha256"] for source in bridge["sources"].values()} == DOCUMENT_SHA256S,
            "unknown bounded event document hash")
    for descriptor in bridge["sources"].values():
        # Path/URL/status text is documentary; only verified supplied bytes resolve a document.
        document = supplied[descriptor["sha256"]]
        require(type(descriptor["bytes"]) is int and len(document) == descriptor["bytes"], "event document byte length mismatch")
    anchors = {anchor["anchor_id"]: anchor for anchor in bridge["anchors"]}
    for anchor in anchors.values():
        require(sha256(anchor["snippet"].encode("utf-8")).hexdigest() == anchor["snippet_utf8_sha256"]
                and anchor["source_sha256"] == bridge["sources"][anchor["source_id"]]["sha256"],
                "event document anchor mismatch")
    require(all(set(claim["anchor_ids"]) <= anchors.keys() for claim in bridge["qualified_evidence_claims"]),
            "event claim anchor missing")
    return bridge


def prepare_stock_authority(*, supplied_bytes: Mapping[str, bytes],
                            parent_snapshot: HistoricalParentSnapshot) -> dict[str, object]:
    """Select the complete bounded source. This does not authenticate or admit it.

    Bytes are resolved only by the explicit fixed hash mapping. Documentary paths
    are never dereferenced. No files, clocks, network, credentials or DB are used.
    """
    try:
        supplied = _supplied(supplied_bytes)
        parent, parent_refs, native_items = _history(parent_snapshot, supplied[NATIVE_ITEMS_SHA256])
        capture, raw_rows = _official(supplied[OFFICIAL_FILE_SHA256])
        official_items = {(item["market"], item["code"]): item for item in capture["items"]}
        bridge = _bridge(supplied[BRIDGE_FILE_SHA256], supplied, parent_snapshot, native_items, official_items, raw_rows)
        children = {
            "accepted_parent": {"provider": "tushare", "format_version": None, "contract_version": None,
                "input_id": PARENT_INPUT_ID, "content_sha256": PARENT_CONTENT_SHA256, "candidate_count": 5922,
                "source_refreshed_at_utc": SOURCE_REFRESHED_AT, "fresh_through": HISTORICAL_FRESH_THROUGH,
                "evidence_kind": "accepted_normalized_immutable_audit_export_not_original_http",
                "source_file": ".scratch/legacy-parent-export-20261110/attempt-01-a9931018/items-native.ndjson"},
            "official_membership": {"provider": capture["provider"], "format_version": capture["format_version"],
                "contract_version": capture["contract_version"],
                "input_id": canonical_sha256({"format_version": "derived-shse-official-child-v1", "content_sha256": capture["capture_sha256"]}),
                "input_id_kind": "new_derived_child_identifier_not_installed_v2_input", "content_sha256": capture["capture_sha256"],
                "file_sha256": OFFICIAL_FILE_SHA256, "source_refreshed_at_utc": capture["capture_completed_at_utc"],
                "source_started_at_utc": capture["capture_started_at_utc"], "fresh_through": MEMBERSHIP_FRESH_THROUGH,
                "evidence_kind": capture["observation_kind"], "source_file": ".scratch/g0-exchange-qualification-shse-163848Z/capture.json"},
            "issuer_event_bridge": {"provider": "official_issuer_event_evidence",
                "input_id": canonical_sha256({"format_version": "derived-shse-event-child-v1", "content_sha256": canonical_sha256(bridge)}),
                "content_sha256": canonical_sha256(bridge), "file_sha256": BRIDGE_FILE_SHA256,
                "source_file": ".scratch/600018-primary-independent-20261110/issuer-event-bridge.json",
                "evidence_kind": "typed_documented_predecessor_successor_relation_not_security_equality",
                "document_sources": bridge["sources"], "claim_ids": sorted(CLAIM_IDS),
                "source_observation_kind": "separate_original_document_retrieval_intervals_not_event_or_parent_observation_time"},
        }

        def source_ref(child_key, key, field, value):
            child = children[child_key]
            reference = {"child_key": child_key, "source_provider": child["provider"], "input_id": child["input_id"],
                "content_sha256": child["content_sha256"], "source_refreshed_at_utc": child["source_refreshed_at_utc"],
                "fresh_through": child["fresh_through"], "field": field, "value": value}
            if child_key == "accepted_parent":
                reference.update(parent_refs[key])
            else:
                reference.update(item_key={"market": key[0], "code": key[1]}, item_sha256=raw_rows[key]["item_sha256"],
                    row_source_refreshed_at_utc=raw_rows[key]["row_source_refreshed_at_utc"], raw_row_reference=raw_rows[key]["reference"])
            return reference

        projected, inequalities = [], []
        for directory in capture["items"]:
            key = directory["market"], directory["code"]
            accepted = parent.get(key)
            require(accepted is not None and accepted["list_status"] == directory["list_status"],
                    "missing historical item or accepted lifecycle disagreement")
            episode = "equal_original_listed_date_and_status"
            if accepted["listed_date"] != directory["listed_date"]:
                require(key == ("SHSE", "600018") and accepted["listed_date"] == "2006-10-26"
                        and directory["listed_date"] == "2000-07-19", "second unresolved episode forbidden")
                episode = "bounded_documented_predecessor_successor_relation_for_retained_history_policy"
            values = {field: directory[field] for field in FIELDS}
            for field in ("listed_date", "delisted_date"):
                values[field] = accepted[field]
            refs = {}
            for field in OWNED_FIELDS:
                child_key = "accepted_parent" if field in {"listed_date", "delisted_date"} else "official_membership"
                refs[field] = [source_ref(child_key, key, field, values[field])]
                if field == "delisted_date" and directory["list_status"] in {"L", "P"}:
                    require(directory[field] == "", "official L/P termination conflicts with retained history")
                    refs[field].append(source_ref("official_membership", key, field, ""))
            raw = raw_rows[key]["raw"]
            row = values | {"owned_fields": list(OWNED_FIELDS), "field_sources": refs, "episode_resolution": episode,
                "original_observations": {"official_LIST_DATE_native": raw["LIST_DATE"],
                    "official_listed_date_normalized": directory["listed_date"], "official_DELIST_DATE_native": raw["DELIST_DATE"],
                    "official_delisted_date_normalized": directory["delisted_date"],
                    "accepted_parent_listed_date": accepted["listed_date"], "accepted_parent_delisted_date": accepted["delisted_date"]}}
            if key == ("SHSE", "600018"):
                row["event_bridge_reference"] = {"child_key": "issuer_event_bridge", "content_sha256": children["issuer_event_bridge"]["content_sha256"],
                    "input_id": children["issuer_event_bridge"]["input_id"], "file_sha256": BRIDGE_FILE_SHA256, "claim_ids": sorted(CLAIM_IDS)}
            row["item_sha256"] = canonical_sha256(row)
            projected.append(row)
            if directory["list_status"] == "D" and directory["delisted_date"] != accepted["delisted_date"]:
                inequalities.append({"market": key[0], "code": key[1], "official_raw_field": "DELIST_DATE",
                    "official_native_value": raw["DELIST_DATE"], "official_normalized_value": directory["delisted_date"],
                    "retained_accepted_catalog_value": accepted["delisted_date"],
                    "directory_minus_parent_calendar_days": (date.fromisoformat(directory["delisted_date"]) - date.fromisoformat(accepted["delisted_date"])).days,
                    "source_refs": [source_ref("official_membership", key, "delisted_date", directory["delisted_date"]),
                                    source_ref("accepted_parent", key, "delisted_date", accepted["delisted_date"])],
                    "legal_event_contradiction_qualified": False})
        require(len(inequalities) == 20, "complete original date inequality ledger required")
        anchor = min(datetime.fromisoformat(ref.get("row_source_refreshed_at_utc", ref["source_refreshed_at_utc"]))
                     for item in projected for field in item["owned_fields"] for ref in item["field_sources"][field]).isoformat()
        require(anchor == SOURCE_REFRESHED_AT, "conservative source anchor mismatch")
        body = {"format_version": FORMAT_VERSION, "provider": PROVIDER, "contract_version": CONTRACT_VERSION,
            "scope": {key: list(value) if type(value) is list else value for key, value in SCOPE.items()},
            "selection_policy": SELECTION_POLICY, "source_refreshed_at": anchor, "source_anchor_policy": SOURCE_ANCHOR_POLICY,
            "evidence_locator_policy": EVIDENCE_LOCATOR_POLICY, "fresh_through": HISTORICAL_FRESH_THROUGH,
            "membership_fresh_through": MEMBERSHIP_FRESH_THROUGH, "children": children, "items": projected,
            "directory_date_inequalities": inequalities}
        content_hash = canonical_sha256(body)
        bundle = body | {"content_sha256": content_hash,
            "input_id": canonical_sha256({"format_version": FORMAT_VERSION, "content_sha256": content_hash})}
        bundle["bundle_sha256"] = canonical_sha256(bundle)
        return bundle
    except DerivedStockReferenceError:
        raise
    except (TypeError, ValueError, KeyError, OverflowError, RecursionError) as exc:
        raise DerivedStockReferenceError("invalid bounded SHSE source inputs") from exc

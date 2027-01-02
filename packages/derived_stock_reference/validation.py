"""Complete pure replay against the source-owned bounded policy."""
from __future__ import annotations

from typing import Mapping

from quotemux_packages.derived_stock_reference.contracts import (
    DerivedStockReferenceError, FORMAT_VERSION, HistoricalParentSnapshot,
    canonical_bytes, canonical_sha256, json_value, require,
)
from quotemux_packages.derived_stock_reference.source import prepare_stock_authority


def _json_wire(value: object) -> None:
    if type(value) is dict:
        require(all(type(key) is str for key in value), "source object keys must be text")
        for child in value.values():
            _json_wire(child)
    elif type(value) is list:
        for child in value:
            _json_wire(child)
    else:
        require(type(value) in (str, int, float, bool, type(None)), "source must retain JSON wire types")


def _no_approval(value: object) -> None:
    if type(value) is dict:
        for key, child in value.items():
            require(not (type(child) is bool and any(term in key.lower()
                    for term in ("approv", "accepted", "admitted", "ready", "qualified"))),
                    "operational approval Boolean forbidden in canonical source references")
            _no_approval(child)
    elif type(value) is list:
        for child in value:
            _no_approval(child)


def _body(payload):
    return {key: value for key, value in payload.items() if key not in {"content_sha256", "input_id", "bundle_sha256"}}


def _check_hashes(payload) -> None:
    require(payload["content_sha256"] == canonical_sha256(_body(payload)), "source content hash mismatch")
    require(payload["input_id"] == canonical_sha256({"format_version": FORMAT_VERSION,
            "content_sha256": payload["content_sha256"]}), "source input identity mismatch")
    require(payload["bundle_sha256"] == canonical_sha256({key: value for key, value in payload.items()
            if key != "bundle_sha256"}), "source bundle hash mismatch")


def _normalize_locators(payload, expected):
    """Only the explicit documentary locator fields may vary; never resolve them."""
    for key, expected_child in expected["children"].items():
        child = payload["children"][key]
        require(type(child["source_file"]) is str, "documentary source locator must be text")
        child["source_file"] = expected_child["source_file"]
    expected_sources = expected["children"]["issuer_event_bridge"]["document_sources"]
    sources = payload["children"]["issuer_event_bridge"]["document_sources"]
    for key, descriptor in expected_sources.items():
        require(type(sources[key]["path"]) is str, "documentary document locator must be text")
        sources[key]["path"] = descriptor["path"]
    return payload


def replay_stock_authority(payload: object, *, supplied_bytes: Mapping[str, bytes],
                           parent_snapshot: HistoricalParentSnapshot) -> dict[str, object]:
    """Reconstruct all selected facts; no supplied flag can authenticate history.

    This revalidates evidence even on replay. It does not compute current calendar
    requirements, authenticate the supplied snapshot, admit a provider or persist.
    """
    try:
        require(type(payload) is dict, "source payload must be a JSON object")
        _json_wire(payload)
        original = json_value(canonical_bytes(payload))
        expected = prepare_stock_authority(supplied_bytes=supplied_bytes, parent_snapshot=parent_snapshot)
        require(set(original) == set(expected), "unexpected authority/approval flag or missing envelope key")
        _no_approval(original["children"])
        _no_approval(original["items"])
        _check_hashes(original)
        comparable = _normalize_locators(json_value(canonical_bytes(original)), expected)
        require(canonical_bytes(_body(comparable)) == canonical_bytes(_body(expected)),
                "source differs from complete bounded policy replay")
        return original
    except DerivedStockReferenceError:
        raise
    except (TypeError, ValueError, KeyError, OverflowError, RecursionError) as exc:
        raise DerivedStockReferenceError("invalid bounded SHSE source payload") from exc

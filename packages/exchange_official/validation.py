"""Pure semantic replay of original native exchange capture payloads."""

from __future__ import annotations

import base64
import binascii
import json
from datetime import datetime

from quotemux_packages.exchange_official.contracts import (
    CaptureLimits, ExchangeAuthorityCapture, ExchangeCaptureError, HttpResponse,
    PageReceipt, PartitionReceipt, canonical_sha256,
)
from quotemux_packages.exchange_official.source import (
    _Partition, _capture_partition, _combine, _parse_page, _partition_definitions, _scope,
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ExchangeCaptureError("integrity_error", message)


def _json_wire(value: object) -> None:
    if type(value) is dict:
        _require(all(type(key) is str for key in value), "capture JSON object keys must be text")
        for child in value.values():
            _json_wire(child)
    elif type(value) is list:
        for child in value:
            _json_wire(child)
    else:
        _require(type(value) in (str, int, float, bool, type(None)), "capture must use original JSON wire types")


def _timestamp(value: object) -> datetime:
    _require(isinstance(value, str), "capture timestamps must be original UTC text")
    parsed = datetime.fromisoformat(value)
    _require(parsed.utcoffset() is not None and parsed.utcoffset().total_seconds() == 0,
             "capture timestamps must be UTC")
    _require(parsed.isoformat() == value, "capture timestamps must use original canonical ISO UTC text")
    return parsed


class _ReplayAttempt:
    """Supply original receipts to the same native partition capture algorithm."""

    def __init__(self, limits: CaptureLimits, partitions: list[dict[str, object]],
                 definitions: list[_Partition], started: datetime, completed: datetime) -> None:
        self.limits = limits
        self.receipts: list[PageReceipt] = []
        self.byte_count = 0
        self.pages: dict[str, list[object]] = {}
        self.positions: dict[str, int] = {}
        self.started = started
        self.completed = completed
        self.last_started: datetime | None = None
        self.last_completed = started
        for definition, native in zip(definitions, partitions, strict=True):
            _require(isinstance(native, dict) and isinstance(native.get("pages"), list),
                     "partition must contain its original page receipts")
            self.pages[definition.key] = native["pages"]
            self.positions[definition.key] = 0

    def fetch(self, definition: _Partition, page: int, purpose: str = "page"):
        position = self.positions[definition.key]
        pages = self.pages[definition.key]
        _require(position < len(pages), f"missing original page receipt: {definition.key}:{page}:{purpose}")
        native = pages[position]
        _require(isinstance(native, dict), "page receipt must be an object")
        _require(len(self.receipts) < self.limits.max_total_pages, "total page limit exceeded")
        encoded = native.get("raw_base64")
        _require(isinstance(encoded, str) and len(encoded) <= 4 * ((self.limits.max_response_bytes + 2) // 3),
                 "original bounded raw_base64 body is required")
        body = base64.b64decode(encoded, validate=True)
        self.byte_count += len(body)
        _require(len(body) <= self.limits.max_response_bytes
                 and self.byte_count <= self.limits.max_total_response_bytes, "capture byte limit exceeded")
        started = _timestamp(native.get("started_at_utc"))
        completed = _timestamp(native.get("completed_at_utc"))
        _require(self.last_completed <= started <= completed <= self.completed,
                 "page observation timestamps contradict bounded sequential capture")
        _require((completed - started).total_seconds() <= self.limits.request_timeout,
                 "page observation exceeds original request timeout")
        if self.last_started is not None:
            _require((started - self.last_started).total_seconds() >= self.limits.min_request_interval_seconds,
                     "request starts contradict original minimum interval")
        headers = native.get("response_headers")
        _require(isinstance(headers, list) and all(isinstance(pair, list) and len(pair) == 2
                 and all(isinstance(value, str) for value in pair) for pair in headers),
                 "original response headers must be text pairs")
        _require(type(native.get("http_status")) is int and native["http_status"] == 200,
                 "original HTTP status must be 200")
        parsed = _parse_page(definition, page, body)
        receipt = PageReceipt(definition.key, purpose, definition.request(page, self.limits.requested_page_size),
            native["started_at_utc"], native["completed_at_utc"],
            HttpResponse(200, body, tuple(tuple(pair) for pair in headers)),
            parsed.pagination, parsed.schema_fields, parsed.schema_sha256, parsed.selected_sha256)
        _require(canonical_sha256(native) == canonical_sha256(receipt.to_payload()),
                 f"page receipt differs from original request/raw/schema replay: {definition.key}:{page}:{purpose}")
        self.positions[definition.key] += 1
        self.receipts.append(receipt)
        self.last_started = started
        self.last_completed = completed
        return parsed


def validate_authority_capture(payload: object) -> dict[str, object]:
    """Replay every native page and return an independent canonical capture.

    This verifies internal evidence and semantics; it cannot authenticate a
    caller's transport declaration or independently attest when bytes were
    observed. Original observation times and transport kind are preserved.
    No provider runtime, network, persistence or current clock is used.
    """
    try:
        _require(isinstance(payload, dict), "capture payload must be an object")
        _json_wire(payload)
        original = json.loads(json.dumps(payload, ensure_ascii=False, allow_nan=False))
        unhashed = dict(original)
        supplied_hash = unhashed.pop("capture_sha256", None)
        _require(supplied_hash == canonical_sha256(unhashed), "capture hash differs from original payload")
        _require(original.get("transport_mode") in {"direct_official_https", "caller_supplied_transport"},
                 "capture must retain a recognized original transport declaration")
        scope = original.get("scope")
        _require(isinstance(scope, dict) and isinstance(scope.get("exchanges"), list), "explicit exchange scope is required")
        exchanges = _scope(tuple(scope["exchanges"]))
        limits_payload = original.get("limits")
        _require(isinstance(limits_payload, dict), "original capture limits are required")
        limits = CaptureLimits(**limits_payload)
        limits.validate()
        started = _timestamp(original.get("capture_started_at_utc"))
        completed = _timestamp(original.get("capture_completed_at_utc"))
        _require(0 <= (completed - started).total_seconds() <= limits.total_timeout,
                 "capture observation exceeds original total timeout or runs backwards")
        definitions = _partition_definitions(exchanges)
        native_partitions = original.get("partitions")
        _require(isinstance(native_partitions, list) and len(native_partitions) == len(definitions),
                 "capture must contain the exact exchange/status/board partitions")
        attempt = _ReplayAttempt(limits, native_partitions, definitions, started, completed)
        captured = [_capture_partition(attempt, definition) for definition in definitions]
        for current in captured:
            verified = attempt.fetch(current.definition, 1, "verification")
            current.receipts.append(attempt.receipts[-1])
            _require(verified.selected_sha256 == current.first_page.selected_sha256,
                     f"first page changed during original observation: {current.definition.key}")
        _require(all(attempt.positions[key] == len(pages) for key, pages in attempt.pages.items()),
                 "capture contains extra or duplicate page receipts")
        items, overlaps = _combine(captured, exchanges)
        partitions = tuple(PartitionReceipt(current.definition.key, current.definition.exchange,
            current.definition.status, current.definition.board, len(current.rows) + len(current.rejected_rows),
            tuple(current.receipts), canonical_sha256([item.to_payload() for item in current.rows]),
            tuple(current.rejected_rows)) for current in captured)
        replayed = ExchangeAuthorityCapture(exchanges, original["capture_started_at_utc"],
            original["capture_completed_at_utc"], partitions, items, overlaps, limits=limits,
            transport_mode=original.get("transport_mode")).to_payload()
        _require(canonical_sha256(replayed) == canonical_sha256(original),
                 "capture differs from canonical semantic replay")
        return replayed
    except ExchangeCaptureError:
        raise
    except (TypeError, ValueError, KeyError, OverflowError, binascii.Error, RecursionError) as exc:
        raise ExchangeCaptureError("integrity_error", "invalid native capture payload") from exc

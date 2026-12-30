"""Offline verification of a retained, direct exchange lifecycle capture."""

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
import json
from pathlib import Path
import re

from quotemux_packages.exchange_official.contracts import (
    CAPTURE_FORMAT, CONTRACT_VERSION, CaptureLimits, ExchangeAuthorityCapture, ExchangeCaptureError, HttpResponse,
    PageReceipt, canonical_sha256,
)
from quotemux_packages.exchange_official.source import (
    _Page, _Partition, _collect_partitions, _json_object, _normalize_partitions, _parse_page, _scope,
)


_SHA256 = re.compile(r"[a-f0-9]{64}")
_RAW_PATH = re.compile(r"raw/[0-9]{4}\.raw")
_MAX_MANIFEST_BYTES = 128 * 1024 * 1024
PACKAGE_VERSION = "0.1.0"


@dataclass(frozen=True)
class StockCatalogAuthorityReplayRequest:
    manifest_path: Path
    evidence_root: Path
    capture_sha256: str
    package_version: str
    contract_version: str
    exchanges: tuple[str, ...]


def replay_stock_catalog_authority(
    manifest_path: Path,
    evidence_root: Path,
    capture_sha256: str,
    package_version: str,
    contract_version: str,
    exchanges: tuple[str, ...],
) -> ExchangeAuthorityCapture:
    """Replay retained evidence after checking the consumer's pinned binding."""
    request = StockCatalogAuthorityReplayRequest(
        manifest_path, evidence_root, capture_sha256, package_version, contract_version, exchanges,
    )
    if request.package_version != PACKAGE_VERSION:
        raise ExchangeCaptureError("contract_error", "package version does not match this replay handler")
    if request.contract_version != CONTRACT_VERSION:
        raise ExchangeCaptureError("contract_error", "contract version does not match this replay handler")
    if not isinstance(request.evidence_root, Path) or not isinstance(request.manifest_path, Path):
        raise ExchangeCaptureError("contract_error", "evidence root and manifest path must be pathlib.Path values")
    try:
        if request.evidence_root.is_symlink() or request.manifest_path.is_symlink():
            raise ExchangeCaptureError("replay_error", "evidence root and manifest must not be symlinks")
        root = request.evidence_root.resolve(strict=True)
        manifest = request.manifest_path.resolve(strict=True)
        if not root.is_dir() or not manifest.is_file() or manifest.parent != root:
            raise ExchangeCaptureError("replay_error", "manifest must be a file directly under the pinned evidence root")
        payload = json.loads(_raw_bytes(manifest, _MAX_MANIFEST_BYTES), object_pairs_hook=_json_object)
        if payload.get("provider") != "exchange_official" or payload.get("contract_version") != request.contract_version:
            raise ExchangeCaptureError("replay_error", "capture provider or contract identity differs")
        if payload.get("format_version") != CAPTURE_FORMAT:
            raise ExchangeCaptureError("replay_error", "capture format identity differs")
        scope = payload.get("scope")
        if not isinstance(scope, dict) or tuple(scope.get("exchanges", ())) != request.exchanges:
            raise ExchangeCaptureError("replay_error", "capture exchange scope differs from the pinned request")
        if scope.get("security_type") != "A_SHARE" or scope.get("lifecycle") != ["L", "P", "D"]:
            raise ExchangeCaptureError("replay_error", "capture security or lifecycle scope is unsupported")
        for partition in payload.get("partitions", ()):
            for page in partition.get("pages", ()):
                raw_path = root / page["raw_file"]
                if raw_path.is_symlink():
                    raise ExchangeCaptureError("replay_error", "retained raw evidence must not be redirected by symlinks")
    except ExchangeCaptureError:
        raise
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ExchangeCaptureError("replay_error", "cannot validate pinned evidence identity") from exc
    return replay_stock_authority(manifest, expected_capture_sha256=request.capture_sha256)


def _raw_bytes(file: Path, maximum: int) -> bytes:
    with file.open("rb") as stream:
        raw = stream.read(maximum + 1)
    if len(raw) > maximum:
        raise ExchangeCaptureError("limit_error", f"retained artifact exceeds byte limit: {file.name}")
    return raw


def _utc_datetime(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.utcoffset() != timedelta(0):
        raise ExchangeCaptureError("replay_error", "retained timestamp is not UTC")
    return parsed


class _ReplayPages:
    def __init__(
        self, root: Path, limits: CaptureLimits, pages: dict[str, dict],
        started: datetime, completed: datetime,
    ) -> None:
        self.root = root
        self.limits = limits
        self.pages = pages
        self.started = started
        self.completed = completed
        self.receipts: list[PageReceipt] = []
        self.byte_count = 0

    def fetch(self, partition: _Partition, page: int, purpose: str = "page") -> _Page:
        name = f"raw/{len(self.receipts) + 1:04d}.raw"
        observed = self.pages.pop(name, None)
        if observed is None:
            raise ExchangeCaptureError("replay_error", f"missing ordered exchange response: {name}")

        started = _utc_datetime(observed["started_at_utc"])
        completed = _utc_datetime(observed["completed_at_utc"])
        if not self.started <= started <= completed <= self.completed:
            raise ExchangeCaptureError("replay_error", f"response lies outside the capture interval: {name}")
        if (completed - started).total_seconds() > self.limits.request_timeout:
            raise ExchangeCaptureError("timeout_error", f"retained response exceeds its request deadline: {name}")
        if self.receipts:
            previous = self.receipts[-1]
            interval = (started - _utc_datetime(previous.started_at_utc)).total_seconds()
            if interval < self.limits.min_request_interval_seconds or started < _utc_datetime(previous.completed_at_utc):
                raise ExchangeCaptureError("replay_error", f"retained request violates serial timing: {name}")

        unresolved_file = self.root / name
        if unresolved_file.is_symlink() or (self.root / "raw").is_symlink():
            raise ExchangeCaptureError("replay_error", f"raw evidence path is redirected: {name}")
        file = unresolved_file.resolve(strict=True)
        if not file.is_relative_to(self.root):
            raise ExchangeCaptureError("replay_error", f"raw path escapes the capture directory: {name}")
        remaining_bytes = min(
            self.limits.max_response_bytes, self.limits.max_total_response_bytes - self.byte_count,
        )
        raw = _raw_bytes(file, remaining_bytes)
        self.byte_count += len(raw)
        parsed = _parse_page(partition, page, raw)
        request = partition.request(page, self.limits.requested_page_size)
        response = HttpResponse(200, raw, tuple(tuple(pair) for pair in observed["response_headers"]))
        receipt = PageReceipt(partition.key, purpose, request, observed["started_at_utc"],
                              observed["completed_at_utc"], response)
        receipt = replace(
            receipt, pagination=parsed.pagination, schema_fields=parsed.schema_fields,
            schema_sha256=parsed.schema_sha256, selected_page_sha256=parsed.selected_sha256,
        )
        reconstructed = receipt.to_payload()
        reconstructed.pop("raw_base64")
        reconstructed["raw_file"] = name
        if canonical_sha256(observed) != canonical_sha256(reconstructed):
            raise ExchangeCaptureError("replay_error", f"raw response or page metadata differs: {name}")
        self.receipts.append(receipt)
        return parsed


def _pages(partitions: list[dict], limits: CaptureLimits) -> dict[str, dict]:
    pages = {}
    for partition in partitions:
        for page in partition["pages"]:
            name = page["raw_file"]
            if _RAW_PATH.fullmatch(name) is None or name in pages:
                raise ExchangeCaptureError("replay_error", "invalid or repeated raw response path")
            pages[name] = page
            if len(pages) > limits.max_total_pages:
                raise ExchangeCaptureError("limit_error", "retained manifest exceeds the page budget")
    return pages


def replay_stock_authority(
    manifest_path: Path, *, expected_capture_sha256: str,
) -> ExchangeAuthorityCapture:
    """Rebuild the scoped observation from the original pages and a pinned capture hash.

    This does not acquire data or attest a trading-day cutoff. The caller must
    obtain the expected hash from its trusted capture receipt and establish the
    source's applicability independently before admitting a catalog.
    """
    if not isinstance(manifest_path, Path):
        raise ExchangeCaptureError("contract_error", "manifest_path must be a pathlib.Path")
    if not isinstance(expected_capture_sha256, str) or _SHA256.fullmatch(expected_capture_sha256) is None:
        raise ExchangeCaptureError("contract_error", "expected capture hash must be lowercase SHA-256")
    try:
        manifest = json.loads(_raw_bytes(manifest_path, _MAX_MANIFEST_BYTES), object_pairs_hook=_json_object)
        if manifest.pop("manifest_sha256") != canonical_sha256(manifest):
            raise ExchangeCaptureError("replay_error", "retained disk manifest digest differs")
        if manifest["capture_sha256"] != expected_capture_sha256:
            raise ExchangeCaptureError("replay_error", "retained capture does not match the pinned hash")
        if (
            manifest.pop("result") != "complete_scoped_native_observation"
            or manifest["transport_mode"] != "direct_official_https"
        ):
            raise ExchangeCaptureError("replay_error", "a complete direct exchange observation is required")
        exchanges = _scope(tuple(manifest["scope"]["exchanges"]))
        limits = CaptureLimits(**manifest["limits"])
        limits.validate()
        started = _utc_datetime(manifest["capture_started_at_utc"])
        completed = _utc_datetime(manifest["capture_completed_at_utc"])
        if not 0 <= (completed - started).total_seconds() <= limits.total_timeout:
            raise ExchangeCaptureError("replay_error", "retained capture interval exceeds its budget")

        root = manifest_path.resolve(strict=True).parent
        source = _ReplayPages(root, limits, _pages(manifest["partitions"], limits), started, completed)
        captured = _collect_partitions(source, exchanges)
        if source.pages:
            raise ExchangeCaptureError("replay_error", "manifest contains additional unconsumed pages")
        partitions, items, overlaps = _normalize_partitions(captured, exchanges)
        result = ExchangeAuthorityCapture(
            exchanges, manifest["capture_started_at_utc"], manifest["capture_completed_at_utc"],
            partitions, items, overlaps, str(root), limits, "direct_official_https",
        )
        reconstructed = result.to_payload()
        if reconstructed["capture_sha256"] != expected_capture_sha256:
            raise ExchangeCaptureError("replay_error", "replayed observation differs from the pinned capture")
        for recorded, rebuilt in zip(manifest["partitions"], reconstructed["partitions"], strict=True):
            for recorded_page, rebuilt_page in zip(recorded["pages"], rebuilt["pages"], strict=True):
                rebuilt_page.pop("raw_base64")
                rebuilt_page["raw_file"] = recorded_page["raw_file"]
        if canonical_sha256(reconstructed) != canonical_sha256(manifest):
            raise ExchangeCaptureError("replay_error", "manifest metadata or normalized items differ from replay")
        return result
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ExchangeCaptureError("replay_error", "cannot read retained exchange capture") from exc

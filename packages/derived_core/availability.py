"""Read-only, per-key provider availability diagnostics.

This module deliberately reports observations and never writes provider caches or
promotes an empty response to a market-data fact.  It is a small derived-source
utility so callers can compare providers without adding hidden logic to
QuoteMux core.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

_SH = re.compile(r"^(?:600|601|603|605|688)[0-9]{3}$")
_SZ = re.compile(r"^(?:000|001|002|003|300|301|302)[0-9]{3}$")


@dataclass(frozen=True)
class AvailabilityRequest:
    code: str
    trade_date: str


@dataclass(frozen=True)
class AvailabilityRecord:
    provider: str
    code: str
    trade_date: str
    status: str
    row_count: int
    source: str
    source_version: str
    error: str = ""


@dataclass(frozen=True)
class ManifestReport:
    status: str
    path: str
    sha256: str
    error: str = ""


@dataclass(frozen=True)
class AvailabilityReport:
    provider: str
    records: tuple[AvailabilityRecord, ...]
    summary: dict[str, int]
    manifest: ManifestReport | None


def build_availability_report(
    provider: str,
    requests: Iterable[AvailabilityRequest],
    fetch: Callable[[str, str], Iterable[Any]],
    *,
    source: str = "",
    source_version: str = "",
    manifest_path: str | Path | None = None,
    expected_manifest_sha256: str = "",
) -> AvailabilityReport:
    """Fetch exact keys through a caller-supplied read-only function.

    Empty rows become ``missing``.  Transport or shape exceptions become
    ``error`` with the message preserved.  Duplicate and out-of-scope inputs
    are represented as records and are never sent to ``fetch``.
    """
    if not provider.strip():
        raise ValueError("provider must not be empty")
    request_list = tuple(requests)
    seen: set[tuple[str, str]] = set()
    records: list[AvailabilityRecord] = []
    for request in request_list:
        try:
            code = _normalise_code(request.code)
            trade_date = _normalise_date(request.trade_date)
        except ValueError as exc:
            records.append(
                AvailabilityRecord(
                    provider,
                    str(request.code),
                    str(request.trade_date),
                    "out_of_scope",
                    0,
                    source,
                    source_version,
                    str(exc),
                )
            )
            continue
        key = (code, trade_date)
        if key in seen:
            records.append(
                AvailabilityRecord(
                    provider,
                    code,
                    trade_date,
                    "duplicate",
                    0,
                    source,
                    source_version,
                    "duplicate request key",
                )
            )
            continue
        seen.add(key)
        rows = ()
        try:
            rows = tuple(fetch(code, trade_date))
            if rows:
                _validate_daily_response(rows, code, trade_date)
            status = "hit" if rows else "missing"
            error = ""
        except Exception as exc:  # provider boundaries must be reported per key
            status = "error"
            error = f"{type(exc).__name__}: {exc}"
        records.append(
            AvailabilityRecord(
                provider, code, trade_date, status, len(rows), source, source_version, error
            )
        )
    counts = Counter(record.status for record in records)
    return AvailabilityReport(
        provider,
        tuple(records),
        dict(sorted(counts.items())),
        _check_manifest(manifest_path, expected_manifest_sha256),
    )


def _validate_daily_response(rows: tuple[Any, ...], code: str, day: str) -> None:
    if len(rows) != 1:
        raise ValueError("multiple rows for one daily key")
    row = rows[0]
    get = row.get if isinstance(row, Mapping) else lambda k, default: getattr(row, k, default)
    if _normalise_code(get("code", None)) != code:
        raise ValueError("response stock code mismatch")
    missing = object()
    dates = [get(k, missing) for k in ("trade_time", "trade_date", "date")]
    dates = [value for value in dates if value is not missing]
    if not dates or any(_normalise_date(value) != day for value in dates):
        raise ValueError("response trade date mismatch")
    if get("freq", "1d") != "1d":
        raise ValueError("expected daily frequency")
    venues = {"SH", "SHSE", "SSE", "XSHG"} if _SH.fullmatch(code) else {"SZ", "SZSE", "XSHE"}
    for field in ("market", "exchange"):
        venue = get(field, missing)
        if venue is not missing and str(venue).strip().upper() not in venues:
            raise ValueError("response market mismatch")
    values: dict[str, float] = {}
    for field in ("open", "high", "low", "close", "pre_close", "volume", "amount"):
        value = get(field, missing)
        if value is missing or value is None or isinstance(value, bool):
            raise ValueError(f"response missing daily field: {field}")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"response daily field is not numeric: {field}") from exc
        if not math.isfinite(number):
            raise ValueError(f"response daily field is not finite: {field}")
        values[field] = number
    if values["volume"] < 0 or values["amount"] < 0:
        raise ValueError("response volume and amount must be non-negative")
    if any(values[field] < 0 for field in ("open", "high", "low", "close", "pre_close")):
        raise ValueError("response prices must be non-negative")
    zero_trade = values["volume"] == 0 and values["amount"] == 0
    if zero_trade:
        if values["open"] != values["high"] or values["high"] != values["low"]:
            raise ValueError("zero-trade response has non-zero OHLC")
        if values["open"] != 0 or values["close"] not in {0, values["pre_close"]}:
            raise ValueError("zero-trade response has invalid close")
        return
    if values["high"] < values["low"]:
        raise ValueError("response high is below low")
    if not values["low"] <= values["open"] <= values["high"]:
        raise ValueError("response open is outside daily range")
    if not values["low"] <= values["close"] <= values["high"]:
        raise ValueError("response close is outside daily range")


def _normalise_code(value: object) -> str:
    text = str(value).strip().upper()
    parts = text.split(".")
    declared: str | None = None
    if len(parts) == 1:
        code = parts[0]
    elif len(parts) == 2 and parts[0] in {"SHSE", "SZSE"} and parts[1].isdigit():
        declared, code = parts
    elif len(parts) == 2 and parts[1] in {"SH", "SZ", "SHSE", "SZSE"} and parts[0].isdigit():
        declared, code = parts[1], parts[0]
    else:
        code = ""
    if declared in {"SHSE", "SH"}:
        declared = "SH"
    elif declared in {"SZSE", "SZ"}:
        declared = "SZ"
    expected = "SH" if _SH.fullmatch(code) else "SZ" if _SZ.fullmatch(code) else None
    if expected is None or (declared is not None and declared != expected):
        raise ValueError(f"out-of-scope stock code: {value!r}")
    return code


def _normalise_date(value: object) -> str:
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    text = str(value).strip()
    for fmt in ("%Y-%m-%d", "%Y%m%d"):
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            pass
    raise ValueError(f"invalid trade date: {value!r}")


def _check_manifest(path: str | Path | None, expected_sha256: str) -> ManifestReport | None:
    if path is None:
        return None
    manifest_path = Path(path)
    path_text = str(manifest_path)
    if manifest_path.is_symlink():
        return ManifestReport("invalid", path_text, "", "manifest file must not be a symlink")
    if not manifest_path.is_file():
        return ManifestReport("missing", path_text, "", "manifest file does not exist")
    try:
        raw = manifest_path.read_bytes()
    except OSError as exc:
        return ManifestReport("invalid", path_text, "", f"manifest read failed: {exc}")
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 and digest != expected_sha256.lower():
        return ManifestReport("mismatch", path_text, digest, "manifest SHA-256 mismatch")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return ManifestReport("invalid", path_text, digest, f"manifest is not valid JSON: {exc}")
    if not isinstance(payload, dict):
        return ManifestReport("invalid", path_text, digest, "manifest must be a JSON object")
    return ManifestReport("present", path_text, digest)

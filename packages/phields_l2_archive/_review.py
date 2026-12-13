"""Produce a non-authorizing receipt, without exporting security-level facts."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

_DAY = "2026-11-19"
_REVISION = "8f33c86921cffdff7b83255125709acc99908935"
_SCOPE = "f46a35f56e840f2855a544fe9bd02db28215c5d7de6f4d190dbacf351f865cf3"
_REFERENCE = "fbe5b19faf0ea5de91fb1ea118a36ab4ad1d0b1bfb6c6fa8f5ac835e3c3ae266"
_FIELDS = ("main_inflow", "main_outflow", "net_inflow", "active_buy_amount")
_MAX_BYTES = 64 * 1024 * 1024


def _market(symbol: str) -> str:
    if re.fullmatch(r"(?:60|68)[0-9]{4}\.SH", symbol):
        return "SHSE"
    if re.fullmatch(r"(?:00|30)[0-9]{4}\.SZ", symbol):
        return "SZSE"
    raise ValueError("unexpected stock symbol or venue")


def _markets(symbols: Iterable[str]) -> dict[str, str]:
    mapping = {}
    for symbol in symbols:
        code = symbol[:6]
        if code in mapping:
            raise ValueError("duplicate code")
        mapping[code] = _market(symbol)
    data = json.dumps(sorted(mapping.items()), separators=(",", ":")).encode("ascii")
    if len(mapping) != 5216 or hashlib.sha256(data).hexdigest() != _SCOPE:
        raise ValueError("stock universe differs from the approved-day target")
    return mapping


def _cents(text: str, field: str) -> int:
    if not re.fullmatch(r"-?[0-9]{1,18}(?:\.[0-9]{1,2}0*)?", text):
        raise ValueError(f"{field} requires exact yuan to cents")
    whole, _, fraction = text.removeprefix("-").partition(".")
    value = int(whole) * 100 + int(fraction[:2].ljust(2, "0"))
    if text.startswith("-"):
        if field != "net_inflow" and value:
            raise ValueError(f"{field} must be nonnegative")
        return -value
    return value


def _delivery(path: Path) -> tuple[dict[str, tuple[int, ...]], str]:
    with path.open("rb") as stream:
        raw = stream.read(_MAX_BYTES + 1)
    if len(raw) > _MAX_BYTES:
        raise ValueError("delivery exceeds the size limit")
    payload = raw
    if raw.startswith(b"\x1f\x8b"):
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
            payload = stream.read(_MAX_BYTES + 1)
        if len(payload) > _MAX_BYTES:
            raise ValueError("expanded delivery exceeds the size limit")
    rows = csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
    names = rows.fieldnames or []
    if len(names) != 6 or set(names) != {"symbol", "trade_date", *_FIELDS}:
        raise ValueError("expected symbol, trade_date and exactly four money flow columns")
    data = {}
    for row in rows:
        if None in row or None in row.values() or row["trade_date"] != _DAY:
            raise ValueError("malformed row or unexpected date")
        symbol = row["symbol"]
        _market(symbol)
        if symbol in data or len(data) >= 5216:
            raise ValueError("duplicate or excess delivery row")
        data[symbol] = tuple(_cents(row[field], field) for field in _FIELDS)
    if not data:
        raise ValueError("empty delivery")
    return data, hashlib.sha256(raw).hexdigest()


def _differences(actual: tuple[int, ...], expected: tuple[int, ...]) -> list[str]:
    return [key for key, x, y in zip(_FIELDS, actual, expected, strict=True) if x != y]


def review(directory: Path, calendar: Path, delivery: Path | None = None) -> dict:
    """Verify fixed input bytes, independently recompute facts and compare optional CSV."""
    claim = delivery_hash = None
    if delivery is not None:
        claim, delivery_hash = _delivery(delivery)
        _markets(claim)

    from ._tape import CALENDAR_SHA256, FILES, iter_facts

    digest = hashlib.sha256()
    symbols = []
    mismatches = Counter()
    trades = runs = 0
    for code, n, segments, amounts in iter_facts(directory, calendar):
        symbol = code + (".SH" if code.startswith("6") else ".SZ")
        _market(symbol)
        if symbols and code <= symbols[-1][:6]:
            raise ValueError("duplicate or unordered tape code")
        symbols.append(symbol)
        if claim is not None:
            if symbol not in claim:
                raise ValueError("tape and delivery universes differ")
            mismatches.update(_differences(amounts, claim[symbol]))
        trades += n
        runs += segments
        mi, mo, net, active = amounts
        digest.update(f"{_DAY},{symbol},{mi},{mo},{net},{active}\n".encode("ascii"))
    markets = _markets(symbols)
    if (trades, runs) != (118340644, 66041834) or digest.hexdigest() != _REFERENCE:
        raise ValueError("replay differs from the frozen independent reference")
    return {
        "format": "phields-l2-offline-comparison-v1",
        "algorithm": "adjacent-active-order-board-thresholds-v1",
        "source": "phields/a-share-l2-trades",
        "revision": _REVISION,
        "trade_date": _DAY,
        "files_sha256": dict(FILES),
        "calendar_sha256": CALENDAR_SHA256,
        "stock_universe_sha256": _SCOPE,
        "market_counts": dict(Counter(markets.values())),
        "trades": trades,
        "runs": runs,
        "calculation_sha256": digest.hexdigest(),
        "delivery_sha256": delivery_hash,
        "mismatches": None if claim is None else {k: mismatches[k] for k in _FIELDS},
        "source_approval": False,
        "production_admission": False,
    }

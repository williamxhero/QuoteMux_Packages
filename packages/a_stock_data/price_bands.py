"""Price limits observed in exact-date TongDaXin post-close archives."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime
from hashlib import sha256
from io import BytesIO
import math
from struct import unpack_from
from typing import Literal, TypedDict
from zipfile import ZipFile

from .source import _cached_package, _is_public_a_share, _market_records, _normalize_date, normalize_stock_code


_NO_LIMIT = {
    "sh": (999999.9, 0.0001),
    "sz": (999999999.9999, 0.01),
    "bj": (99999.99, 0.0),
}


class TdxPriceBand(TypedDict):
    market: str
    code: str
    trade_date: str
    band_status: Literal["limited", "no_limit"]
    limit_up: float | None
    limit_down: float | None


class TdxPriceBandObservation(TdxPriceBand):
    source_evidence_sha256: str


def _parse_price_band(block: bytes, market: str, code: str, day: str) -> TdxPriceBand:
    previous, opening, high, low, close = unpack_from("<5d", block, 4)
    volume = unpack_from("<Q", block, 56)[0]
    amount = unpack_from("<d", block, 72)[0]
    upper, lower = unpack_from("<2d", block, 354)
    if not all(math.isfinite(value) for value in (previous, opening, high, low, close, amount, upper, lower)):
        raise RuntimeError(f"TDX price-band record has a non-finite value: {day} {market}:{code}")
    traded = (
        previous > 0 and volume > 0 and amount > 0
        and 0 < low <= min(opening, close) <= max(opening, close) <= high
    )
    no_trade = previous > 0 and opening == high == low == volume == amount == 0 and close in (0, previous)
    if traded and (upper, lower) == _NO_LIMIT[market]:
        return {
            "market": market, "code": code, "trade_date": day, "band_status": "no_limit",
            "limit_up": None, "limit_down": None,
        }
    if (
        not (traded or no_trade)
        or not 0 < lower <= previous < upper < _NO_LIMIT[market][0]
        or any(not math.isclose(value * 100, round(value * 100), rel_tol=0, abs_tol=1e-6)
               for value in (upper, lower))
        or (traded and not lower <= low <= high <= upper)
    ):
        raise RuntimeError(f"Unrecognized TDX price-band record: {day} {market}:{code}")
    return {
        "market": market, "code": code, "trade_date": day, "band_status": "limited",
        "limit_up": upper, "limit_down": lower,
    }


def _requested_markets(markets_by_code: Mapping[str, str]) -> dict[str, set[str]]:
    if not markets_by_code:
        raise ValueError("TDX price-band snapshots require an explicit A-share membership")
    requested: dict[str, set[str]] = {}
    for raw_code, market in markets_by_code.items():
        code = normalize_stock_code(raw_code)
        if market not in {"sh", "sz"} or not _is_public_a_share(market, code):
            raise ValueError(f"a_stock_data price bands only support ordinary Shanghai/Shenzhen A shares: {raw_code} {market}")
        codes = requested.setdefault(market, set())
        if code in codes:
            raise ValueError(f"Duplicate TDX stock after normalization: {market}:{code}")
        codes.add(code)
    return requested


def get_stock_price_band_snapshot(
    trade_date: str | date | datetime, markets_by_code: Mapping[str, str],
) -> list[TdxPriceBandObservation]:
    """Return decoded bands for every requested A-share in the post-close archive.

    Use a target-date A-share membership with markets sh, sz or bj. The archive
    can include placeholders for future issues and quotes for other products.
    An unrecognized or missing requested row makes the snapshot incomplete.
    Each row carries the SHA-256 of the same source archive used for decoding.
    """
    day = _normalize_date(trade_date)
    requested = _requested_markets(markets_by_code)
    ymd = day.replace("-", "")
    _, content = _cached_package(ymd)
    digest = sha256(content).hexdigest()
    output: list[TdxPriceBandObservation] = []
    with ZipFile(BytesIO(content)) as archive:
        for market, codes in sorted(requested.items()):
            cod_name, quote_name = f"{market}{ymd[2:]}.cod", f"{market}{ymd[2:]}.md1"
            if archive.namelist().count(cod_name) != 1 or archive.namelist().count(quote_name) != 1:
                raise RuntimeError(f"Missing or duplicate TDX market files: {day} {market}")
            found = set()
            records = _market_records(archive.read(cod_name), archive.read(quote_name), market)
            for code, _, block in records:
                if code in codes:
                    output.append({
                        **_parse_price_band(block, market, code, day),
                        "source_evidence_sha256": digest,
                    })
                    found.add(code)
            if missing := codes - found:
                raise RuntimeError(f"Incomplete TDX price-band snapshot: {day} {market} missing={sorted(missing)[:10]}")
    return sorted(output, key=lambda row: (row["market"], row["code"]))

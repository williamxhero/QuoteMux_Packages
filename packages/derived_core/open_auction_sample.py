"""Derive the default opening auction sample from verified local observations."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime, time
from math import isfinite

from pydantic import ValidationError

from platform_models import AuctionItem

from .._stock_rows import AUCTION_CODE_FIELDS, scoped_stock_row_code


OPEN_AUCTION_SAMPLE_SCOPE = "dragon_tiger_first200_observed_v1"
_ROSTER_LIMIT = 200


def _auction_day(value: object) -> str:
    if not isinstance(value, str):
        return ""
    try:
        day = date.fromisoformat(value).isoformat()
    except ValueError:
        return ""
    return day if value in {day, day.replace("-", "")} else ""


def _auction_clock(value: object, day: str) -> str | None:
    if not isinstance(value, str):
        return None
    if not value:
        return ""
    clock_text = value
    try:
        if " " in value or "T" in value:
            stamp = datetime.fromisoformat(value)
            if stamp.date().isoformat() != day:
                return None
            clock = stamp.timetz()
            clock_text = value.rsplit("T" if "T" in value else " ", 1)[-1]
        else:
            clock = time.fromisoformat(value)
    except ValueError:
        return None
    if clock.tzinfo is not None:
        return None
    # The ISO parser validates the time but stores only six fractional digits.
    fraction = clock_text.replace(",", ".").partition(".")[2].rstrip("0")
    seconds = clock.isoformat(timespec="seconds")
    return f"{seconds}.{fraction}" if fraction else seconds


def _eligible_code(row: Mapping[str, object], day: str) -> str:
    if _auction_day(row.get("trade_date")) != day:
        return ""
    return scoped_stock_row_code(row, AUCTION_CODE_FIELDS)


def _observation(row: Mapping[str, object], code: str, day: str) -> AuctionItem | None:
    try:
        item = AuctionItem.model_validate({**row, "code": code, "trade_date": day}, strict=True)
    except ValidationError:
        return None
    return item if all(value is None or isfinite(value) for value in _values(item)) else None


def _values(item: AuctionItem) -> tuple[float | None, float | None, float | None]:
    return item.price, item.volume, item.amount


def get_market_open_auction_sample(
    trade_date: str, dragon_tiger_rows: list[dict[str, object]], auction_rows: list[dict[str, object]],
) -> list[AuctionItem]:
    """Return observed open auctions for the first 200 ordered Dragon Tiger rows."""
    day = _auction_day(trade_date)
    if not day or not isinstance(dragon_tiger_rows, list) or not isinstance(auction_rows, list):
        return []

    observations: dict[str, dict[str, AuctionItem | None]] = {}
    # The roster is ranked by the caller. Repeated reasons consume slots before deduplication.
    for row in dragon_tiger_rows[:_ROSTER_LIMIT]:
        if isinstance(row, Mapping) and (code := _eligible_code(row, day)):
            observations.setdefault(code, {})

    for row in auction_rows:
        if not isinstance(row, Mapping) or row.get("session") != "open":
            continue
        if (code := _eligible_code(row, day)) not in observations:
            continue
        clock = _auction_clock(row.get("auction_time"), day)
        if clock is None:
            continue
        item = _observation(row, code, day)
        events = observations[code]
        first = events.get(clock, item)
        # A contradictory or malformed observation cannot certify the same event.
        if first is None or item is None or _values(first) != _values(item):
            events[clock] = None
        else:
            events[clock] = min(first, item, key=lambda observation: observation.auction_time)

    return [item for events in observations.values() for _, item in sorted(events.items()) if item is not None]

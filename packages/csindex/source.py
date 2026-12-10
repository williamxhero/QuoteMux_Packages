"""Normalize CSI All Share daily bars from the index publisher."""

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import json
from math import isfinite
from time import monotonic

from platform_models import IndexQuoteItem
from quotemux.infra.common import build_time_bounds
from quotemux_packages.exchange_official.contracts import HttpRequest
from quotemux_packages.exchange_official.http import get_response


INDEX_CODE = "000985"
INDEX_ALIASES = {INDEX_CODE, "000985.CSI", "SHSE.000985"}
INDEX_BASE_DATE = date(2004, 12, 31)
SHANGHAI = timezone(timedelta(hours=8))
PERFORMANCE_HOST = "www.csindex.com.cn"
PERFORMANCE_URL = f"https://{PERFORMANCE_HOST}/csindex-home/perf/index-perf"
MAX_RESPONSE_BYTES = 512 * 1024
PAGE_DAYS = 366
DEFAULT_LOOKBACK_DAYS = 400
REQUEST_BUDGET_SECONDS = 30
YUAN_PER_TRADING_VALUE_UNIT = Decimal(100_000_000)


def _read_performance(start: date, end: date, deadline: float) -> list[dict]:
    request = HttpRequest(
        PERFORMANCE_URL,
        (("indexCode", INDEX_CODE), ("startDate", start.strftime("%Y%m%d")), ("endDate", end.strftime("%Y%m%d"))),
        (("Accept", "application/json"),),
    )
    response = get_response(request, connect_timeout=5, request_timeout=15, max_bytes=MAX_RESPONSE_BYTES,
                            deadline_monotonic=deadline, allowed_hosts=frozenset({PERFORMANCE_HOST}))
    if response.status != 200:
        raise RuntimeError(f"CSI performance request returned HTTP {response.status}")
    payload = json.loads(response.body, parse_float=Decimal)
    if (
        not isinstance(payload, dict) or payload.get("success") is not True
        or payload.get("code") != "200" or not isinstance(payload.get("data"), list)
    ):
        raise RuntimeError("CSI performance request did not return a successful result")
    return payload["data"]


def _number(row: dict, name: str) -> Decimal:
    try:
        value = Decimal(str(row[name]))
    except (KeyError, InvalidOperation) as exc:
        raise RuntimeError(f"CSI performance is missing a valid {name}") from exc
    if not value.is_finite() or not isfinite(float(value)):
        raise RuntimeError(f"CSI performance contains a non-finite {name}")
    return value


def _parse_bar(row: dict, start: date, end: date) -> tuple[date, IndexQuoteItem]:
    if not isinstance(row, dict) or row.get("indexCode") != INDEX_CODE:
        raise RuntimeError("CSI performance returned a different index identity")
    raw_day = row.get("tradeDate")
    if not isinstance(raw_day, str) or len(raw_day) != 8 or not raw_day.isascii() or not raw_day.isdigit():
        raise RuntimeError("CSI performance returned an invalid trade date")
    trade_day = date.fromisoformat(raw_day)
    if not start <= trade_day <= end:
        raise RuntimeError(f"CSI performance returned an out-of-window trade date: {trade_day}")
    opening, high, low, close = (_number(row, key) for key in ("open", "high", "low", "close"))
    change, change_pct = (_number(row, key) for key in ("change", "changePct"))
    volume, amount = (_number(row, key) for key in ("tradingVol", "tradingValue"))
    previous = close - change
    amount_yuan = amount * YUAN_PER_TRADING_VALUE_UNIT
    if (
        not 0 < low <= min(opening, close) <= max(opening, close) <= high
        or previous <= 0 or not isfinite(float(previous))
        or volume <= 0 or volume != volume.to_integral_value()
        or amount_yuan <= 0 or not isfinite(float(amount_yuan))
    ):
        raise RuntimeError(f"CSI performance returned invalid OHLCV or amount: {trade_day}")
    return trade_day, IndexQuoteItem(
        index_code=INDEX_CODE, trade_time=trade_day.isoformat(), freq="1d",
        open=float(opening), high=float(high), low=float(low), close=float(close),
        pre_close=float(previous), change=float(change), pct_chg=float(change_pct),
        volume=float(volume), amount=float(amount_yuan),
    )


def get_index_quotes(
    index_codes: list[str], freq: str, trade_date: str, start_date: str, end_date: str, count: int | None,
) -> list[IndexQuoteItem]:
    if freq != "1d" or not any(code.strip().upper() in INDEX_ALIASES for code in index_codes):
        return []
    if count is not None and count < 1:
        raise ValueError("count must be positive")
    lower, upper = build_time_bounds(trade_date, start_date, end_date, "", "", count, False)
    today = datetime.now(SHANGHAI).date()
    end = upper.date() if upper is not None and (trade_date or end_date) else today
    counted_without_start = count is not None and not (trade_date or start_date)
    if lower is not None and lower.date() > end:
        raise ValueError("index quote start date follows end date")
    if counted_without_start:
        start = INDEX_BASE_DATE
    elif lower is not None:
        start = max(lower.date(), INDEX_BASE_DATE)
    elif end < INDEX_BASE_DATE + timedelta(days=DEFAULT_LOOKBACK_DAYS):
        start = INDEX_BASE_DATE
    else:
        start = end - timedelta(days=DEFAULT_LOOKBACK_DAYS)

    bars: dict[date, IndexQuoteItem] = {}
    deadline = monotonic() + REQUEST_BUDGET_SECONDS
    page_end = min(end, today)
    while start <= page_end:
        page_start = page_end - timedelta(days=min(PAGE_DAYS - 1, (page_end - start).days))
        for row in _read_performance(page_start, page_end, deadline):
            trade_day, bar = _parse_bar(row, page_start, page_end)
            if trade_day in bars:
                raise RuntimeError(f"CSI performance returned a duplicate trade date: {trade_day}")
            bars[trade_day] = bar
        if count is not None and len(bars) >= count:
            break
        if page_start == start:
            break
        page_end = page_start - timedelta(days=1)
    if counted_without_start and count is not None and len(bars) < count:
        raise RuntimeError(f"CSI performance returned {len(bars)} of {count} requested daily bars")
    ordered = [bars[trade_day] for trade_day in sorted(bars)]
    return ordered[-count:] if count is not None else ordered

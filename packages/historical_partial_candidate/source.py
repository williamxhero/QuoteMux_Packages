from __future__ import annotations

from datetime import date, datetime
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from platform_models import StockQuoteItem


DAILY_FREQ = "1d"
_ROOT_ENV = "QUOTEMUX_HISTORICAL_PARTIAL_DAILY_CANDIDATE_ROOT"


class HistoricalPartialCandidateUnavailable(RuntimeError):
    """Raised when an explicit partial candidate archive is invalid or absent."""


def _roots() -> list[Path]:
    value = os.getenv(_ROOT_ENV, "").strip()
    if not value:
        return []
    roots = [Path(item).expanduser() for item in value.split(os.pathsep) if item.strip()]
    if any(not root.is_absolute() for root in roots):
        raise HistoricalPartialCandidateUnavailable(f"{_ROOT_ENV} requires absolute paths")
    return roots


def _date_text(value: object) -> str:
    if value is None or str(value).strip() == "":
        return ""
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    text = str(value).strip()
    if len(text) == 8 and text.isdigit():
        try:
            return datetime.strptime(text, "%Y%m%d").date().isoformat()
        except ValueError as exc:
            raise HistoricalPartialCandidateUnavailable(f"invalid trade date {value!r}") from exc
    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        try:
            return datetime.strptime(text, "%Y-%m-%d").date().isoformat()
        except ValueError as exc:
            raise HistoricalPartialCandidateUnavailable(f"invalid trade date {value!r}") from exc
    raise HistoricalPartialCandidateUnavailable(f"trade date must be YYYY-MM-DD or YYYYMMDD: {value!r}")


def _market_code(raw: dict[str, Any]) -> tuple[str, str]:
    market = str(raw.get("market", "")).strip().upper()
    if market in {"SH", "SHSE"}:
        market = "SHSE"
    elif market in {"SZ", "SZSE"}:
        market = "SZSE"
    else:
        raise HistoricalPartialCandidateUnavailable("partial candidate row must use SHSE or SZSE")
    code = str(raw.get("code", "")).strip()
    if len(code) != 6 or not code.isdigit():
        raise HistoricalPartialCandidateUnavailable(f"invalid candidate stock code {code!r}")
    if market == "SHSE" and not code.startswith(("60", "68")):
        raise HistoricalPartialCandidateUnavailable(f"out-of-scope SHSE candidate {code}")
    if market == "SZSE" and not code.startswith(("00", "30")):
        raise HistoricalPartialCandidateUnavailable(f"out-of-scope SZSE candidate {code}")
    return market, code


def _number(raw: Any, field: str) -> float | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool):
        raise HistoricalPartialCandidateUnavailable(f"candidate {field} cannot be boolean")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise HistoricalPartialCandidateUnavailable(f"candidate {field} is not numeric") from exc
    if not math.isfinite(value) or value < 0:
        raise HistoricalPartialCandidateUnavailable(f"candidate {field} must be finite and non-negative")
    return value


def _archive_rows(root: Path) -> list[dict[str, Any]]:
    paths = sorted(root.rglob("rows.json")) if root.is_dir() else []
    if not paths:
        raise HistoricalPartialCandidateUnavailable(f"partial candidate rows.json not found under {root}")
    result: list[dict[str, Any]] = []
    for path in paths:
        manifest_path = path.with_name("manifest.json")
        if path.is_symlink() or not path.is_file():
            raise HistoricalPartialCandidateUnavailable(f"candidate rows file is not regular: {path}")
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise HistoricalPartialCandidateUnavailable(f"manifest.json missing beside {path}")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            rows_bytes = path.read_bytes()
            rows = json.loads(rows_bytes)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise HistoricalPartialCandidateUnavailable(f"invalid candidate archive {path}") from exc
        if not isinstance(rows, list):
            raise HistoricalPartialCandidateUnavailable(f"candidate rows must be a list: {path}")
        if manifest.get("formal_admission") is True or manifest.get("production_write") is True:
            raise HistoricalPartialCandidateUnavailable(f"candidate archive is marked formal or production: {path}")
        expected = str(manifest.get("rows_sha256", "")).strip()
        if expected and hashlib.sha256(rows_bytes).hexdigest() != expected:
            raise HistoricalPartialCandidateUnavailable(f"candidate rows hash mismatch: {path}")
        for row in rows:
            if not isinstance(row, dict):
                raise HistoricalPartialCandidateUnavailable(f"candidate row must be an object: {path}")
            item = dict(row)
            item["_archive"] = str(path)
            result.append(item)
    return result


def _selected_dates(trade_date: str, start_date: str, end_date: str) -> tuple[str, str]:
    exact = _date_text(trade_date)
    start = _date_text(start_date)
    end = _date_text(end_date)
    if exact:
        if start or end:
            raise HistoricalPartialCandidateUnavailable("trade_date cannot be combined with a date range")
        return exact, exact
    if not start and not end:
        raise HistoricalPartialCandidateUnavailable("an exact trade_date or date range is required")
    if not start or not end or start > end:
        raise HistoricalPartialCandidateUnavailable("start_date and end_date must form an ordered range")
    return start, end


def get_stock_quotes(
    codes: list[str],
    freq: str,
    trade_date: str,
    start_date: str,
    end_date: str,
    start_time: str,
    end_time: str,
    count: int | None,
    adjust: str,
) -> list[StockQuoteItem]:
    """Read explicitly configured partial daily candidates.

    This handler is intentionally separate from ``stocks.quotes.daily``. Missing
    amount, pre_close, change and pct_chg values remain ``None``. Zero-volume
    placeholder rows are excluded unless ``QUOTEMUX_HISTORICAL_PARTIAL_INCLUDE_ZERO_VOLUME``
    is set to ``1``.
    """
    del start_time, end_time
    if freq != DAILY_FREQ:
        return []
    if adjust not in {"", "none"}:
        raise HistoricalPartialCandidateUnavailable("partial daily candidates support unadjusted rows only")
    if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count < 0):
        raise HistoricalPartialCandidateUnavailable("count must be a non-negative integer")
    start, end = _selected_dates(trade_date, start_date, end_date)
    wanted = {str(code).strip().split(".")[0] for code in codes} if codes else None
    include_zero = os.getenv("QUOTEMUX_HISTORICAL_PARTIAL_INCLUDE_ZERO_VOLUME", "").strip() == "1"
    selected: list[tuple[str, str, dict[str, Any]]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for root in _roots():
        for raw in _archive_rows(root):
            market, code = _market_code(raw)
            row_date = _date_text(raw.get("trade_date") or raw.get("trade_time"))
            if not row_date or not start <= row_date <= end or (wanted is not None and code not in wanted):
                continue
            volume = _number(raw.get("volume"), "volume")
            if volume == 0 and not include_zero:
                continue
            source = str(raw.get("candidate_source", "partial_candidate")).strip() or "partial_candidate"
            key = (market, code, row_date, source)
            if key in seen:
                continue
            seen.add(key)
            selected.append((row_date, code, {**raw, "_market": market, "_code": code, "_source": source, "_volume": volume}))
    selected.sort(key=lambda value: (value[0], value[1], value[2]["_source"]))
    if count is not None:
        selected = selected[:count]
    result: list[StockQuoteItem] = []
    for row_date, code, raw in selected:
        result.append(
            StockQuoteItem(
                code=code,
                trade_time=row_date,
                freq=DAILY_FREQ,
                open=_number(raw.get("open"), "open"),
                high=_number(raw.get("high"), "high"),
                low=_number(raw.get("low"), "low"),
                close=_number(raw.get("close"), "close"),
                pre_close=_number(raw.get("pre_close"), "pre_close"),
                change=_number(raw.get("change"), "change"),
                pct_chg=_number(raw.get("pct_chg"), "pct_chg"),
                volume=raw["_volume"],
                amount=_number(raw.get("amount"), "amount"),
                adjust="none",
                is_suspended=bool(raw.get("is_suspended", False)),
                is_st=bool(raw.get("is_st", False)),
            )
        )
    return result

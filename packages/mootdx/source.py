from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from .._stock_rows import requested_stock_code
from .._daily_bars import daily_metrics, daily_observations, explicit_suspension, matching_daily_rows

from quotemux.infra.cache.store import build_cache_path, filter_frame_by_datetime_range, latest_n_rows, merge_cache_frame, read_cache_frame, write_cache_frame
from quotemux.common import intraday_quote_cache_needs_refresh
from quotemux.infra.common import build_time_bounds, format_datetime_value, normalize_index_code, normalize_stock_code
from quotemux.stock_scope import scoped_stock_code
from quotemux.runtime_core.quality import calibrate_quote_units
from quotemux.infra.provider_runtime.core import call_provider_api
from platform_models import IndexMemberItem, IndexQuoteItem, StockQuoteItem, StockTransactionItem
from .._stock_rows import scoped_constituent_code
from .._stock_scope import member_index_code

import sys
_saved_paths = [path for path in sys.path if "quotemux_packages" in path or ("packages" in path and "site-packages" not in path and "dist-packages" not in path)]
for path in _saved_paths:
    try:
        sys.path.remove(path)
    except ValueError:
        pass

try:
    from mootdx.quotes import Quotes
except Exception:
    Quotes = None
finally:
    for path in reversed(_saved_paths):
        sys.path.insert(0, path)


MOOTDX_FREQ_MAP = {
    "1m": 8,
    "5m": 0,
    "15m": 1,
    "30m": 2,
    "60m": 3,
    "1d": 9,
    "1w": 5,
    "1mo": 6,
}
DEFAULT_SERVERS = (
    ("180.153.18.172", 80),
    ("218.6.170.47", 7709),
    ("124.70.199.56", 7709),
)
MOOTDX_BAR_PAGE_SIZE = 800
# Keep one provider page so recovery can refetch a completed Bar even when the
# minute-level recovery timer was unavailable for several trading sessions.
MOOTDX_CURRENT_BAR_FETCH_COUNT = MOOTDX_BAR_PAGE_SIZE
EVIDENCE_ROOT_ENV = "MHK_MOOTDX_EVIDENCE_ROOT"
SHANGHAI = ZoneInfo("Asia/Shanghai")
INDEX_MEMBER_NAME_MAP = {
    "000016": "上证50",
    "000300": "沪深300",
    "000905": "中证500",
    "399300": "沪深300",
}


@dataclass(frozen=True)
class CurrentBarNodeAttempt:
    code: str
    server: str
    outcome: str
    detail: str = ""


@dataclass(frozen=True)
class NativeCurrentStockBar:
    code: str
    interval_start: datetime
    native_trade_time: str
    open: float
    high: float
    low: float
    close: float
    volume: int
    amount: float
    unit_conversion: str


@dataclass(frozen=True)
class CurrentStockBarsResult:
    bars: tuple[NativeCurrentStockBar, ...]
    attempts: tuple[CurrentBarNodeAttempt, ...]


def _is_available() -> bool:
    return Quotes is not None


def _require_available() -> None:
    if not _is_available():
        raise RuntimeError("mootdx 不可用")


def _resolve_servers() -> list[tuple[str, int]]:
    text = os.getenv("MHK_MOOTDX_SERVERS", "")
    if text == "":
        return list(DEFAULT_SERVERS)
    servers: list[tuple[str, int]] = []
    for item in text.split(","):
        if ":" not in item:
            continue
        host, port_text = item.strip().split(":", 1)
        try:
            servers.append((host.strip(), int(port_text)))
        except ValueError:
            continue
    return servers or list(DEFAULT_SERVERS)


def _write_request_evidence(api_name: str, server: tuple[str, int], outcome: str, error: Exception | None = None) -> None:
    root_text = os.getenv(EVIDENCE_ROOT_ENV, "").strip()
    if not root_text:
        return
    directory = Path(root_text) / datetime.now().strftime("%Y%m%dT%H%M%S%f")
    directory.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "api_name": api_name,
        "server": f"{server[0]}:{server[1]}",
        "outcome": outcome,
    }
    if error is not None:
        payload["error_type"] = type(error).__name__
        payload["error"] = str(error)
    (directory / "manifest.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _call_mootdx(api_name: str, callback):
    _require_available()
    last_error: Exception | None = None
    for server in _resolve_servers():
        try:
            def _invoke():
                client = Quotes.factory(market="std", server=server, bestip=False, timeout=10)
                return callback(client)
            result = call_provider_api("mootdx", api_name, _invoke)
            if hasattr(result, "empty") and bool(result.empty):
                continue
            return result
        except Exception as exc:
            last_error = exc
            _write_request_evidence(api_name, server, "request_error", exc)
    if last_error is not None:
        raise last_error
    return pd.DataFrame()


def _resolve_time_window(
    trade_date: str,
    start_date: str,
    end_date: str,
    start_time: str,
    end_time: str,
    count: int | None,
    intraday: bool,
) -> tuple[datetime, datetime]:
    start_dt, end_dt = build_time_bounds(trade_date, start_date, end_date, start_time, end_time, count, intraday)
    if start_dt is None and end_dt is None:
        end_dt = datetime.now()
        start_dt = end_dt - timedelta(days=30 if intraday else 400)
    elif start_dt is None:
        start_dt = end_dt - timedelta(days=30 if intraday else 400)
    elif end_dt is None:
        end_dt = datetime.now()
    return start_dt, end_dt


def _estimate_fetch_count(freq: str, start_dt: datetime, end_dt: datetime) -> int:
    span_days = max(1, (end_dt.date() - start_dt.date()).days + 1)
    age_days = max(0, (datetime.now().date() - end_dt.date()).days)
    fetch_days = span_days + age_days
    if freq == "1m":
        return min(60000, max(242, fetch_days * 242))
    if freq == "5m":
        return min(12000, max(48, fetch_days * 48))
    if freq == "15m":
        return min(6000, max(16, fetch_days * 16))
    if freq == "30m":
        return min(3000, max(8, fetch_days * 8))
    if freq == "60m":
        return min(2000, max(4, fetch_days * 4))
    return min(4000, max(30, fetch_days + 10))


def _fetch_paged_bars(
    client,
    method_name: str,
    *,
    symbol: str,
    frequency: int,
    fetch_count: int,
) -> pd.DataFrame:
    pages: list[pd.DataFrame] = []
    method = getattr(client, method_name)
    for start in range(0, fetch_count, MOOTDX_BAR_PAGE_SIZE):
        page_size = min(MOOTDX_BAR_PAGE_SIZE, fetch_count - start)
        page = method(symbol=symbol, frequency=frequency, start=start, offset=page_size)
        if page is None or page.empty:
            break
        pages.append(page)
    if not pages:
        return pd.DataFrame()
    return pd.concat(pages, ignore_index=True)


def _normalize_history_frame(
    records: pd.DataFrame,
    code_column: str,
    code_value: str,
    freq: str,
    *,
    calibrate_units: bool = True,
) -> pd.DataFrame:
    if records is None or records.empty:
        return pd.DataFrame()
    work = records.copy()
    if code_column == "code" and freq == "1d":
        work = matching_daily_rows(work, code_value, bound=True)
        if work.empty:
            return work
    if "datetime" in work.columns:
        work["trade_time"] = pd.to_datetime(work["datetime"], errors="coerce")
    else:
        work["trade_time"] = pd.to_datetime(work.index, errors="coerce")
    work[code_column] = code_value
    work["freq"] = freq
    work["open"] = pd.to_numeric(work["open"], errors="coerce")
    work["high"] = pd.to_numeric(work["high"], errors="coerce")
    work["low"] = pd.to_numeric(work["low"], errors="coerce")
    work["close"] = pd.to_numeric(work["close"], errors="coerce")
    if "volume" in work.columns:
        work["volume"] = pd.to_numeric(work["volume"], errors="coerce")
    elif "vol" in work.columns:
        work["volume"] = pd.to_numeric(work["vol"], errors="coerce")
    else:
        work["volume"] = pd.NA
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce") if "amount" in work.columns else pd.NA
    columns = [code_column, "trade_time", "freq", "open", "high", "low", "close", "volume", "amount"]
    if code_column == "code" and freq == "1d" and "is_suspended" in work:
        columns.append("is_suspended")
    work = work[columns]
    work = work.dropna(subset=["trade_time"])
    if calibrate_units:
        work, _ = calibrate_quote_units(work)
    return work.drop_duplicates(subset=[code_column, "trade_time", "freq"], keep="last").sort_values("trade_time").reset_index(drop=True)


def _fetch_stock_history_frame(code: str, freq: str, start_dt: datetime, end_dt: datetime) -> pd.DataFrame:
    fetch_count = _estimate_fetch_count(freq, start_dt, end_dt)
    normalized_code = normalize_stock_code(code)

    def _fetch_from_server(client) -> pd.DataFrame:
        result = _fetch_paged_bars(
            client,
            "bars",
            symbol=normalized_code,
            frequency=MOOTDX_FREQ_MAP[freq],
            fetch_count=fetch_count,
        )
        frame = _normalize_history_frame(result, "code", normalized_code, freq)
        if freq == "1d":
            frame = daily_metrics(frame)
        return filter_frame_by_datetime_range(frame, "trade_time", start_dt, end_dt)

    return _call_mootdx("quotes.bars", _fetch_from_server)


def _current_target_interval(effective_now: str, freq: str = "1m") -> datetime:
    parsed = datetime.fromisoformat(effective_now.replace("Z", "+00:00"))
    localized = parsed.replace(tzinfo=SHANGHAI) if parsed.tzinfo is None else parsed.astimezone(SHANGHAI)
    current_minute = localized.replace(second=0, microsecond=0)
    if freq == "30m":
        return current_minute.replace(minute=(current_minute.minute // 30) * 30)
    return current_minute


def _current_bar_from_frame(code: str, records: pd.DataFrame, target_interval: datetime, freq: str = "1m") -> tuple[NativeCurrentStockBar | None, str]:
    # Mootdx's minute feed reports shares and CNY directly.  Do not apply the
    # history heuristic here: it can alter a valid single-Bar observation.
    frame = _normalize_history_frame(
        records,
        "code",
        normalize_stock_code(code),
        freq,
        calibrate_units=False,
    )
    if frame.empty:
        return None, "empty"
    target_naive = target_interval.replace(tzinfo=None)
    exact = frame.loc[frame["trade_time"] == target_naive]
    if exact.empty:
        timestamps = pd.to_datetime(frame["trade_time"], errors="coerce")
        if bool((timestamps > target_naive).any()):
            return None, "future_dated"
        return None, "wrong_interval"
    row = exact.sort_values("trade_time").iloc[-1]
    values = {name: row[name] for name in ("open", "high", "low", "close", "volume", "amount")}
    if any(pd.isna(value) for value in values.values()):
        return None, "malformed"
    open_price, high_price, low_price, close_price = (float(values[name]) for name in ("open", "high", "low", "close"))
    volume = float(values["volume"])
    amount = float(values["amount"])
    if high_price < max(open_price, close_price) or low_price > min(open_price, close_price) or volume < 0 or amount < 0:
        return None, "malformed"
    native_row = records.loc[pd.to_datetime(records.get("datetime", records.index), errors="coerce") == target_naive]
    native_volume = pd.to_numeric(native_row.get("volume", native_row.get("vol")), errors="coerce").dropna()
    native_amount = pd.to_numeric(native_row.get("amount"), errors="coerce").dropna()
    volume_factor = volume / float(native_volume.iloc[-1]) if not native_volume.empty and float(native_volume.iloc[-1]) else 1.0
    amount_factor = amount / float(native_amount.iloc[-1]) if not native_amount.empty and float(native_amount.iloc[-1]) else 1.0
    return NativeCurrentStockBar(
        code=normalize_stock_code(code),
        interval_start=target_interval,
        native_trade_time=target_naive.strftime("%Y-%m-%d %H:%M:%S"),
        open=open_price,
        high=high_price,
        low=low_price,
        close=close_price,
        volume=int(volume),
        amount=amount,
        unit_conversion=f"mootdx:volume*{volume_factor:g},amount*{amount_factor:g}",
    ), "ok"


def get_current_stock_bars(codes: list[str], effective_now: str, freq: str = "1m") -> CurrentStockBarsResult:
    """Fetch native mutable 1m or 30m Bars directly from Mootdx without cache reuse."""
    _require_available()
    if freq not in {"1m", "30m"}:
        raise ValueError(f"current Mootdx Bar frequency is unsupported: {freq}")
    target_interval = _current_target_interval(effective_now, freq)
    attempts: list[CurrentBarNodeAttempt] = []
    bars: list[NativeCurrentStockBar] = []
    for code in codes:
        normalized_code = normalize_stock_code(code)
        if normalized_code == "":
            continue
        for server in _resolve_servers():
            server_name = f"{server[0]}:{server[1]}"
            try:
                def _invoke() -> pd.DataFrame:
                    client = Quotes.factory(market="std", server=server, bestip=False, timeout=8)
                    return client.bars(
                        symbol=normalized_code,
                        frequency=MOOTDX_FREQ_MAP[freq],
                        start=0,
                        offset=MOOTDX_CURRENT_BAR_FETCH_COUNT,
                    )

                records = call_provider_api("mootdx", f"quotes.current_bar.{freq}", _invoke)
                bar, outcome = _current_bar_from_frame(normalized_code, records, target_interval, freq)
                attempts.append(CurrentBarNodeAttempt(code=normalized_code, server=server_name, outcome=outcome))
                if bar is not None:
                    bars.append(bar)
                    break
            except TimeoutError as exc:
                attempts.append(CurrentBarNodeAttempt(code=normalized_code, server=server_name, outcome="timeout", detail=str(exc)))
            except Exception as exc:
                attempts.append(CurrentBarNodeAttempt(code=normalized_code, server=server_name, outcome="error", detail=str(exc)))
    return CurrentStockBarsResult(bars=tuple(bars), attempts=tuple(attempts))


def _fetch_index_history_frame(index_code: str, freq: str, start_dt: datetime, end_dt: datetime) -> pd.DataFrame:
    fetch_count = _estimate_fetch_count(freq, start_dt, end_dt)
    normalized_code = normalize_index_code(index_code)

    def _fetch_from_server(client) -> pd.DataFrame:
        result = _fetch_paged_bars(
            client,
            "index",
            symbol=normalized_code,
            frequency=MOOTDX_FREQ_MAP[freq],
            fetch_count=fetch_count,
        )
        frame = _normalize_history_frame(result, "index_code", normalized_code, freq)
        if freq == "1d":
            target = filter_frame_by_datetime_range(frame, "trade_time", start_dt, end_dt)
            if target.empty:
                return target
            previous = frame[frame["trade_time"] < start_dt].tail(1)
            return pd.concat([previous, target], ignore_index=True)
        return filter_frame_by_datetime_range(frame, "trade_time", start_dt, end_dt)

    return _call_mootdx("quotes.index", _fetch_from_server)


def _frame_to_stock_quotes(df: pd.DataFrame, freq: str) -> list[StockQuoteItem]:
    items: list[StockQuoteItem] = []
    if df.empty:
        return items
    if freq == "1d":
        work = daily_metrics(df)
    else:
        work = df.sort_values("trade_time").copy()
        work["pre_close"] = work["close"].shift(1)
        work["change"] = work["close"] - work["pre_close"]
        work["pct_chg"] = work["change"] / work["pre_close"] * 100
    for _, row in work.iterrows():
        items.append(
            StockQuoteItem(
                code=str(row["code"]),
                trade_time=format_datetime_value(row["trade_time"], freq),
                freq=freq,
                open=float(row["open"]) if pd.notna(row["open"]) else None,
                high=float(row["high"]) if pd.notna(row["high"]) else None,
                low=float(row["low"]) if pd.notna(row["low"]) else None,
                close=float(row["close"]) if pd.notna(row["close"]) else None,
                pre_close=float(row["pre_close"]) if pd.notna(row["pre_close"]) else None,
                change=float(row["change"]) if pd.notna(row["change"]) else None,
                pct_chg=float(row["pct_chg"]) if pd.notna(row["pct_chg"]) else None,
                volume=float(row["volume"]) if pd.notna(row["volume"]) else None,
                amount=float(row["amount"]) if pd.notna(row["amount"]) else None,
                adjust="none",
                is_suspended=explicit_suspension(row),
                is_st=False,
            )
        )
    return items


def _frame_to_index_quotes(df: pd.DataFrame, freq: str) -> list[IndexQuoteItem]:
    items: list[IndexQuoteItem] = []
    if df.empty:
        return items
    work = df.sort_values("trade_time").copy()
    work["pre_close"] = work["close"].shift(1)
    work["change"] = work["close"] - work["pre_close"]
    work["pct_chg"] = work["change"] / work["pre_close"] * 100
    for _, row in work.iterrows():
        items.append(
            IndexQuoteItem(
                index_code=str(row["index_code"]),
                trade_time=format_datetime_value(row["trade_time"], freq),
                freq=freq,
                open=float(row["open"]) if pd.notna(row["open"]) else None,
                high=float(row["high"]) if pd.notna(row["high"]) else None,
                low=float(row["low"]) if pd.notna(row["low"]) else None,
                close=float(row["close"]) if pd.notna(row["close"]) else None,
                pre_close=float(row["pre_close"]) if pd.notna(row["pre_close"]) else None,
                change=float(row["change"]) if pd.notna(row["change"]) else None,
                pct_chg=float(row["pct_chg"]) if pd.notna(row["pct_chg"]) else None,
                volume=float(row["volume"]) if pd.notna(row["volume"]) else None,
                amount=float(row["amount"]) if pd.notna(row["amount"]) else None,
            )
        )
    return items


def _transaction_date(value: str) -> tuple[str, str]:
    """Return the public ISO date and the integer date expected by Mootdx."""
    text = str(value).strip()
    try:
        parsed = date.fromisoformat(text)
    except ValueError:
        if len(text) != 8 or not text.isdigit():
            raise ValueError("trade_date must be YYYY-MM-DD or YYYYMMDD") from None
        try:
            parsed = datetime.strptime(text, "%Y%m%d").date()
        except ValueError:
            raise ValueError("trade_date must be YYYY-MM-DD or YYYYMMDD") from None
    return parsed.isoformat(), parsed.strftime("%Y%m%d")


def get_stock_transactions(code: str, trade_date: str, start: int = 0, count: int = 800) -> list[StockTransactionItem]:
    """Return one page of source-native historical transactions for an A share."""
    if start < 0:
        raise ValueError("start must be non-negative")
    if count < 1 or count > 1000:
        raise ValueError("count must be between 1 and 1000")
    try:
        normalized_code = scoped_stock_code(code)
    except ValueError:
        return []
    public_date, provider_date = _transaction_date(trade_date)

    def _fetch(client) -> pd.DataFrame:
        return client.transactions(symbol=normalized_code, start=start, offset=count, date=provider_date)

    records = _call_mootdx("quotes.transactions.history", _fetch)
    if records is None:
        return []
    if not isinstance(records, pd.DataFrame):
        records = pd.DataFrame(records)
    if records.empty:
        return []

    items: list[StockTransactionItem] = []
    for sequence, (_, row) in enumerate(records.iterrows(), start=start):
        trade_time = row.get("time", row.get("trade_time", ""))
        if pd.isna(trade_time):
            trade_time = ""
        price = row.get("price")
        volume = row.get("vol", row.get("volume"))
        direction = row.get("buyorsell")
        items.append(
            StockTransactionItem(
                code=normalized_code,
                trade_date=public_date,
                trade_time=str(trade_time),
                sequence=sequence,
                price=float(price) if price is not None and not pd.isna(price) else None,
                volume_lots=int(volume) if volume is not None and not pd.isna(volume) else None,
                buyorsell=int(direction) if direction is not None and not pd.isna(direction) else None,
                source="mootdx/tdxpy",
            )
        )
    return items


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
    del adjust
    if freq == "tick":
        return []
    start_dt, end_dt = _resolve_time_window(trade_date, start_date, end_date, start_time, end_time, count, freq.endswith("m"))
    items: list[StockQuoteItem] = []
    for code in codes:
        normalized_code = requested_stock_code(code)
        if not normalized_code:
            continue
        cache_path = build_cache_path("mootdx", ["stocks", "quotes"], {"code": normalized_code, "freq": freq})
        raw_cache = read_cache_frame(cache_path)
        cache_df = daily_observations(raw_cache, normalized_code) if freq == "1d" else raw_cache
        filtered_cache = filter_frame_by_datetime_range(cache_df, "trade_time", start_dt, end_dt)
        if filtered_cache.empty or (count and len(filtered_cache) < count) or intraday_quote_cache_needs_refresh(filtered_cache, freq, start_dt, end_dt, count):
            fetched_df = _fetch_stock_history_frame(normalized_code, freq, start_dt, end_dt)
            if freq == "1d":
                fetched_df = daily_observations(fetched_df, normalized_code)
            if not fetched_df.empty:
                cache_df = merge_cache_frame(raw_cache, fetched_df, ["code", "trade_time", "freq"], ["trade_time"])
                write_cache_frame(cache_path, cache_df)
        if freq == "1d":
            cache_df = daily_metrics(cache_df, normalized_code)
        filtered_df = filter_frame_by_datetime_range(cache_df, "trade_time", start_dt, end_dt)
        filtered_df = latest_n_rows(filtered_df, "trade_time", count)
        items.extend(_frame_to_stock_quotes(filtered_df, freq))
    return items


def get_index_quotes(index_codes: list[str], freq: str, trade_date: str, start_date: str, end_date: str, count: int | None) -> list[IndexQuoteItem]:
    start_dt, end_dt = _resolve_time_window(trade_date, start_date, end_date, "", "", count, False)
    items: list[IndexQuoteItem] = []
    request_count = count + 1 if freq == "1d" and count else count
    for index_code in index_codes:
        normalized_code = normalize_index_code(index_code)
        cache_path = build_cache_path("mootdx", ["indexes", "quotes"], {"index_code": normalized_code, "freq": freq})
        cache_df = read_cache_frame(cache_path)
        filtered_cache = filter_frame_by_datetime_range(cache_df, "trade_time", start_dt, end_dt)
        missing_daily_context = False
        if freq == "1d" and not filtered_cache.empty:
            first_time = pd.to_datetime(filtered_cache["trade_time"]).min()
            missing_daily_context = not (pd.to_datetime(cache_df["trade_time"]) < first_time).any()
        if filtered_cache.empty or (count and len(filtered_cache) < count) or missing_daily_context:
            fetched_df = _fetch_index_history_frame(normalized_code, freq, start_dt, end_dt)
            if not fetched_df.empty:
                cache_df = merge_cache_frame(cache_df, fetched_df, ["index_code", "trade_time", "freq"], ["trade_time"])
                write_cache_frame(cache_path, cache_df)
        filtered_df = filter_frame_by_datetime_range(cache_df, "trade_time", start_dt, end_dt)
        if freq == "1d" and not cache_df.empty:
            previous = cache_df[pd.to_datetime(cache_df["trade_time"]) < start_dt]
            previous = latest_n_rows(previous, "trade_time", 1)
            filtered_df = merge_cache_frame(previous, filtered_df, ["index_code", "trade_time", "freq"], ["trade_time"])
        filtered_df = latest_n_rows(filtered_df, "trade_time", request_count)
        quote_items = _frame_to_index_quotes(filtered_df, freq)
        if freq == "1d":
            quote_items = [item for item in quote_items if start_dt.strftime("%Y-%m-%d") <= item.trade_time <= end_dt.strftime("%Y-%m-%d")]
            if count:
                quote_items = quote_items[-count:]
        items.extend(quote_items)
    return items


def get_index_members(index_code: str, trade_date: str) -> list[IndexMemberItem]:
    del trade_date
    normalized = member_index_code(index_code)
    block_name = INDEX_MEMBER_NAME_MAP.get(normalized, "")
    if block_name == "":
        return []
    result = _call_mootdx("quotes.block", lambda client: client.block())
    if result is None or result.empty:
        return []
    work = result.copy()
    work["blockname"] = work["blockname"].fillna("").astype(str)
    filtered = work[work["blockname"] == block_name].copy()
    if filtered.empty:
        return []
    items: list[IndexMemberItem] = []
    for _, row in filtered.iterrows():
        code = scoped_constituent_code(row, ("code", "symbol"))
        if not code:
            continue
        items.append(
            IndexMemberItem(
                index_code=normalized,
                code=code,
                name="",
                weight=None,
                trade_date="",
            )
        )
    return items


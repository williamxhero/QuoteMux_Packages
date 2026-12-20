from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import struct
import tempfile
import urllib.error
import urllib.request
import zipfile
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import urlsplit

import zlib

from platform_models import StockDailyNoTradeItem, StockQuoteItem

TDX_PACKAGE_URL = "https://www.tdx.com.cn/products/data/data/g4day/{ymd}.zip"
TDX_BJ_FIRST_DAY = "20220506"
# The 2022 Beijing archives start with 87 priced rows and first reach 150 on December 21.
TDX_BJ_150_ROWS_FIRST_DAY = "20221221"
TDX_BJ_EARLY_MIN_STOCK_ROWS = 87
TDX_MIN_STOCK_ROWS = {"sh": 1800, "sz": 2400, "bj": 150}
# Backward-compatible test/config name retained after clarifying the contract.
TDX_MIN_PRICED = TDX_MIN_STOCK_ROWS
_MARKETS = ("sh", "sz", "bj")
_PUBLIC_A_SHARE_PREFIXES = {
    "sh": ("600", "601", "603", "605", "688"),
    "sz": ("000", "001", "002", "003", "300", "301", "302"),
}
EVIDENCE_ROOT_ENV = "A_STOCK_DATA_EVIDENCE_ROOT"


def normalize_stock_code(value: object) -> str:
    text = str(value).strip().upper()
    suffix_market = {".SH": "sh", ".XSHG": "sh", ".SZ": "sz", ".XSHE": "sz", ".BJ": "bj"}
    declared = None
    for suffix, market in suffix_market.items():
        if text.endswith(suffix):
            declared = market
            text = text[:-len(suffix)]
            break
    prefix_market = next((m for prefix, m in (("SH", "sh"), ("SZ", "sz"), ("BJ", "bj")) if text.startswith(prefix)), None)
    if prefix_market:
        if declared and declared != prefix_market:
            raise ValueError(f"conflicting stock market in code: {value!r}")
        declared = prefix_market
        text = text[2:]
    if not re.fullmatch(r"[0-9]{6}", text):
        raise ValueError(f"invalid A-share stock code: {value!r}")
    market = _market_for_code(text)
    if market is None or declared and declared != market:
        raise ValueError(f"stock market conflicts with code: {value!r}")
    return text


def _market_for_code(code: str) -> str | None:
    # Beijing quote files also carry convertible/company bonds and indices.
    if code.startswith(("81", "82", "899")):
        return None
    if code.startswith(("4", "8", "920")):
        return "bj"
    if code[0] == "6" or code == "888880":
        return "sh"
    if code[0] in "03" and not code.startswith(("395", "399")):
        return "sz"
    return None


def _stock_market(market: str, code: str) -> bool:
    return _market_for_code(code) == market


def _is_public_a_share(market: object, code: object) -> bool:
    """Return whether a row is an ordinary Shanghai or Shenzhen A share."""
    market_text = str(market).strip().lower()
    code_text = str(code).strip()
    return code_text.startswith(_PUBLIC_A_SHARE_PREFIXES.get(market_text, ()))


def _normalize_date(value: str | date | datetime) -> str:
    if isinstance(value, datetime):
        value = value.date()
    if isinstance(value, date):
        return value.isoformat()
    text = str(value).strip()
    for fmt in ("%Y-%m-%d", "%Y%m%d"):
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            pass
    raise ValueError(f"invalid trade date: {value!r}")


def _market_records(cod: bytes, md1: bytes, market: str) -> Iterator[tuple[str, bytes, bytes]]:
    if len(cod) % 150 or len(md1) % 512:
        raise RuntimeError(f"{market} file is not aligned to its record size")
    if len(cod) // 150 != len(md1) // 512:
        raise RuntimeError(f"{market} code/quote record counts differ")
    codes, seqs = set(), set()
    for offset in range(0, len(cod), 150):
        record = cod[offset : offset + 150]
        try:
            code = record[:6].rstrip(b"\x00 ").decode("ascii")
        except UnicodeDecodeError as exc:
            raise RuntimeError(f"{market} code is not ASCII") from exc
        if not re.fullmatch(r"[0-9]{6}", code):
            raise RuntimeError(f"{market} invalid code {code!r}")
        seq = struct.unpack("<H", record[32:34])[0]
        if code in codes or seq in seqs:
            raise RuntimeError(f"{market} duplicate code or quote sequence")
        codes.add(code)
        seqs.add(seq)
        if not _stock_market(market, code):
            continue
        block = md1[seq * 512 : (seq + 1) * 512]
        if len(block) != 512:
            raise RuntimeError(f"{market}{code} quote block out of range")
        yield code, record, block


def _parse_package(
    content: bytes, ymd: str, *, no_trade: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Parse TDX .cod/.md1 pairs without relying on a TDX client."""
    rows: list[dict[str, Any]] = []
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        names = set(archive.namelist())
        for market in _MARKETS:
            cod_name, md1_name = f"{market}{ymd[2:]}.cod", f"{market}{ymd[2:]}.md1"
            if market == "bj" and ymd < TDX_BJ_FIRST_DAY and cod_name not in names and md1_name not in names:
                continue
            if cod_name not in names or md1_name not in names:
                raise RuntimeError(f"package missing {cod_name}/{md1_name}")
            cod, md1 = archive.read(cod_name), archive.read(md1_name)
            before = len(rows)
            for code, record, block in _market_records(cod, md1, market):
                prev_close, open_, high, low, close = struct.unpack("<5d", block[4:44])
                volume = struct.unpack("<Q", block[56:64])[0]
                amount = struct.unpack("<d", block[72:80])[0]
                if not all(math.isfinite(v) for v in (prev_close, open_, high, low, close, amount)):
                    raise RuntimeError(f"{market}{code} contains a non-finite value")
                if open_ == high == low == 0 and volume == 0 and amount == 0 and close in (0, prev_close):
                    if no_trade is not None:
                        no_trade.append({"market": market, "code": code, "volume": volume, "amount": amount})
                    continue
                if min(prev_close, open_, high, low, close) <= 0:
                    raise RuntimeError(f"{market}{code} contains invalid zero/negative OHLC values")
                if not low <= min(open_, close) <= max(open_, close) <= high:
                    raise RuntimeError(f"{market}{code} contains invalid OHLC values")
                raw_name = record[40:72].split(b"\x00")[0]
                try:
                    name = raw_name.decode("gbk").strip()
                except UnicodeDecodeError as exc:
                    raise RuntimeError(f"{market}{code} name is not GBK") from exc
                if not name:
                    raise RuntimeError(f"{market}{code} has a priced row without a name")
                rows.append({
                    "trade_date": f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}", "market": market, "code": code,
                    "name": name, "pre_close": round(prev_close, 4), "open": round(open_, 4),
                    "high": round(high, 4), "low": round(low, 4), "close": round(close, 4),
                    "volume": int(volume), "amount": round(amount, 2),
                })
            minimum = TDX_MIN_STOCK_ROWS[market]
            if market == "bj" and TDX_BJ_FIRST_DAY <= ymd < TDX_BJ_150_ROWS_FIRST_DAY:
                minimum = min(minimum, TDX_BJ_EARLY_MIN_STOCK_ROWS)
            if len(rows) - before < minimum:
                raise RuntimeError(f"{market} has too few priced stock rows: {len(rows) - before}")
    return rows


def _fetch_package(
    ymd: str,
    http_get: Callable[[str], tuple[int, bytes] | tuple[int, bytes, str]] | None = None,
) -> tuple[str, bytes]:
    url = TDX_PACKAGE_URL.format(ymd=ymd)
    status: int | None = None
    content = b""
    content_type = ""
    try:
        response = http_get(url) if http_get else _urllib_get(url)
        if len(response) == 2:
            status, content = response
        else:
            status, content, content_type = response
    except urllib.error.HTTPError as exc:
        status = exc.code
        content_type = str(exc.headers.get("Content-Type", "")) if exc.headers else ""
        try:
            content = exc.read()
        except Exception:
            content = b""
        if exc.code == 404:
            error = ValueError(f"no TDX package for {ymd}: non-trading day or not published")
        else:
            error = RuntimeError(f"TDX package HTTP {exc.code}")
        _write_failure_evidence(url, status, content_type, content, error)
        raise error from exc
    except Exception as exc:
        _write_failure_evidence(url, status, content_type, content, exc)
        raise
    try:
        if status == 404:
            raise ValueError(f"no TDX package for {ymd}: non-trading day or not published")
        if status < 200 or status >= 300:
            raise RuntimeError(f"TDX package HTTP {status}")
        if not content.startswith(b"PK"):
            raise RuntimeError("TDX response is not a ZIP archive")
        return url, content
    except Exception as exc:
        _write_failure_evidence(url, status, content_type, content, exc)
        raise


def _write_failure_evidence(
    requested_url: str,
    status: int | None,
    content_type: str,
    content: bytes,
    error: Exception,
) -> Path | None:
    evidence_root = os.getenv(EVIDENCE_ROOT_ENV, "").strip()
    if not evidence_root:
        return None
    try:
        captured_time = datetime.now(timezone.utc)
        captured_at = captured_time.isoformat()
        directory = Path(evidence_root) / captured_time.strftime("%Y%m%dT%H%M%S%fZ")
        directory.mkdir(parents=True, exist_ok=False)
        raw_path = directory / "response.raw"
        raw_path.write_bytes(content)
        parts = urlsplit(requested_url)
        manifest = {
            "artifact_type": "a_stock_data_tdx_http_failure_evidence",
            "source": "a_stock_data",
            "requested_url": requested_url,
            "request_path": parts.path,
            "http_status": status,
            "content_type": content_type,
            "response_file": raw_path.name,
            "response_sha256": hashlib.sha256(content).hexdigest(),
            "failure_class": _tdx_failure_class(error),
            "error_type": type(error).__name__,
            "error": str(error),
            "captured_at": captured_at,
        }
        (directory / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return directory
    except Exception as evidence_error:
        error.add_note(f"failed to save a-stock-data HTTP evidence: {type(evidence_error).__name__}: {evidence_error}")
        return None


def _tdx_failure_class(error: Exception) -> str:
    if isinstance(error, ValueError) and "non-trading day" in str(error):
        return "http_404_non_trading_day_or_unpublished"
    if isinstance(error, RuntimeError) and "HTTP" in str(error):
        return "http_error"
    if isinstance(error, RuntimeError) and "ZIP archive" in str(error):
        return "invalid_zip"
    if isinstance(error, urllib.error.URLError):
        return "transport_error"
    return "provider_error"


@lru_cache(maxsize=64)
def _cached_package(ymd: str) -> tuple[str, bytes]:
    url = TDX_PACKAGE_URL.format(ymd=ymd)
    cache_dir = Path(os.getenv("QUOTEMUX_A_STOCK_DATA_CACHE", Path.home() / ".cache" / "quotemux" / "a_stock_data"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"{ymd}.zip"
    if target.is_file():
        return url, target.read_bytes()
    _url, content = _fetch_package(ymd)
    fd, temp_name = tempfile.mkstemp(prefix=f".{ymd}.", suffix=".tmp", dir=cache_dir)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temp_name, target)
        except FileExistsError:
            pass
        return url, target.read_bytes()
    finally:
        Path(temp_name).unlink(missing_ok=True)


def _urllib_get(url: str) -> tuple[int, bytes, str]:
    request = urllib.request.Request(url, headers={"User-Agent": "QuoteMux/a-stock-data"})
    with urllib.request.urlopen(request, timeout=90) as response:
        return int(response.status), response.read(), str(response.headers.get("Content-Type", ""))


def _is_index_row(row: dict[str, Any]) -> bool:
    """Return true for rows whose exchange/code pair is not a stock identity."""
    return not _stock_market(str(row.get("market", "")), str(row.get("code", "")))


@lru_cache(maxsize=8)
def _parsed_day(ymd: str, content_length: int, content_crc: int) -> dict[str, dict[str, Any]]:
    """Parse one immutable daily archive once per process."""
    _url, content = _cached_package(ymd)
    if len(content) != content_length or zlib.crc32(content) != content_crc:
        raise RuntimeError(f"TDX package changed while cached: {ymd}")
    return {row["code"]: row for row in _parse_package(content, ymd)}


def _day_rows(ymd: str) -> dict[str, dict[str, Any]]:
    _url, content = _cached_package(ymd)
    return _parsed_day(ymd, len(content), zlib.crc32(content))


def get_stock_daily_snapshot_full(trade_date: str | date | datetime) -> list[StockQuoteItem]:
    """Return all stock rows from the official TDX package for one exact date."""
    day = _normalize_date(trade_date)
    ymd = day.replace("-", "")
    url, content = _cached_package(ymd)
    index = _parsed_day(ymd, len(content), zlib.crc32(content))
    try:
        rows = list(index.values())
    except (zipfile.BadZipFile, EOFError, zlib.error) as exc:
        raise RuntimeError(f"invalid TDX ZIP {url}: {type(exc).__name__}") from exc
    return _to_items(rows, "none")


def get_stock_daily_no_trade_placeholders(trade_date: str) -> dict[str, Any]:
    """Expose explicit zero-trade records from a validated, exact-date archive."""
    ymd = _normalize_date(trade_date).replace("-", "")
    url, content = _cached_package(ymd)
    rows: list[dict[str, Any]] = []
    _parse_package(content, ymd, no_trade=rows)
    rows = [row for row in rows if _is_public_a_share(row.get("market"), row.get("code"))]
    return {"source_url": url, "archive_sha256": hashlib.sha256(content).hexdigest(), "rows": rows}


def get_stock_daily_no_trade(trade_date: str) -> list[StockDailyNoTradeItem]:
    """Return explicit zero-trade observations for ordinary Shanghai/Shenzhen A shares."""
    result = get_stock_daily_no_trade_placeholders(trade_date)
    return [
        StockDailyNoTradeItem(
            code=normalize_stock_code(f"{row['market']}{row['code']}"),
            trade_time=_normalize_date(trade_date),
            volume=float(row.get("volume", 0)),
            amount=float(row.get("amount", 0)),
            trade_status="no_trade",
            source=str(result["source_url"]),
        )
        for row in result["rows"]
    ]


def _to_items(rows: list[dict[str, Any]], adjust: str = "none") -> list[StockQuoteItem]:
    return [StockQuoteItem(
        code=normalize_stock_code(row["code"]), trade_time=row["trade_date"], freq="1d",
        open=row["open"], high=row["high"], low=row["low"], close=row["close"],
        pre_close=row["pre_close"], change=round(row["close"] - row["pre_close"], 4),
        pct_chg=round((row["close"] - row["pre_close"]) / row["pre_close"] * 100, 4) if row["pre_close"] else None,
        volume=float(row["volume"]), amount=float(row["amount"]), adjust=adjust,
        is_suspended=False, is_st=bool(re.match(r"^(?:\*?ST|S\*ST)", str(row["name"]).strip(), re.IGNORECASE)),
    ) for row in rows if not _is_index_row(row) and _is_public_a_share(row.get("market"), row.get("code"))]


def get_stock_quotes(
    codes: list[str], freq: str, trade_date: str, start_date: str, end_date: str,
    start_time: str, end_time: str, count: int | None, adjust: str,
) -> list[StockQuoteItem]:
    """Fetch exact-date full-market TDX daily bars and filter requested codes."""
    del start_time, end_time
    if freq != "1d":
        return []
    if adjust not in {"", "none"}:
        raise ValueError("a_stock_data supports unadjusted daily quotes only")
    if not codes:
        return []
    requested_date = _normalize_date(trade_date) if trade_date else ""
    if requested_date:
        if (start_date and _normalize_date(start_date) != requested_date) or (end_date and _normalize_date(end_date) != requested_date):
            raise ValueError("a_stock_data accepts one exact trade date only")
        dates = [requested_date]
    else:
        if not start_date or not end_date:
            raise ValueError("a_stock_data requires one exact trade date")
        start, end = _normalize_date(start_date), _normalize_date(end_date)
        if start != end:
            raise ValueError("a_stock_data accepts one exact trade date only")
        dates = [start]
    wanted = set()
    for code in codes:
        normalized = normalize_stock_code(code)
        if not _is_public_a_share(_market_for_code(normalized), normalized):
            raise ValueError(f"a_stock_data only supports ordinary Shanghai/Shenzhen A shares: {code!r}")
        wanted.add(normalized)
    items: list[StockQuoteItem] = []
    for day in dates:
        ymd = day.replace("-", "")
        url, _content = _cached_package(ymd)
        try:
            rows = _day_rows(ymd)
        except (zipfile.BadZipFile, EOFError, zlib.error) as exc:
            raise RuntimeError(f"invalid TDX ZIP {url}: {type(exc).__name__}") from exc
        items.extend(_to_items([rows[code] for code in wanted if code in rows], adjust or "none"))
    if count is not None:
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("count must be a non-negative integer")
        return items[:count]
    return items



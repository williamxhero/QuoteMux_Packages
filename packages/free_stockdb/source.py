from __future__ import annotations

from datetime import date, datetime
from datetime import timezone
import hashlib
import json
import re
import math
import os
from pathlib import Path
from typing import Any

import msgpack
import requests

from platform_models import StockQuoteItem
from quotemux.infra.provider_config import get_provider_config_value
from quotemux.infra.provider_runtime.core import call_provider_api


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 7899
DAILY_FREQ = "1d"
EVIDENCE_ROOT_ENV = "FREE_STOCKDB_EVIDENCE_ROOT"


class FreeStockdbError(RuntimeError):
    """Raised when the bounded free-stockdb HTTP contract cannot be read."""


def _endpoint() -> tuple[str, int]:
    host = get_provider_config_value("host").strip() or DEFAULT_HOST
    port_text = get_provider_config_value("port").strip() or str(DEFAULT_PORT)
    try:
        port = int(port_text)
    except ValueError as exc:
        raise FreeStockdbError("free-stockdb port must be an integer") from exc
    if not 1 <= port <= 65535:
        raise FreeStockdbError("free-stockdb port is outside 1..65535")
    return host, port


def _normalise_code(value: object) -> str:
    text = str(value).strip().upper()
    suffix_market = {".SH": "sh", ".SZ": "sz", ".BJ": "bj"}
    declared_market = next((market for suffix, market in suffix_market.items() if text.endswith(suffix)), None)
    if declared_market is not None:
        text = text[:-3]
    if not re.fullmatch(r"(?:000|001|002|003|300|301|302|600|601|603|605|688)\d{3}", text):
        raise FreeStockdbError(f"invalid stock code: {value!r}")
    actual_market = "sh" if text.startswith(("60", "68")) else "sz"
    if declared_market is not None and declared_market != actual_market:
        raise FreeStockdbError(f"stock market conflicts with code: {value!r}")
    return text


def _date_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.strftime("%Y%m%d")
    if isinstance(value, date):
        return value.strftime("%Y%m%d")
    text = str(value).strip()
    if len(text) == 8 and text.isdigit():
        try:
            datetime.strptime(text, "%Y%m%d")
        except ValueError as exc:
            raise FreeStockdbError(f"invalid trade date: {value!r}") from exc
        return text
    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        try:
            return datetime.strptime(text, "%Y-%m-%d").strftime("%Y%m%d")
        except ValueError as exc:
            raise FreeStockdbError(f"invalid trade date: {value!r}") from exc
    raise FreeStockdbError(f"trade date must be YYYYMMDD or YYYY-MM-DD: {value!r}")


def _exact_date(trade_date: str, start_date: str, end_date: str) -> str:
    supplied = [_date_text(value) for value in (trade_date, start_date, end_date) if str(value or "").strip()]
    if not supplied:
        raise FreeStockdbError("an exact historical trade_date is required")
    if len(set(supplied)) != 1:
        raise FreeStockdbError("free-stockdb source accepts one exact historical date only")
    return supplied[0]


def _number(row: dict[str, Any], *names: str) -> float | None:
    for name in names:
        value = row.get(name)
        if value is None or value == "":
            continue
        if isinstance(value, bool):
            raise FreeStockdbError(f"invalid boolean {name} in free-stockdb row")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise FreeStockdbError(f"non-numeric {name} in free-stockdb row") from exc
        if not math.isfinite(number):
            raise FreeStockdbError(f"non-finite {name} in free-stockdb row")
        return number
    return None


def _decode_response(response: requests.Response) -> Any:
    response.raise_for_status()
    try:
        return msgpack.unpackb(response.content, raw=False, strict_map_key=False)
    except Exception as exc:
        raise FreeStockdbError("free-stockdb response is not valid MessagePack") from exc


def _row_from_payload(payload: Any) -> dict[str, Any] | None:
    if payload is None or payload == [] or payload == {}:
        return None
    if isinstance(payload, dict):
        # The exact-key endpoint returns one row. Some deployments wrap it in
        # a one-element data/result container; accept those without broadening
        # the query beyond one exact key.
        for key in ("data", "result", "value"):
            if key in payload:
                if not isinstance(payload[key], (dict, list)):
                    raise FreeStockdbError("free-stockdb exact-key response has an unexpected shape")
                return _row_from_payload(payload[key])
        return {str(key): value for key, value in payload.items()}
    if isinstance(payload, list) and len(payload) == 1 and isinstance(payload[0], dict):
        return {str(key): value for key, value in payload[0].items()}
    raise FreeStockdbError("free-stockdb exact-key response has an unexpected shape")


def _query(code: str, trade_date: str, *, session: requests.Session | None = None) -> dict[str, Any] | None:
    return call_provider_api(
        "free_stockdb",
        "quotes.daily",
        lambda: _query_http(code, trade_date, session=session),
    )


def _query_http(code: str, trade_date: str, *, session: requests.Session | None = None) -> dict[str, Any] | None:
    host, port = _endpoint()
    url = f"http://{host}:{port}/"
    params = {"cmd": "get", "t": f"日k:{code}:{trade_date}"}
    response = None
    try:
        response = (session or requests).get(url, params=params, timeout=10)
        row = _row_from_payload(_decode_response(response))
        if row is None:
            _write_empty_response_evidence(url, params, response, code, trade_date)
        return row
    except Exception as exc:
        _write_failure_evidence(url, params, response, code, trade_date, exc)
        raise


def _failure_class(error: Exception) -> str:
    if isinstance(error, requests.HTTPError):
        return "http_error"
    if isinstance(error, requests.RequestException):
        return "transport_error"
    if isinstance(error, FreeStockdbError):
        message = str(error)
        if "not valid MessagePack" in message:
            return "invalid_msgpack"
        if "unexpected shape" in message:
            return "unexpected_payload_shape"
        return "protocol_error"
    return "provider_error"


def _write_failure_evidence(
    requested_url: str,
    request_params: dict[str, str],
    response: Any,
    code: str,
    trade_date: str,
    error: Exception,
) -> Path | None:
    raw = bytes(getattr(response, "content", b"") or b"")
    evidence_root = os.getenv(EVIDENCE_ROOT_ENV, "").strip()
    if not evidence_root:
        return None
    try:
        captured_at = datetime.now(timezone.utc)
        evidence_dir = Path(evidence_root) / captured_at.strftime("%Y%m%dT%H%M%S%fZ")
        evidence_dir.mkdir(parents=True, exist_ok=False)
        raw_path = evidence_dir / "response.raw"
        raw_path.write_bytes(raw)
        headers = getattr(response, "headers", {}) or {}
        manifest = {
            "artifact_type": "free_stockdb_http_failure_evidence",
            "provider": "free_stockdb",
            "capability": "stocks.quotes.daily",
            "requested_url": requested_url,
            "request_params": request_params,
            "code": code,
            "trade_date": trade_date,
            "http_status": getattr(response, "status_code", None) if response is not None else None,
            "content_type": str(headers.get("content-type", "")),
            "response_file": raw_path.name,
            "response_sha256": hashlib.sha256(raw).hexdigest(),
            "failure_class": _failure_class(error),
            "error_type": type(error).__name__,
            "error": str(error),
            "captured_at_utc": captured_at.isoformat(),
        }
        (evidence_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return evidence_dir
    except Exception as evidence_error:
        error.add_note(f"failed to save free-stockdb HTTP evidence: {type(evidence_error).__name__}: {evidence_error}")
        return None


def _write_empty_response_evidence(
    requested_url: str,
    request_params: dict[str, str],
    response: Any,
    code: str,
    trade_date: str,
) -> Path | None:
    """Persist a successful HTTP response that contains no exact-key row.

    The provider contract treats an empty exact key as a valid miss. Keeping
    the raw response and request metadata makes that distinction auditable
    without turning the miss into a provider exception.
    """
    raw = bytes(getattr(response, "content", b"") or b"")
    evidence_root = os.getenv(EVIDENCE_ROOT_ENV, "").strip()
    if not evidence_root:
        return None
    try:
        captured_at = datetime.now(timezone.utc)
        evidence_dir = Path(evidence_root) / captured_at.strftime("%Y%m%dT%H%M%S%fZ")
        evidence_dir.mkdir(parents=True, exist_ok=False)
        raw_path = evidence_dir / "response.raw"
        raw_path.write_bytes(raw)
        headers = getattr(response, "headers", {}) or {}
        manifest = {
            "artifact_type": "free_stockdb_http_empty_response_evidence",
            "provider": "free_stockdb",
            "capability": "stocks.quotes.daily",
            "requested_url": requested_url,
            "request_params": request_params,
            "code": code,
            "trade_date": trade_date,
            "http_status": getattr(response, "status_code", None),
            "content_type": str(headers.get("content-type", "")),
            "response_file": raw_path.name,
            "response_sha256": hashlib.sha256(raw).hexdigest(),
            "result": "source_empty_no_local_data",
            "captured_at_utc": captured_at.isoformat(),
        }
        (evidence_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return evidence_dir
    except Exception:
        return None


def _quote(code: str, trade_date: str, row: dict[str, Any], adjust: str) -> StockQuoteItem:
    if "date" not in row or "code" not in row:
        raise FreeStockdbError("free-stockdb row must include code and date identity")
    if row.get("is_st") not in (None, False, 0, "", "0") or row.get("is_suspended", row.get("suspended")) not in (None, False, 0, "", "0"):
        raise FreeStockdbError("free-stockdb endpoint does not provide verified ST/suspension flags")
    row_date = row["date"]
    actual_date = _date_text(row_date)
    if actual_date != trade_date:
        raise FreeStockdbError(f"free-stockdb row date mismatch for {code}")
    row_code = row["code"]
    if _normalise_code(row_code) != code:
        raise FreeStockdbError(f"free-stockdb row code mismatch for {code}")
    values = {name: _number(row, *names) for name, names in {
        "open": ("open",), "high": ("high",), "low": ("low",), "close": ("close",),
        "pre_close": ("pre_close", "preclose"), "volume": ("volume", "vol"), "amount": ("amount",),
    }.items()}
    if any(values[key] is None for key in ("open", "high", "low", "close", "pre_close", "volume", "amount")):
        raise FreeStockdbError("free-stockdb row is missing required OHLCVA fields")
    if values["volume"] < 0 or values["amount"] < 0:
        raise FreeStockdbError("free-stockdb row volume and amount must be non-negative")
    if not (values["low"] <= min(values["open"], values["close"]) <= max(values["open"], values["close"]) <= values["high"]):
        raise FreeStockdbError("free-stockdb row has invalid OHLC bounds")
    pre_close, volume, amount = values["pre_close"], values["volume"], values["amount"]
    change = _number(row, "change")
    pct_chg = _number(row, "pct_chg", "pct_change")
    if change is None:
        change = values["close"] - values["pre_close"]
    trade_time = trade_date[:4] + "-" + trade_date[4:6] + "-" + trade_date[6:]
    return StockQuoteItem(
        code=code,
        trade_time=trade_time,
        freq=DAILY_FREQ,
        open=values["open"], high=values["high"], low=values["low"], close=values["close"],
        pre_close=pre_close, change=change, pct_chg=pct_chg,
        volume=volume, amount=amount,
        adjust="none",
        is_suspended=False,
        is_st=False,
    )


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
    """Return exact-date daily rows for explicitly requested stock codes.

    This intentionally does not implement ranges, latest-date discovery,
    weekly/monthly bars, intraday data, or a native free-stockdb SDK import.
    A missing exact key is an empty result for that code; transport/decoding
    failures remain errors so the runtime can distinguish them from a miss.
    """
    del start_time, end_time
    if freq != DAILY_FREQ:
        return []
    if not codes:
        return []
    if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count < 0):
        raise FreeStockdbError("count must be a non-negative integer")
    if adjust not in {"", "none"}:
        raise FreeStockdbError("free-stockdb supports unadjusted daily quotes only")
    exact_date = _exact_date(trade_date, start_date, end_date)
    items: list[StockQuoteItem] = []
    for raw_code in codes:
        code = _normalise_code(raw_code)
        row = _query(code, exact_date)
        if row is not None:
            items.append(_quote(code, exact_date, row, adjust))
    return items[:count] if count is not None else items

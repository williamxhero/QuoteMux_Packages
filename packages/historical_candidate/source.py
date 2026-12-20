"""Explicitly configured historical candidate reader for development and backtests."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from platform_models import AdjFactorItem, IndexQuoteItem, StockDailyBasicItem, StockDailyMarketValueItem, StockDailyValuationItem, StockMoneyFlowItem

_SH = ("600", "601", "603", "605", "688")
_SZ = ("000", "001", "002", "003", "300", "301", "302")
_CODE = re.compile(r"^[0-9]{6}$")
_INDEX_CANDIDATE_DIR = "000300-akshare-2016-2021"


class HistoricalCandidateUnavailable(RuntimeError):
    """The explicitly configured candidate archive is unavailable or invalid."""


def _in_scope(market: str, code: str) -> bool:
    if market == "SHSE":
        return code.startswith(_SH)
    if market == "SZSE":
        return code.startswith(_SZ)
    return False


def _candidate_file() -> Path:
    raw = os.getenv("QUOTEMUX_HISTORICAL_CANDIDATE_ROOT", "").strip()
    if not raw:
        raise HistoricalCandidateUnavailable(
            "historical candidate provider requires QUOTEMUX_HISTORICAL_CANDIDATE_ROOT"
        )
    root = Path(raw).expanduser()
    if not root.is_absolute():
        raise HistoricalCandidateUnavailable("QUOTEMUX_HISTORICAL_CANDIDATE_ROOT must be absolute")
    path = root if root.is_file() else root / "merged-candidate-v2" / "rows.json"
    if not path.is_file():
        raise HistoricalCandidateUnavailable(f"candidate rows file is unavailable: {path}")
    return path


def _index_candidate_file() -> Path:
    """Resolve the explicit index archive without changing formal source order."""
    raw = os.getenv("QUOTEMUX_HISTORICAL_INDEX_CANDIDATE_ROOT", "").strip()
    if not raw:
        raw = os.getenv("QUOTEMUX_HISTORICAL_CANDIDATE_ROOT", "").strip()
    if not raw:
        raise HistoricalCandidateUnavailable(
            "historical index candidate provider requires QUOTEMUX_HISTORICAL_INDEX_CANDIDATE_ROOT"
        )
    root = Path(raw).expanduser()
    if not root.is_absolute():
        raise HistoricalCandidateUnavailable("historical index candidate root must be absolute")
    candidates = [
        root if root.is_file() else root / "rows.json",
        root / "indexes" / _INDEX_CANDIDATE_DIR / "rows.json",
        root / _INDEX_CANDIDATE_DIR / "rows.json",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise HistoricalCandidateUnavailable(f"index candidate rows file is unavailable: {candidates[0]}")


def _load_index_rows(path: Path) -> list[dict[str, Any]]:
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    manifest_path = path.with_name("manifest.json")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HistoricalCandidateUnavailable("index candidate manifest is invalid") from exc
    expected_digest = manifest.get("rows_sha256") if isinstance(manifest, dict) else None
    if isinstance(expected_digest, str) and expected_digest != digest:
        raise HistoricalCandidateUnavailable(
            f"index candidate rows SHA-256 disagrees expected={expected_digest} actual={digest}"
        )
    if manifest.get("index_code") != "000300" or manifest.get("formal_admission") is not False:
        raise HistoricalCandidateUnavailable("index candidate manifest is outside the explicit 000300 candidate contract")
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HistoricalCandidateUnavailable(f"index candidate rows JSON is invalid sha256={digest}") from exc
    if not isinstance(payload, list):
        raise HistoricalCandidateUnavailable(f"index candidate rows must be an array sha256={digest}")
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for raw in payload:
        if not isinstance(raw, dict):
            raise HistoricalCandidateUnavailable(f"index candidate row is not an object sha256={digest}")
        index_code = str(raw.get("index_code", ""))
        trade_time = str(raw.get("trade_time", ""))[:10]
        if index_code != "000300" or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", trade_time) or raw.get("freq") != "1d":
            continue
        key = (index_code, trade_time, "1d")
        if key in seen:
            raise HistoricalCandidateUnavailable(f"duplicate index candidate key {key} sha256={digest}")
        seen.add(key)
        rows.append({**raw, "trade_time": trade_time})
    return sorted(rows, key=lambda row: row["trade_time"])


def _normalise_index_code(value: object) -> str:
    text = str(value).strip().upper()
    if "." in text:
        left, right = text.split(".", 1)
        if left in {"SHSE", "SZSE", "BJSE", "SH", "SZ"}:
            text = right
        else:
            text = left
    if text != "000300":
        raise HistoricalCandidateUnavailable(f"index candidate archive only supports 000300: {value!r}")
    return text


def _iso_date(value: object) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    if len(text) == 8 and text.isdigit():
        return f"{text[:4]}-{text[4:6]}-{text[6:]}"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return text
    raise HistoricalCandidateUnavailable(f"index candidate date must be YYYY-MM-DD or YYYYMMDD: {value!r}")


def _adj_factor_candidate_file() -> Path:
    raw = os.getenv("QUOTEMUX_HISTORICAL_ADJ_FACTOR_ROOT", "").strip()
    if not raw:
        raise HistoricalCandidateUnavailable(
            "historical adjustment-factor provider requires QUOTEMUX_HISTORICAL_ADJ_FACTOR_ROOT"
        )
    root = Path(raw).expanduser()
    if not root.is_absolute():
        raise HistoricalCandidateUnavailable("historical adjustment-factor root must be absolute")
    candidates = [root if root.is_file() else root / "rows.json"]
    for path in candidates:
        if path.is_file():
            return path
    raise HistoricalCandidateUnavailable(f"adjustment-factor candidate rows file is unavailable: {candidates[0]}")


def _load_adj_factor_rows(path: Path) -> list[dict[str, Any]]:
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    manifest_path = path.with_name("manifest.json")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HistoricalCandidateUnavailable("adjustment-factor candidate manifest is invalid") from exc
    expected_digest = manifest.get("rows_sha256") if isinstance(manifest, dict) else None
    if isinstance(expected_digest, str) and expected_digest != digest:
        raise HistoricalCandidateUnavailable(
            f"adjustment-factor rows SHA-256 disagrees expected={expected_digest} actual={digest}"
        )
    if not isinstance(manifest, dict) or manifest.get("formal_admission") is not False:
        raise HistoricalCandidateUnavailable("adjustment-factor candidate manifest must remain non-formal")
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HistoricalCandidateUnavailable(f"adjustment-factor candidate rows JSON is invalid sha256={digest}") from exc
    if not isinstance(payload, list):
        raise HistoricalCandidateUnavailable(f"adjustment-factor candidate rows must be an array sha256={digest}")
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for raw in payload:
        if not isinstance(raw, dict):
            raise HistoricalCandidateUnavailable(f"adjustment-factor candidate row is not an object sha256={digest}")
        code = str(raw.get("code", ""))
        trade_date = _iso_date(raw.get("trade_date"))
        if not _CODE.fullmatch(code) or not any(code.startswith(prefix) for prefix in (*_SH, *_SZ)):
            continue
        key = (code, trade_date)
        if key in seen:
            raise HistoricalCandidateUnavailable(f"duplicate adjustment-factor candidate key {key} sha256={digest}")
        seen.add(key)
        rows.append({**raw, "trade_date": trade_date})
    return sorted(rows, key=lambda row: (row["code"], row["trade_date"]))


def _load_rows(path: Path, trade_date: str) -> list[dict[str, Any]]:
    data = path.read_bytes()
    # Keep a stable content identity in the error context for audit logs.
    digest = hashlib.sha256(data).hexdigest()
    manifest_path = path.with_name("manifest.json")
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HistoricalCandidateUnavailable("candidate manifest is invalid") from exc
        expected_digest = manifest.get("rows_sha256") if isinstance(manifest, dict) else None
        if isinstance(expected_digest, str) and expected_digest != digest:
            raise HistoricalCandidateUnavailable(
                f"candidate rows SHA-256 disagrees expected={expected_digest} actual={digest}"
            )
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HistoricalCandidateUnavailable(f"candidate rows JSON is invalid sha256={digest}") from exc
    if not isinstance(payload, list):
        raise HistoricalCandidateUnavailable(f"candidate rows must be an array sha256={digest}")
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for raw in payload:
        if not isinstance(raw, dict):
            raise HistoricalCandidateUnavailable(f"candidate row is not an object sha256={digest}")
        market, code = str(raw.get("market", "")).upper(), str(raw.get("code", ""))
        if raw.get("trade_date") != trade_date or market not in {"SHSE", "SZSE"} or not _CODE.fullmatch(code) or not _in_scope(market, code):
            continue
        key = (market, code)
        if key in seen:
            raise HistoricalCandidateUnavailable(f"duplicate candidate key {market}.{code} sha256={digest}")
        seen.add(key)
        rows.append(raw)
    return rows


def _requested_codes(code: str, codes: str) -> set[str] | None:
    values = [code] if code else [item for item in codes.split(",") if item]
    if not values:
        return None
    result: set[str] = set()
    for value in values:
        normalized = str(value).strip().upper().removesuffix(".SH").removesuffix(".SZ")
        if not _CODE.fullmatch(normalized):
            raise HistoricalCandidateUnavailable(f"candidate request code is invalid: {value}")
        result.add(normalized)
    return result


def _indicator_rows(code: str, codes: str, trade_date: str, start_date: str, end_date: str) -> list[dict[str, Any]]:
    path = _candidate_file()
    if trade_date:
        actual_date = trade_date
    else:
        manifest_path = path.with_name("manifest.json")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HistoricalCandidateUnavailable("candidate manifest is invalid") from exc
        actual_date = str(manifest.get("trade_date", "")) if isinstance(manifest, dict) else ""
    if not actual_date or (start_date and actual_date < start_date) or (end_date and actual_date > end_date):
        return []
    selected = _requested_codes(code, codes)
    rows = _load_rows(path, actual_date)
    return [row for row in rows if selected is None or row["code"] in selected]


def _candidate_value(row: dict[str, Any], *names: str) -> Any:
    """Read a normalized value, falling back to preserved per-source cells."""
    for name in names:
        if row.get(name) is not None:
            return row[name]
    sources = row.get("candidate_sources")
    if isinstance(sources, dict):
        for source in sources.values():
            if isinstance(source, dict):
                for name in names:
                    if source.get(name) is not None:
                        return source[name]
    return None


def get_stock_money_flow_snapshot(trade_date: str, view: str) -> list[StockMoneyFlowItem]:
    """Return explicitly configured partial candidate rows, never formal facts."""
    actual_view = view or "main"
    rows = _load_rows(_candidate_file(), trade_date)
    return [
        StockMoneyFlowItem(
            code=str(row["code"]),
            trade_date=trade_date,
            view=actual_view,
            main_inflow=row.get("main_inflow"),
            main_outflow=row.get("main_outflow"),
            net_inflow=row.get("net_inflow"),
            active_buy_amount=row.get("active_buy_amount"),
        )
        for row in sorted(rows, key=lambda item: (str(item["code"]), str(item.get("market", ""))))
    ]


def get_index_quotes(
    index_codes: list[str],
    freq: str,
    trade_date: str,
    start_date: str,
    end_date: str,
    count: int | None,
) -> list[IndexQuoteItem]:
    """Read the explicitly captured 000300 index archive for development only."""
    if freq != "1d" or not index_codes:
        return []
    requested = {_normalise_index_code(value) for value in index_codes}
    if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count < 0):
        raise HistoricalCandidateUnavailable("index candidate count must be a non-negative integer")
    start = _iso_date(trade_date or start_date)
    end = _iso_date(trade_date or end_date or start_date)
    if not start or not end or start > end:
        return []
    rows = _load_index_rows(_index_candidate_file())
    selected = [row for row in rows if row["index_code"] in requested and start <= row["trade_time"] <= end]
    if count:
        selected = selected[-count:]
    return [
        IndexQuoteItem(
            index_code=row["index_code"],
            trade_time=row["trade_time"],
            freq="1d",
            open=row.get("open"),
            high=row.get("high"),
            low=row.get("low"),
            close=row.get("close"),
            pre_close=row.get("pre_close"),
            change=row.get("change"),
            pct_chg=row.get("pct_chg"),
            volume=row.get("volume"),
            amount=row.get("amount"),
        )
        for row in selected
    ]


def get_adj_factors(code: str, start_date: str, end_date: str, base_date: str) -> list[AdjFactorItem]:
    """Return explicitly configured adjustment-factor candidates for development."""
    del base_date
    normalized_code = str(code).strip().upper().removesuffix(".SH").removesuffix(".SZ")
    if not _CODE.fullmatch(normalized_code) or not any(normalized_code.startswith(prefix) for prefix in (*_SH, *_SZ)):
        return []
    start = _iso_date(start_date) if start_date else "0000-01-01"
    end = _iso_date(end_date) if end_date else "9999-12-31"
    if start > end:
        return []
    return [
        AdjFactorItem(code=normalized_code, trade_date=row["trade_date"].replace("-", ""), adj_factor=row.get("adj_factor"))
        for row in _load_adj_factor_rows(_adj_factor_candidate_file())
        if row["code"] == normalized_code and start <= row["trade_date"] <= end
    ]


def get_stock_daily_basic(code: str, codes: str, trade_date: str, start_date: str, end_date: str) -> list[StockDailyBasicItem]:
    return [
        StockDailyBasicItem(code=row["code"], trade_date=str(row.get("trade_date") or trade_date or start_date or end_date),
                            turnover_rate=row.get("turnover_rate"), total_share=row.get("total_share"),
                            float_share=row.get("float_share"), free_share=row.get("free_share"))
        for row in _indicator_rows(code, codes, trade_date, start_date, end_date)
    ]


def get_stock_daily_valuation(code: str, codes: str, trade_date: str, start_date: str, end_date: str) -> list[StockDailyValuationItem]:
    return [
        StockDailyValuationItem(code=row["code"], trade_date=str(row.get("trade_date") or trade_date or start_date or end_date),
                                pe=_candidate_value(row, "pe", "pe_ttm"),
                                pb=_candidate_value(row, "pb", "pb_mrq"),
                                dv_ratio=row.get("dv_ratio"), dv_ttm=row.get("dv_ttm"))
        for row in _indicator_rows(code, codes, trade_date, start_date, end_date)
    ]


def get_stock_daily_market_value(code: str, codes: str, trade_date: str, start_date: str, end_date: str) -> list[StockDailyMarketValueItem]:
    return [
        StockDailyMarketValueItem(code=row["code"], trade_date=str(row.get("trade_date") or trade_date or start_date or end_date),
                                  total_mv=row.get("total_mv"), float_mv=row.get("float_mv"),
                                  free_mv=row.get("free_mv"))
        for row in _indicator_rows(code, codes, trade_date, start_date, end_date)
    ]

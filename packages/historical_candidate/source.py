"""Explicitly configured historical candidate reader for development and backtests."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from platform_models import (
    AdjFactorItem,
    IndexQuoteItem,
    StockDailyBasicItem,
    StockDailyMarketValueItem,
    StockDailyValuationItem,
    StockMoneyFlowItem,
    StockMoneyFlowSourceNativeItem,
    StockDividendSourceNativeItem,
    StockVolumeRatioSourceNativeItem,
    StockPytdxFinanceInfoItem,
    StockPytdxXdxrItem,
    StockQuoteItem,
    StockTransactionItem,
)

_SH = ("600", "601", "603", "605", "688")
_SZ = ("000", "001", "002", "003", "300", "301", "302")
_CODE = re.compile(r"^[0-9]{6}$")
_INDEX_CANDIDATE_DIRS = (
    "000300-akshare-2016-2026",
    "000300-akshare-2016-2021",
)


class HistoricalCandidateUnavailable(RuntimeError):
    """The explicitly configured candidate archive is unavailable or invalid."""


def _finite_nonnegative(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)) and float(value) >= 0


def _finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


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
    if root.is_symlink():
        raise HistoricalCandidateUnavailable("historical candidate root must not be a symlink")
    path = root if root.is_file() else root / "merged-candidate-v2" / "rows.json"
    if path.is_symlink() or not path.is_file():
        raise HistoricalCandidateUnavailable(f"candidate rows file is unavailable: {path}")
    return path


def _dividend_candidate_file() -> Path:
    raw = os.getenv("QUOTEMUX_HISTORICAL_DIVIDEND_CANDIDATE_ROOT", "").strip()
    if not raw:
        raise HistoricalCandidateUnavailable(
            "historical dividend candidate provider requires QUOTEMUX_HISTORICAL_DIVIDEND_CANDIDATE_ROOT"
        )
    root = Path(raw).expanduser()
    if not root.is_absolute():
        raise HistoricalCandidateUnavailable("QUOTEMUX_HISTORICAL_DIVIDEND_CANDIDATE_ROOT must be absolute")
    if root.is_symlink():
        raise HistoricalCandidateUnavailable("historical dividend candidate root must not be a symlink")
    if root.is_file():
        if root.is_symlink():
            raise HistoricalCandidateUnavailable("historical dividend candidate file must not be a symlink")
        return root
    candidates = sorted(root.glob("observations-*.json"))
    candidates = [path for path in candidates if not path.is_symlink() and path.is_file()]
    if not candidates:
        raise HistoricalCandidateUnavailable(f"dividend candidate aggregate is unavailable: {root}")
    return candidates[-1]


def _volume_ratio_candidate_file() -> Path:
    raw = os.getenv("QUOTEMUX_HISTORICAL_VOLUME_RATIO_CANDIDATE_ROOT", "").strip()
    if not raw:
        raise HistoricalCandidateUnavailable(
            "historical volume-ratio candidate provider requires QUOTEMUX_HISTORICAL_VOLUME_RATIO_CANDIDATE_ROOT"
        )
    root = Path(raw).expanduser()
    if not root.is_absolute():
        raise HistoricalCandidateUnavailable("QUOTEMUX_HISTORICAL_VOLUME_RATIO_CANDIDATE_ROOT must be absolute")
    if root.is_symlink():
        raise HistoricalCandidateUnavailable("historical volume-ratio candidate root must not be a symlink")
    if root.is_file():
        if root.is_symlink():
            raise HistoricalCandidateUnavailable("historical volume-ratio candidate file must not be a symlink")
        return root
    candidates = sorted(root.glob("observations-*.json"))
    candidates = [path for path in candidates if not path.is_symlink() and path.is_file()]
    if not candidates:
        path = root / "rows.json"
        if not path.is_symlink() and path.is_file():
            return path
        raise HistoricalCandidateUnavailable(f"volume-ratio candidate archive is unavailable: {root}")
    return candidates[-1]


def _suspension_status_candidate_files() -> tuple[Path, Path]:
    raw = os.getenv("QUOTEMUX_HISTORICAL_SUSPENSION_STATUS_CANDIDATE_ROOT", "").strip()
    if not raw:
        raise HistoricalCandidateUnavailable(
            "historical suspension-status candidate requires "
            "QUOTEMUX_HISTORICAL_SUSPENSION_STATUS_CANDIDATE_ROOT"
        )
    root = Path(raw).expanduser()
    if not root.is_absolute():
        raise HistoricalCandidateUnavailable("suspension-status candidate root must be absolute")
    if root.is_symlink():
        raise HistoricalCandidateUnavailable("suspension-status candidate root must not be a symlink")
    panel = root if root.is_file() else root / "rows.csv"
    sidecar = panel.with_suffix(".json")
    if panel.is_symlink() or sidecar.is_symlink() or not panel.is_file() or not sidecar.is_file():
        raise HistoricalCandidateUnavailable("suspension-status candidate panel or sidecar is unavailable")
    return panel, sidecar


def get_stock_suspension_status_source_native_snapshot(
    trade_date: str,
    code: str = "",
    codes: str = "",
) -> list[dict[str, Any]]:
    """Read an explicit, hashed Baostock status panel for offline research only."""
    actual_date = _iso_date(trade_date)
    if not actual_date:
        return []
    try:
        date.fromisoformat(actual_date)
    except ValueError as exc:
        raise HistoricalCandidateUnavailable("suspension-status candidate date is invalid") from exc
    requested = _requested_codes(code, codes)
    if requested is not None:
        for item in requested:
            if not _in_scope("SHSE" if item.startswith(_SH) else "SZSE", item):
                raise HistoricalCandidateUnavailable(f"suspension-status code is out of scope: {item}")
    panel, sidecar = _suspension_status_candidate_files()
    try:
        manifest = json.loads(sidecar.read_text(encoding="utf-8"))
        raw = panel.read_bytes()
        expected_panel = hashlib.sha256(raw).hexdigest()
        if (not isinstance(manifest, dict)
                or manifest.get("source") != "baostock.query_history_k_data_plus"
                or manifest.get("formal_admission") is not False
                or manifest.get("production_write") is not False
                or manifest.get("panel_sha256") != expected_panel):
            raise HistoricalCandidateUnavailable("suspension-status candidate manifest or SHA-256 is invalid")
        text = raw.decode("utf-8-sig")
        lines = text.splitlines()
        if not lines:
            raise HistoricalCandidateUnavailable("suspension-status candidate panel is empty")
        expected_header = ["trade_date", "market", "code", "daily_suspended", "history_matched",
                           "baostock_tradestatus", "state", "source_path", "fetched_utc"]
        import csv
        reader = csv.DictReader(lines)
        if reader.fieldnames != expected_header:
            raise HistoricalCandidateUnavailable("suspension-status candidate panel header is invalid")
        result = []
        seen = set()
        selected_symbols = set()
        for row in reader:
            day, market, symbol = row["trade_date"], row["market"], row["code"]
            key = (market, symbol, day)
            if key in seen:
                raise HistoricalCandidateUnavailable("suspension-status candidate has duplicate security/date")
            seen.add(key)
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
                raise HistoricalCandidateUnavailable("suspension-status candidate date is invalid")
            try:
                date.fromisoformat(day)
            except ValueError as exc:
                raise HistoricalCandidateUnavailable("suspension-status candidate date is invalid") from exc
            if not _CODE.fullmatch(symbol) or not _in_scope(market, symbol):
                raise HistoricalCandidateUnavailable("suspension-status candidate identity is out of scope")
            if (market == "SHSE") != symbol.startswith(_SH) or (market == "SZSE") != symbol.startswith(_SZ):
                raise HistoricalCandidateUnavailable("suspension-status candidate market conflicts with code")
            status = row["baostock_tradestatus"]
            state = row["state"]
            if state == "suspended" and status != "0" or state == "trading" and status != "1":
                raise HistoricalCandidateUnavailable("suspension-status candidate state disagrees with raw status")
            if state not in {"suspended", "trading", "pending", "failed", "empty", "date_miss", "unknown"}:
                raise HistoricalCandidateUnavailable("suspension-status candidate state is invalid")
            if status and status not in {"0", "1"}:
                raise HistoricalCandidateUnavailable("suspension-status candidate raw status is invalid")
            if day != actual_date or requested is not None and symbol not in requested:
                continue
            selected_symbols.add(symbol)
            result.append({
                "market": market, "code": symbol, "trade_date": day,
                "baostock_tradestatus": status or None,
                "candidate_suspended": (status == "0") if status else None,
                "candidate_status": state,
                "source": "baostock.query_history_k_data_plus",
                "version": manifest.get("version", "00.9.30"),
                "fetched_utc": row["fetched_utc"] or None,
                "formal_admission": False, "production_write": False,
            })
        if requested is not None:
            for symbol in sorted(requested - selected_symbols):
                market = "SHSE" if symbol.startswith(_SH) else "SZSE"
                result.append({
                    "market": market, "code": symbol, "trade_date": actual_date,
                    "baostock_tradestatus": None, "candidate_suspended": None,
                    "candidate_status": "not_in_panel",
                    "source": "baostock.query_history_k_data_plus",
                    "version": manifest.get("version", "00.9.30"),
                    "fetched_utc": None, "formal_admission": False, "production_write": False,
                })
        return sorted(result, key=lambda row: row["code"])
    except HistoricalCandidateUnavailable:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise HistoricalCandidateUnavailable("suspension-status candidate archive is invalid") from exc


def _pytdx_candidate_file(env_name: str, default_name: str) -> Path:
    raw = os.getenv(env_name, "").strip()
    if not raw:
        raise HistoricalCandidateUnavailable(f"historical PyTDX candidate provider requires {env_name}")
    root = Path(raw).expanduser()
    if not root.is_absolute():
        raise HistoricalCandidateUnavailable(f"{env_name} must be absolute")
    if root.is_symlink():
        raise HistoricalCandidateUnavailable(f"{env_name} root must not be a symlink")
    path = root if root.is_file() else root / default_name
    if path.is_symlink() or not path.is_file():
        raise HistoricalCandidateUnavailable(f"PyTDX candidate rows file is unavailable: {path}")
    return path


def _load_pytdx_rows(path: Path, manifest_name: str, digest_field: str = "rows_sha256") -> list[dict[str, Any]]:
    if path.is_symlink() or not path.is_file():
        raise HistoricalCandidateUnavailable("PyTDX candidate rows file is not regular")
    data = path.read_bytes()
    manifest_path = path.with_name(manifest_name)
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise HistoricalCandidateUnavailable("PyTDX candidate manifest is not regular")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        payload = json.loads(data.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HistoricalCandidateUnavailable("PyTDX candidate archive is invalid") from exc
    if not isinstance(manifest, dict) or manifest.get("formal_admission") is not False or manifest.get("production_write") is not False:
        raise HistoricalCandidateUnavailable("PyTDX candidate archive must remain non-formal and production-free")
    expected_digest = manifest.get(digest_field)
    actual_digest = hashlib.sha256(data).hexdigest()
    if not isinstance(expected_digest, str) or expected_digest != actual_digest:
        raise HistoricalCandidateUnavailable(
            f"PyTDX candidate rows SHA-256 disagrees expected={expected_digest} actual={actual_digest}"
        )
    if not isinstance(payload, list) or not all(isinstance(row, dict) for row in payload):
        raise HistoricalCandidateUnavailable("PyTDX candidate rows must be an array of objects")
    return payload


def _daily_candidate_root() -> Path:
    raw = os.getenv("QUOTEMUX_HISTORICAL_DAILY_CANDIDATE_ROOT", "").strip()
    if not raw:
        raise HistoricalCandidateUnavailable(
            "historical daily candidate provider requires QUOTEMUX_HISTORICAL_DAILY_CANDIDATE_ROOT"
        )
    root = Path(raw).expanduser()
    if not root.is_absolute():
        raise HistoricalCandidateUnavailable("QUOTEMUX_HISTORICAL_DAILY_CANDIDATE_ROOT must be absolute")
    if root.is_symlink():
        raise HistoricalCandidateUnavailable("historical daily candidate root must not be a symlink")
    return root


def _daily_candidate_file() -> Path:
    root = _daily_candidate_root()
    path = root if root.is_file() else root / "rows.json"
    if path.is_symlink() or not path.is_file():
        raise HistoricalCandidateUnavailable(f"daily candidate rows file is unavailable: {path}")
    return path


def _daily_candidate_file_for_date(trade_date: str) -> Path | None:
    """Resolve either a single-date archive or a date-partitioned batch root."""
    root = _daily_candidate_root()
    if root.is_file() and not root.is_symlink():
        return root
    single = root / "rows.json"
    if not single.is_symlink() and single.is_file():
        return single
    normalized = _iso_date(trade_date)
    if not normalized:
        return None
    for directory_name in (normalized, normalized.replace("-", "")):
        path = root / directory_name / "rows.json"
        if not path.is_symlink() and path.is_file():
            return path
    return None


def _intraday_candidate_file() -> Path:
    raw = os.getenv("QUOTEMUX_HISTORICAL_INTRADAY_CANDIDATE_ROOT", "").strip()
    if not raw:
        raise HistoricalCandidateUnavailable(
            "historical intraday candidate provider requires QUOTEMUX_HISTORICAL_INTRADAY_CANDIDATE_ROOT"
        )
    root = Path(raw).expanduser()
    if not root.is_absolute():
        raise HistoricalCandidateUnavailable("historical intraday candidate root must be absolute")
    if root.is_symlink():
        raise HistoricalCandidateUnavailable("historical intraday candidate root must not be a symlink")
    path = root if root.is_file() else root / "rows.json"
    if path.is_symlink() or not path.is_file():
        raise HistoricalCandidateUnavailable(f"intraday candidate rows file is unavailable: {path}")
    return path


def _load_intraday_rows(path: Path, trade_date: str, freq: str) -> list[dict[str, Any]]:
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    manifest_path = path.with_name("manifest.json")
    if manifest_path.is_symlink():
        raise HistoricalCandidateUnavailable("intraday candidate manifest must not be a symlink")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HistoricalCandidateUnavailable("intraday candidate manifest is invalid") from exc
    if not isinstance(manifest, dict) or manifest.get("formal_admission") is not False or manifest.get("production_write") is not False:
        raise HistoricalCandidateUnavailable("intraday candidate manifest must remain non-formal and production-free")
    if manifest.get("frequency") != freq:
        raise HistoricalCandidateUnavailable(f"intraday candidate frequency is not {freq!r}")
    expected_digest = manifest.get("rows_sha256")
    if not isinstance(expected_digest, str) or expected_digest != digest:
        raise HistoricalCandidateUnavailable(f"intraday candidate rows SHA-256 disagrees expected={expected_digest} actual={digest}")
    normalized_date = _iso_date(trade_date)
    if _iso_date(manifest.get("target_trade_date")) != normalized_date:
        return []
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HistoricalCandidateUnavailable(f"intraday candidate rows JSON is invalid sha256={digest}") from exc
    if not isinstance(payload, list):
        raise HistoricalCandidateUnavailable(f"intraday candidate rows must be an array sha256={digest}")
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for raw in payload:
        if not isinstance(raw, dict):
            raise HistoricalCandidateUnavailable(f"intraday candidate row is not an object sha256={digest}")
        market, code = str(raw.get("market", "")).upper(), str(raw.get("code", ""))
        row_date, row_freq = _iso_date(raw.get("trade_date")), str(raw.get("freq", ""))
        trade_time = str(raw.get("trade_time", ""))
        if market not in {"SHSE", "SZSE"} or not _CODE.fullmatch(code) or not _in_scope(market, code):
            raise HistoricalCandidateUnavailable(f"intraday candidate row is outside SH/SZ scope: {market}.{code}")
        if row_date != normalized_date or row_freq != freq or not re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", trade_time):
            raise HistoricalCandidateUnavailable(f"intraday candidate row has invalid date/time/frequency: {code}.{trade_time}")
        key = (market, code, trade_time)
        if key in seen:
            raise HistoricalCandidateUnavailable(f"duplicate intraday candidate key {key} sha256={digest}")
        seen.add(key)
        for field in ("open", "high", "low", "close", "volume", "amount"):
            if not _finite_nonnegative(raw.get(field)):
                raise HistoricalCandidateUnavailable(f"intraday candidate row has invalid {field}: {key}")
        rows.append(raw)
    return sorted(rows, key=lambda row: (row["code"], row["trade_time"]))


def _load_daily_rows(path: Path, trade_date: str) -> list[dict[str, Any]]:
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    manifest_path = path.with_name("manifest.json")
    if manifest_path.is_symlink():
        raise HistoricalCandidateUnavailable("daily candidate manifest must not be a symlink")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HistoricalCandidateUnavailable("daily candidate manifest is invalid") from exc
    if (
        not isinstance(manifest, dict)
        or manifest.get("formal_admission") is not False
        or manifest.get("production_write") is not False
    ):
        raise HistoricalCandidateUnavailable("daily candidate manifest must remain non-formal and production-free")
    expected_digest = manifest.get("rows_sha256")
    if not isinstance(expected_digest, str) or expected_digest != digest:
        raise HistoricalCandidateUnavailable(
            f"daily candidate rows SHA-256 disagrees expected={expected_digest} actual={digest}"
        )
    normalized_date = _iso_date(trade_date)
    if str(manifest.get("target_trade_date", "")).replace("-", "") != normalized_date.replace("-", ""):
        return []
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HistoricalCandidateUnavailable(f"daily candidate rows JSON is invalid sha256={digest}") from exc
    if not isinstance(payload, list):
        raise HistoricalCandidateUnavailable(f"daily candidate rows must be an array sha256={digest}")
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for raw in payload:
        if not isinstance(raw, dict):
            raise HistoricalCandidateUnavailable(f"daily candidate row is not an object sha256={digest}")
        market, code = str(raw.get("market", "")).upper(), str(raw.get("code", ""))
        market = {"SH": "SHSE", "SZ": "SZSE"}.get(market, market)
        row_date = _iso_date(raw.get("trade_date"))
        if row_date != normalized_date or not _in_scope(market, code):
            raise HistoricalCandidateUnavailable(f"daily candidate row is outside the requested scope: {market}.{code}")
        key = (market, code, row_date)
        if key in seen:
            raise HistoricalCandidateUnavailable(f"duplicate daily candidate key {key} sha256={digest}")
        seen.add(key)
        for field in ("open", "high", "low", "close", "pre_close", "volume", "amount"):
            value = raw.get(field)
            if not _finite_nonnegative(value):
                raise HistoricalCandidateUnavailable(f"daily candidate row has invalid {field}: {key}")
            if field in {"open", "high", "low", "close", "pre_close"} and float(value) <= 0:
                raise HistoricalCandidateUnavailable(f"daily candidate row has non-positive {field}: {key}")
        if float(raw["high"]) < max(float(raw["open"]), float(raw["low"]), float(raw["close"])):
            raise HistoricalCandidateUnavailable(f"daily candidate row high is below OHLC: {key}")
        if float(raw["low"]) > min(float(raw["open"]), float(raw["high"]), float(raw["close"])):
            raise HistoricalCandidateUnavailable(f"daily candidate row low is above OHLC: {key}")
        rows.append(raw)
    return rows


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
    if root.is_symlink():
        raise HistoricalCandidateUnavailable("historical index candidate root must not be a symlink")
    candidates = [root if root.is_file() else root / "rows.json"]
    for candidate_dir in _INDEX_CANDIDATE_DIRS:
        candidates.extend(
            (
                root / "indexes" / candidate_dir / "rows.json",
                root / candidate_dir / "rows.json",
            )
        )
    for path in candidates:
        if not path.is_symlink() and path.is_file():
            return path
    raise HistoricalCandidateUnavailable(f"index candidate rows file is unavailable: {candidates[0]}")


def _load_index_rows(path: Path) -> list[dict[str, Any]]:
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    manifest_path = path.with_name("manifest.json")
    if manifest_path.is_symlink():
        raise HistoricalCandidateUnavailable("index candidate manifest must not be a symlink")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HistoricalCandidateUnavailable("index candidate manifest is invalid") from exc
    expected_digest = manifest.get("rows_sha256") if isinstance(manifest, dict) else None
    if isinstance(expected_digest, str) and expected_digest != digest:
        raise HistoricalCandidateUnavailable(
            f"index candidate rows SHA-256 disagrees expected={expected_digest} actual={digest}"
        )
    if (
        manifest.get("index_code") != "000300"
        or manifest.get("formal_admission") is not False
        or manifest.get("production_write") is not False
    ):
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
        if index_code != "000300":
            raise HistoricalCandidateUnavailable(
                f"index candidate row has unexpected index_code {index_code!r}"
            )
        if raw.get("freq") != "1d":
            raise HistoricalCandidateUnavailable(
                f"index candidate row has unexpected frequency {raw.get('freq')!r}"
            )
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", trade_time):
            raise HistoricalCandidateUnavailable(
                f"index candidate row has invalid trade_time {trade_time!r}"
            )
        key = (index_code, trade_time, "1d")
        for field in ("open", "high", "low", "close", "pre_close", "volume", "amount"):
            value = raw.get(field)
            if value is not None and not _finite_nonnegative(value):
                raise HistoricalCandidateUnavailable(
                    f"index candidate row has invalid {field}: {key}"
                )
        for field in ("change", "pct_chg"):
            value = raw.get(field)
            if value is not None and not _finite_number(value):
                raise HistoricalCandidateUnavailable(
                    f"index candidate row has invalid {field}: {key}"
                )
        ohlc = [raw.get(field) for field in ("open", "high", "low", "close")]
        if all(value is not None for value in ohlc):
            if float(raw["high"]) < max(float(value) for value in ohlc):
                raise HistoricalCandidateUnavailable(
                    f"index candidate row high is below OHLC: {(index_code, trade_time, '1d')}"
                )
            if float(raw["low"]) > min(float(value) for value in ohlc):
                raise HistoricalCandidateUnavailable(
                    f"index candidate row low is above OHLC: {(index_code, trade_time, '1d')}"
                )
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
    if root.is_symlink():
        raise HistoricalCandidateUnavailable("historical adjustment-factor root must not be a symlink")
    candidates = [root if root.is_file() else root / "rows.json"]
    for path in candidates:
        if not path.is_symlink() and path.is_file():
            return path
    raise HistoricalCandidateUnavailable(f"adjustment-factor candidate rows file is unavailable: {candidates[0]}")


def _transaction_candidate_file() -> Path:
    raw = os.getenv("QUOTEMUX_HISTORICAL_TRANSACTION_ROOT", "").strip()
    if not raw:
        raise HistoricalCandidateUnavailable(
            "historical transaction candidate provider requires QUOTEMUX_HISTORICAL_TRANSACTION_ROOT"
        )
    root = Path(raw).expanduser()
    if not root.is_absolute():
        raise HistoricalCandidateUnavailable("historical transaction candidate root must be absolute")
    if root.is_symlink():
        raise HistoricalCandidateUnavailable("historical transaction candidate root must not be a symlink")
    path = root if root.is_file() else root / "rows.json"
    if path.is_symlink() or not path.is_file():
        raise HistoricalCandidateUnavailable(f"transaction candidate rows file is unavailable: {path}")
    return path


def _transaction_direction_summary_file() -> Path:
    raw = os.getenv("QUOTEMUX_HISTORICAL_TDX_DIRECTION_SUMMARY_ROOT", "").strip()
    if not raw:
        raise HistoricalCandidateUnavailable(
            "TDX direction summary provider requires QUOTEMUX_HISTORICAL_TDX_DIRECTION_SUMMARY_ROOT"
        )
    root = Path(raw).expanduser()
    if not root.is_absolute():
        raise HistoricalCandidateUnavailable("TDX direction summary root must be absolute")
    if root.is_symlink():
        raise HistoricalCandidateUnavailable("TDX direction summary root must not be a symlink")
    path = root if root.is_file() else root / "rows.json"
    if path.is_symlink() or not path.is_file():
        raise HistoricalCandidateUnavailable(f"TDX direction summary rows file is unavailable: {path}")
    return path


def _load_transaction_direction_summary_rows(path: Path, trade_date: str) -> list[dict[str, Any]]:
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    manifest_path = path.with_name("manifest.json")
    if manifest_path.is_symlink():
        raise HistoricalCandidateUnavailable("TDX direction summary manifest must not be a symlink")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HistoricalCandidateUnavailable("TDX direction summary manifest is invalid") from exc
    if (
        not isinstance(manifest, dict)
        or manifest.get("formal_admission") is not False
        or manifest.get("production_write") is not False
        or manifest.get("rows_sha256") != digest
    ):
        raise HistoricalCandidateUnavailable("TDX direction summary manifest is non-formal or hash-mismatched")
    if _iso_date(manifest.get("trade_date")) != trade_date:
        return []
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HistoricalCandidateUnavailable("TDX direction summary rows JSON is invalid") from exc
    if not isinstance(payload, list):
        raise HistoricalCandidateUnavailable("TDX direction summary rows must be an array")
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for raw in payload:
        if not isinstance(raw, dict):
            raise HistoricalCandidateUnavailable("TDX direction summary row is not an object")
        market = str(raw.get("market", "")).upper()
        code = str(raw.get("code", ""))
        row_date = _iso_date(raw.get("trade_date"))
        if market not in {"SHSE", "SZSE"} or not _CODE.fullmatch(code) or not _in_scope(market, code) or row_date != trade_date:
            raise HistoricalCandidateUnavailable(f"TDX direction summary row is outside SH/SZ scope: {market}.{code}")
        key = (market, code, row_date)
        if key in seen:
            raise HistoricalCandidateUnavailable(f"duplicate TDX direction summary key: {key}")
        seen.add(key)
        counts = raw.get("buyorsell_raw_counts")
        if not isinstance(counts, dict):
            raise HistoricalCandidateUnavailable(f"TDX direction summary counts are invalid: {code}")
        rows.append(dict(raw))
    return sorted(rows, key=lambda row: (str(row["market"]), str(row["code"])))


def _load_transaction_rows(path: Path, trade_date: str) -> list[dict[str, Any]]:
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    manifest_path = path.with_name("manifest.json")
    if manifest_path.is_symlink():
        raise HistoricalCandidateUnavailable("transaction candidate manifest must not be a symlink")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HistoricalCandidateUnavailable("transaction candidate manifest is invalid") from exc
    if (
        not isinstance(manifest, dict)
        or manifest.get("formal_admission") is not False
        or manifest.get("production_write") is not False
    ):
        raise HistoricalCandidateUnavailable("transaction candidate manifest must remain non-formal and production-free")
    expected_digest = manifest.get("rows_sha256")
    if not isinstance(expected_digest, str) or expected_digest != digest:
        raise HistoricalCandidateUnavailable(
            f"transaction candidate rows SHA-256 disagrees expected={expected_digest} actual={digest}"
        )
    manifest_trade_date = manifest.get("trade_date")
    manifest_date = None if manifest_trade_date == "multiple" else _iso_date(manifest_trade_date)
    if manifest_date is not None and manifest_date != trade_date:
        return []
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HistoricalCandidateUnavailable(f"transaction candidate rows JSON is invalid sha256={digest}") from exc
    if not isinstance(payload, list):
        raise HistoricalCandidateUnavailable(f"transaction candidate rows must be an array sha256={digest}")

    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, int]] = set()
    for raw in payload:
        if not isinstance(raw, dict):
            raise HistoricalCandidateUnavailable(f"transaction candidate row is not an object sha256={digest}")
        market = str(raw.get("market", "")).upper()
        code = str(raw.get("code", ""))
        row_date = _iso_date(raw.get("trade_date"))
        trade_time = str(raw.get("trade_time", ""))
        sequence = raw.get("sequence")
        price = raw.get("price")
        volume_lots = raw.get("volume_lots")
        buyorsell = raw.get("buyorsell")
        if market not in {"SHSE", "SZSE"} or not _CODE.fullmatch(code) or not _in_scope(market, code):
            raise HistoricalCandidateUnavailable(f"transaction candidate row is outside SH/SZ scope: {market}.{code}")
        if row_date != trade_date:
            continue
        if not re.fullmatch(r"\d{2}:\d{2}(?::\d{2})?", trade_time):
            raise HistoricalCandidateUnavailable(f"transaction candidate row has invalid date/time: {code}.{row_date} {trade_time}")
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
            raise HistoricalCandidateUnavailable(f"transaction candidate row has invalid sequence: {code}.{sequence!r}")
        if isinstance(price, bool) or not isinstance(price, (int, float)) or not _finite_nonnegative(price):
            raise HistoricalCandidateUnavailable(f"transaction candidate row has invalid price: {code}.{price!r}")
        if isinstance(volume_lots, bool) or not isinstance(volume_lots, int) or volume_lots < 0:
            raise HistoricalCandidateUnavailable(f"transaction candidate row has invalid volume_lots: {code}.{volume_lots!r}")
        if buyorsell is not None and (isinstance(buyorsell, bool) or not isinstance(buyorsell, int)):
            raise HistoricalCandidateUnavailable(f"transaction candidate row has invalid buyorsell: {code}.{buyorsell!r}")
        key = (market, code, row_date, sequence)
        if key in seen:
            raise HistoricalCandidateUnavailable(f"duplicate transaction candidate key {key} sha256={digest}")
        seen.add(key)
        rows.append({**raw, "market": market, "code": code, "trade_date": row_date})
    return sorted(rows, key=lambda row: (row["code"], row["sequence"]))


def _load_adj_factor_rows(path: Path) -> list[dict[str, Any]]:
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    manifest_path = path.with_name("manifest.json")
    if manifest_path.is_symlink():
        raise HistoricalCandidateUnavailable("adjustment-factor candidate manifest must not be a symlink")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HistoricalCandidateUnavailable("adjustment-factor candidate manifest is invalid") from exc
    expected_digest = manifest.get("rows_sha256") if isinstance(manifest, dict) else None
    if isinstance(expected_digest, str) and expected_digest != digest:
        raise HistoricalCandidateUnavailable(
            f"adjustment-factor rows SHA-256 disagrees expected={expected_digest} actual={digest}"
        )
    if (
        not isinstance(manifest, dict)
        or manifest.get("formal_admission") is not False
        or manifest.get("production_write") is not False
    ):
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
    if path.is_symlink() or not path.is_file():
        raise HistoricalCandidateUnavailable("candidate rows file is not regular")
    data = path.read_bytes()
    # Keep a stable content identity in the error context for audit logs.
    digest = hashlib.sha256(data).hexdigest()
    manifest_path = path.with_name("manifest.json")
    if manifest_path.is_symlink():
        raise HistoricalCandidateUnavailable("candidate manifest must not be a symlink")
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HistoricalCandidateUnavailable("candidate manifest is invalid") from exc
        if (
            not isinstance(manifest, dict)
            or manifest.get("formal_admission") is not False
            or manifest.get("production_write") is not False
        ):
            raise HistoricalCandidateUnavailable("candidate manifest must remain non-formal and production-free")
        expected_digest = manifest.get("rows_sha256")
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
        if manifest_path.is_symlink():
            raise HistoricalCandidateUnavailable("candidate manifest must not be a symlink")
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


def get_stock_money_flow_source_native_snapshot(
    trade_date: str, view: str = "main"
) -> list[StockMoneyFlowSourceNativeItem]:
    """Return preserved SuperMind provider-native money-flow amounts.

    The XL/L/M fields are kept under their original names and source identity.
    They are not assigned to the formal ``active_buy_amount`` contract.
    """
    del view
    rows = _load_rows(_candidate_file(), trade_date)
    result: list[StockMoneyFlowSourceNativeItem] = []
    for row in sorted(rows, key=lambda item: (str(item["code"]), str(item.get("market", "")))):
        sources = row.get("candidate_sources")
        source_row = sources.get("supermind_iwencai") if isinstance(sources, dict) else None
        if not isinstance(source_row, dict):
            source_row = {}
        result.append(
            StockMoneyFlowSourceNativeItem(
                code=str(row["code"]),
                trade_date=trade_date,
                source="supermind_iwencai",
                active_buy_xl_l_m_amount=source_row.get("active_buy_xl_l_m_amount"),
                active_sell_xl_l_m_amount=source_row.get("active_sell_xl_l_m_amount"),
            )
        )
    return result


def get_stock_dividend_source_native_snapshot(
    trade_date: str, view: str = "main"
) -> list[StockDividendSourceNativeItem]:
    """Return source-specific dividend candidates from the latest aggregate."""
    del view
    path = _dividend_candidate_file()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HistoricalCandidateUnavailable("dividend candidate aggregate is invalid") from exc
    if not isinstance(payload, list):
        raise HistoricalCandidateUnavailable("dividend candidate aggregate must be an array")
    sources = (
        ("eastmoney", "eastmoney_candidate_value", "eastmoney_candidate_status"),
        ("sina_html", "sina_html_candidate_value", "sina_html_candidate_status"),
        ("yahoo_chart", "yahoo_chart_candidate_value", "yahoo_chart_candidate_status"),
    )
    result: list[StockDividendSourceNativeItem] = []
    for row in payload:
        if not isinstance(row, dict):
            raise HistoricalCandidateUnavailable("dividend candidate row is not an object")
        market, code = str(row.get("market", "")).upper(), str(row.get("code", ""))
        if not _in_scope(market, code) or row.get("trade_date") != trade_date:
            raise HistoricalCandidateUnavailable(f"dividend candidate row is outside SH/SZ scope: {market}.{code}")
        if row.get("formal_admission") is not False or row.get("production_write") is not False:
            raise HistoricalCandidateUnavailable("dividend candidate aggregate must remain non-formal and production-free")
        for source, value_field, status_field in sources:
            value = row.get(value_field)
            if value is not None and not _finite_number(value):
                raise HistoricalCandidateUnavailable(f"invalid dividend candidate value: {code}.{value_field}")
            result.append(
                StockDividendSourceNativeItem(
                    code=code,
                    trade_date=trade_date,
                    source=source,
                    candidate_field=value_field,
                    candidate_value=float(value) if value is not None else None,
                    status=str(row.get(status_field) or "missing"),
                )
            )
    return sorted(result, key=lambda item: (item.code, item.source))


def get_stock_volume_ratio_source_native_snapshot(
    trade_date: str, view: str = "main"
) -> list[StockVolumeRatioSourceNativeItem]:
    """Return source-specific volume-ratio candidates from a dated archive."""
    del view
    path = _volume_ratio_candidate_file()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HistoricalCandidateUnavailable("volume-ratio candidate archive is invalid") from exc
    if not isinstance(payload, list):
        raise HistoricalCandidateUnavailable("volume-ratio candidate archive must be an array")
    result: list[StockVolumeRatioSourceNativeItem] = []
    for row in payload:
        if not isinstance(row, dict):
            raise HistoricalCandidateUnavailable("volume-ratio candidate row is not an object")
        market, code = str(row.get("market", "")).upper(), str(row.get("code", ""))
        if not _in_scope(market, code) or row.get("trade_date") != trade_date:
            raise HistoricalCandidateUnavailable(f"volume-ratio candidate row is outside SH/SZ scope: {market}.{code}")
        if row.get("formal_admission") is not False or row.get("production_write") is not False:
            raise HistoricalCandidateUnavailable("volume-ratio candidate archive must remain non-formal and production-free")
        # Keep compatibility with both the original probe archive and the
        # normalized candidate contract used by the source-native reader.
        value = row.get("volume_ratio_candidate", row.get("candidate_value"))
        if value is not None and not _finite_nonnegative(value):
            raise HistoricalCandidateUnavailable(f"invalid volume-ratio candidate value: {code}")
        lookback_days = row.get("lookback_days")
        if isinstance(lookback_days, bool) or not isinstance(lookback_days, int) or lookback_days < 1:
            raise HistoricalCandidateUnavailable(f"invalid volume-ratio lookback_days: {code}")
        result.append(
            StockVolumeRatioSourceNativeItem(
                code=code,
                trade_date=trade_date,
                source=str(row.get("source") or "sina_daily_jsonp"),
                candidate_value=float(value) if value is not None else None,
                lookback_days=lookback_days,
                status=str(row.get("status") or ("candidate" if value is not None else "missing")),
            )
        )
    return sorted(result, key=lambda item: (item.code, item.source))


def get_stock_pytdx_finance_info_source_native_snapshot(
    target_date: str, view: str = "main"
) -> list[StockPytdxFinanceInfoItem]:
    """Return raw PyTDX finance-info observations from the candidate archive."""
    del view
    normalized_date = _iso_date(target_date)
    rows = _load_pytdx_rows(
        _pytdx_candidate_file("QUOTEMUX_HISTORICAL_PYTDX_FINANCE_INFO_ROOT", "rows.json"),
        "manifest.json",
    )
    result: list[StockPytdxFinanceInfoItem] = []
    for row in rows:
        market, code = str(row.get("market", "")).upper(), str(row.get("code", ""))
        if not _in_scope(market, code):
            raise HistoricalCandidateUnavailable(f"PyTDX finance-info row is outside SH/SZ scope: {market}.{code}")
        row_target = _iso_date(row.get("target_date"))
        if row_target != normalized_date:
            continue
        raw_fields = row.get("raw_finance_info")
        if not isinstance(raw_fields, dict):
            raise HistoricalCandidateUnavailable(f"PyTDX finance-info raw fields are invalid: {market}.{code}")
        updated_date = _iso_date(row.get("updated_date"))
        updated_on_or_before = row.get("updated_on_or_before_target")
        if not isinstance(updated_on_or_before, bool):
            raise HistoricalCandidateUnavailable(f"PyTDX finance-info as-of flag is invalid: {market}.{code}")
        result.append(
            StockPytdxFinanceInfoItem(
                code=code,
                market=market,
                target_date=row_target,
                source="pytdx_finance_info",
                updated_date=updated_date,
                updated_on_or_before_target=updated_on_or_before,
                raw_finance_info=raw_fields,
                candidate_status=str(row.get("candidate_status") or "candidate"),
            )
        )
    return sorted(result, key=lambda item: (item.code, item.market))


def get_stock_pytdx_xdxr_source_native_snapshot(
    trade_date: str, view: str = "main"
) -> list[StockPytdxXdxrItem]:
    """Return raw PyTDX XDXR as-of share-change observations."""
    del view
    normalized_date = _iso_date(trade_date)
    rows = _load_pytdx_rows(
        _pytdx_candidate_file("QUOTEMUX_HISTORICAL_PYTDX_XDXR_ROOT", "asof_share_candidates.json"),
        "manifest.json",
        "asof_share_candidates_sha256",
    )
    result: list[StockPytdxXdxrItem] = []
    numeric_fields = (
        "tdx_total_share_before_event",
        "tdx_total_share_after_event",
        "tdx_float_share_before_event",
        "tdx_float_share_after_event",
    )
    for row in rows:
        market, code = str(row.get("market", "")).upper(), str(row.get("code", ""))
        if not _in_scope(market, code):
            raise HistoricalCandidateUnavailable(f"PyTDX XDXR row is outside SH/SZ scope: {market}.{code}")
        row_date = _iso_date(row.get("trade_date"))
        if row_date != normalized_date:
            continue
        asof = row.get("target_date_asof_candidate")
        if not isinstance(asof, bool):
            raise HistoricalCandidateUnavailable(f"PyTDX XDXR as-of flag is invalid: {market}.{code}")
        event_count = row.get("source_event_count")
        if isinstance(event_count, bool) or not isinstance(event_count, int) or event_count < 0:
            raise HistoricalCandidateUnavailable(f"PyTDX XDXR event count is invalid: {market}.{code}")
        values: dict[str, float | None] = {}
        for field in numeric_fields:
            value = row.get(field)
            if value is not None and not _finite_number(value):
                raise HistoricalCandidateUnavailable(f"PyTDX XDXR value is invalid: {market}.{code}.{field}")
            values[field] = float(value) if value is not None else None
        result.append(
            StockPytdxXdxrItem(
                code=code,
                market=market,
                trade_date=row_date,
                source="pytdx_xdxr_info",
                last_capital_change_event_date=_iso_date(row.get("last_capital_change_event_date")),
                target_date_asof_candidate=asof,
                source_event_count=event_count,
                **values,
                tdx_share_unit_hint=str(row.get("tdx_share_unit_hint") or ""),
                candidate_status="candidate",
            )
        )
    return sorted(result, key=lambda item: (item.code, item.market))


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


def get_stock_daily_market_value_derived_candidate(
    code: str, codes: str, trade_date: str, start_date: str, end_date: str
) -> list[StockDailyMarketValueItem]:
    """Derive free market value from one preserved Eastmoney candidate source.

    The source archive carries free-float shares and close price in the same
    Eastmoney value-analysis observation. The multiplication is retained as a
    candidate calculation and is not merged into the formal market-value row.
    """
    result: list[StockDailyMarketValueItem] = []
    for row in _indicator_rows(code, codes, trade_date, start_date, end_date):
        sources = row.get("candidate_sources")
        source_row = sources.get("eastmoney_valueanalysis_archive") if isinstance(sources, dict) else None
        if not isinstance(source_row, dict):
            raise HistoricalCandidateUnavailable(f"Eastmoney value-analysis source is missing: {row['code']}")
        free_share = source_row.get("free_share")
        close = source_row.get("close")
        if not _finite_nonnegative(free_share) or not _finite_nonnegative(close):
            raise HistoricalCandidateUnavailable(f"Eastmoney free market-value inputs are invalid: {row['code']}")
        result.append(
            StockDailyMarketValueItem(
                code=str(row["code"]),
                trade_date=str(row.get("trade_date") or trade_date or start_date or end_date),
                free_mv=float(free_share) * float(close),
            )
        )
    return result


def get_stock_daily_valuation_pytdx_derived_candidate(
    code: str, codes: str, trade_date: str, start_date: str, end_date: str
) -> list[StockDailyValuationItem]:
    """Derive PS and PCF from target-date market value and as-of PyTDX facts."""
    finance_rows = _load_pytdx_rows(
        _pytdx_candidate_file("QUOTEMUX_HISTORICAL_PYTDX_FINANCE_INFO_ROOT", "rows.json"),
        "manifest.json",
    )
    finance_by_code = {
        str(row.get("code", "")): row
        for row in finance_rows
        if str(row.get("market", "")).upper() in {"SHSE", "SZSE"}
        and _in_scope(str(row.get("market", "")).upper(), str(row.get("code", "")))
        and _iso_date(row.get("target_date")) == _iso_date(trade_date)
    }
    result: list[StockDailyValuationItem] = []
    for row in _indicator_rows(code, codes, trade_date, start_date, end_date):
        ps: float | None = None
        pcf: float | None = None
        finance_row = finance_by_code.get(str(row["code"]))
        if isinstance(finance_row, dict) and finance_row.get("updated_on_or_before_target") is True:
            raw = finance_row.get("raw_finance_info")
            total_mv = row.get("total_mv")
            revenue = raw.get("zhuyingshouru") if isinstance(raw, dict) else None
            operating_cash_flow = raw.get("jingyingxianjinliu") if isinstance(raw, dict) else None
            if (
                _finite_number(total_mv)
                and float(total_mv) > 0
                and _finite_number(revenue)
                and float(revenue) > 0
            ):
                ps = float(total_mv) / float(revenue)
            if (
                _finite_number(total_mv)
                and float(total_mv) > 0
                and _finite_number(operating_cash_flow)
                and float(operating_cash_flow) > 0
            ):
                pcf = float(total_mv) / float(operating_cash_flow)
        result.append(
            StockDailyValuationItem(
                code=str(row["code"]),
                trade_date=str(row.get("trade_date") or trade_date or start_date or end_date),
                ps=ps,
                pcf=pcf,
            )
        )
    return result


def get_stock_transactions(code: str, trade_date: str, start: int = 0, count: int = 800) -> list[StockTransactionItem]:
    """Read source-native TDX transaction candidates without classifying direction."""
    raw_code = str(code).strip().upper()
    if "." in raw_code:
        prefix, raw_code = raw_code.split(".", 1)
        if raw_code in {"SHSE", "SH", "SZSE", "SZ"} and _CODE.fullmatch(prefix):
            raw_code, prefix = prefix, raw_code
        if prefix in {"SHSE", "SH"}:
            expected_market = "SHSE"
        elif prefix in {"SZSE", "SZ"}:
            expected_market = "SZSE"
        else:
            return []
    else:
        expected_market = "SHSE" if raw_code.startswith(_SH) else "SZSE" if raw_code.startswith(_SZ) else ""
    if not _CODE.fullmatch(raw_code) or not expected_market or not _in_scope(expected_market, raw_code):
        return []
    actual_date = _iso_date(trade_date)
    if isinstance(start, bool) or not isinstance(start, int) or start < 0:
        raise HistoricalCandidateUnavailable("transaction candidate start must be a non-negative integer")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1 or count > 1000:
        raise HistoricalCandidateUnavailable("transaction candidate count must be between 1 and 1000")
    rows = [
        row for row in _load_transaction_rows(_transaction_candidate_file(), actual_date)
        if row["code"] == raw_code and row["market"] == expected_market
    ]
    selected = rows[start : start + count]
    return [
        StockTransactionItem(
            code=raw_code,
            trade_date=actual_date,
            trade_time=str(row["trade_time"]),
            sequence=int(row["sequence"]),
            price=float(row["price"]) if row.get("price") is not None else None,
            volume_lots=int(row["volume_lots"]) if row.get("volume_lots") is not None else None,
            buyorsell=int(row["buyorsell"]) if row.get("buyorsell") is not None else None,
            source=str(row.get("source") or "mootdx/tdxpy"),
        )
        for row in selected
    ]


def get_stock_transaction_direction_summary(trade_date: str, code: str = "") -> list[dict[str, Any]]:
    """Read aggregate TDX direction observations without mapping formal flow fields."""
    actual_date = _iso_date(trade_date)
    requested = str(code).strip().upper().removesuffix(".SH").removesuffix(".SZ")
    if requested and (not _CODE.fullmatch(requested) or not any(requested.startswith(prefix) for prefix in (*_SH, *_SZ))):
        return []
    rows = _load_transaction_direction_summary_rows(_transaction_direction_summary_file(), actual_date)
    return [row for row in rows if not requested or row["code"] == requested]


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
    """Read one exact-date TDX daily candidate archive for offline backtests."""
    del start_time, end_time
    if freq == "15m":
        if adjust not in {"", "none"}:
            raise HistoricalCandidateUnavailable("historical intraday candidate supports unadjusted quotes only")
        if not codes:
            return []
        requested_date = _iso_date(trade_date or start_date or end_date)
        if not requested_date:
            return []
        wanted = _requested_codes("", ",".join(codes))
        rows = _load_intraday_rows(_intraday_candidate_file(), requested_date, "15m")
        selected = [row for row in rows if wanted is None or row["code"] in wanted]
        if count is not None:
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise HistoricalCandidateUnavailable("historical intraday candidate count must be a non-negative integer")
            selected = selected[:count]
        return [
            StockQuoteItem(
                code=str(row["code"]), trade_time=str(row["trade_time"]), freq="15m",
                open=float(row["open"]), high=float(row["high"]), low=float(row["low"]),
                close=float(row["close"]), volume=float(row["volume"]), amount=float(row["amount"]),
                adjust="none", is_suspended=False,
            )
            for row in selected
        ]
    if freq != "1d":
        return []
    if adjust not in {"", "none"}:
        raise HistoricalCandidateUnavailable("historical daily candidate supports unadjusted quotes only")
    if not codes:
        return []
    requested_date = _iso_date(trade_date or start_date or end_date)
    if not requested_date:
        return []
    if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count < 0):
        raise HistoricalCandidateUnavailable("historical daily candidate count must be a non-negative integer")
    wanted = _requested_codes("", ",".join(codes))
    if trade_date:
        dates = [requested_date]
    else:
        start = _iso_date(start_date or requested_date)
        end = _iso_date(end_date or start)
        if not start or not end or start > end:
            return []
        start_day = date.fromisoformat(start)
        end_day = date.fromisoformat(end)
        dates = []
        current = start_day
        while current <= end_day:
            dates.append(current.isoformat())
            current += timedelta(days=1)
    selected: list[dict[str, Any]] = []
    for selected_date in dates:
        path = _daily_candidate_file_for_date(selected_date)
        if path is None:
            continue
        rows = _load_daily_rows(path, selected_date)
        selected.extend(row for row in rows if wanted is None or row["code"] in wanted)
    selected.sort(key=lambda row: (str(row["trade_date"]), str(row["code"])))
    if count is not None:
        selected = selected[:count]
    return [
        StockQuoteItem(
            code=str(row["code"]),
            trade_time=str(row["trade_date"]),
            freq="1d",
            open=float(row["open"]),
            high=float(row["high"]),
            low=float(row["low"]),
            close=float(row["close"]),
            pre_close=float(row["pre_close"]),
            change=round(float(row["close"]) - float(row["pre_close"]), 4),
            pct_chg=round((float(row["close"]) - float(row["pre_close"])) / float(row["pre_close"]) * 100, 4),
            volume=float(row["volume"]),
            amount=float(row["amount"]),
            adjust="none",
            is_suspended=False,
            is_st=bool(str(row.get("name", "")).strip().upper().startswith(("ST", "*ST", "S*ST"))),
        )
        for row in selected
    ]

"""Replay approved, separately sourced SHSE and SZSE equity calendars."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit

_APPROVAL_FORMAT = "quotemux-exchange-calendar-approval-v1"
_INDEX_FORMAT = "quotemux-exchange-calendar-index-v1"
_REPORT_FORMAT = "quotemux-exchange-calendar-report-v1"
_MARKETS = {"SHSE", "SZSE"}
_NOTICE_HOSTS = {
    "SHSE": {"www.sse.com.cn", "big5.sse.com.cn"},
    "SZSE": {"www.szse.cn", "investor.szse.cn", "big5.szse.cn"},
}
_RULE_HOSTS = {
    "SHSE": _NOTICE_HOSTS["SHSE"] | {"static.sse.com.cn"},
    "SZSE": _NOTICE_HOSTS["SZSE"] | {"docs.static.szse.cn"},
}
_NOTICE_PATH = {
    "SHSE": re.compile(r"/disclosure/announcement/general/c/c_[0-9]{8}_[0-9]+\.shtml"),
    "SZSE": re.compile(r"/disclosure/notice/(?:general/)?t[0-9]{8}_[0-9]+\.html"),
}
_RULE_PATH = {
    "SHSE": ("/lawandrules/",),
    "SZSE": ("/lawrules/rule/trade/", "/lawrules/rule/allrules/"),
}
_SHANGHAI = timezone(timedelta(hours=8))
_REVIEW_CUTOFF = time(15, 30)
_MAX_JSON_BYTES = 2 * 1024 * 1024
_MAX_ORIGINAL_BYTES = 16 * 1024 * 1024


class CalendarApprovalUnavailable(ValueError):
    """No official approval is configured for the requested venue and year."""


@dataclass(frozen=True)
class _Original:
    url: str
    sha256: str


def _keys(value: object, names: set[str], label: str) -> dict:
    if not isinstance(value, dict) or set(value) != names:
        raise ValueError(f"invalid {label} fields")
    return value


def _digest(value: object) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("invalid calendar SHA-256")
    return value


def _date(value: object) -> date:
    if not isinstance(value, str):
        raise ValueError("calendar date must be YYYY-MM-DD")
    result = date.fromisoformat(value)
    if result.isoformat() != value:
        raise ValueError("calendar date must be YYYY-MM-DD")
    return result


def _review_time(value: object) -> datetime:
    if (
        not isinstance(value, str)
        or re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
            r"(?:\.[0-9]{1,6})?(?:Z|\+00:00)",
            value,
        )
        is None
    ):
        raise ValueError("calendar review time must be an ISO UTC timestamp")
    return datetime.fromisoformat(value).astimezone(UTC)


def _plain_node(info: os.stat_result) -> bool:
    return not (
        stat.S_ISLNK(info.st_mode)
        or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _local_path(path: Path) -> Path:
    absolute = path.absolute()
    if str(absolute).startswith(("\\\\", "//")) or ".." in absolute.parts:
        raise ValueError("calendar evidence path must be local and direct")
    if os.name == "nt" and any(
        ":" in segment or segment.endswith((".", " ")) for segment in absolute.parts[1:]
    ):
        raise ValueError("invalid Windows calendar evidence path")
    return absolute


def _evidence_directory(root: Path) -> Path:
    if not isinstance(root, Path):
        raise ValueError("calendar evidence root must be a Path")
    root = _local_path(root)
    try:
        if not all(_plain_node(part.lstat()) for part in (*reversed(root.parents), root)):
            raise ValueError("calendar evidence directory cannot contain links or junctions")
        if not stat.S_ISDIR(root.lstat().st_mode):
            raise ValueError("calendar evidence root must be a directory")
    except OSError as exc:
        raise ValueError("calendar evidence directory is unavailable") from exc
    return root


def _read_pinned(path: Path, digest: str, max_bytes: int) -> bytes:
    try:
        before = path.lstat()
        if not _plain_node(before) or not stat.S_ISREG(before.st_mode):
            raise ValueError(f"calendar evidence is not a regular file: {path.name}")
        flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_BINARY", 0)
        )
        with os.fdopen(os.open(path, flags), "rb") as handle:
            opened = os.fstat(handle.fileno())
            if not stat.S_ISREG(opened.st_mode) or not os.path.samestat(before, opened):
                raise ValueError(f"calendar evidence file changed while opening: {path.name}")
            data = handle.read(max_bytes + 1)
    except OSError as exc:
        raise ValueError(f"calendar evidence file unavailable: {path.name}") from exc
    if not data or len(data) > max_bytes or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"calendar evidence size or digest mismatch: {path.name}")
    return data


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate key in calendar evidence")
    return value


def _nonfinite(value: str) -> None:
    raise ValueError(f"invalid number in calendar evidence: {value}")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        _nonfinite(value)
    return number


def _load_json(path: Path, digest: str) -> object:
    try:
        return json.loads(
            _read_pinned(path, digest, _MAX_JSON_BYTES).decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_nonfinite,
            parse_float=_finite_float,
        )
    except RecursionError as exc:
        raise ValueError("calendar evidence exceeds JSON depth") from exc


def _original(value: object, exchange: str, *, rule: bool = False) -> _Original:
    doc = _keys(value, {"url", "sha256"}, "calendar original")
    url = doc["url"]
    if not isinstance(url, str) or not re.fullmatch(r"https://[!-~]+", url):
        raise ValueError("calendar original must use an official HTTPS URL")
    parts = urlsplit(url)
    hosts = _RULE_HOSTS if rule else _NOTICE_HOSTS
    if (
        parts.netloc not in hosts[exchange]
        or parts.query
        or parts.fragment
        or not re.fullmatch(r"/[A-Za-z0-9/_\-.]+", parts.path)
        or any(segment in {".", "..", ""} for segment in parts.path.split("/")[1:])
    ):
        raise ValueError("calendar original URL must belong to its exchange and document type")
    standard_host = "www.sse.com.cn" if exchange == "SHSE" else "www.szse.cn"
    path = parts.path.removeprefix(f"/site/cht/{standard_host}").removeprefix("/www")
    if rule and not path.startswith(_RULE_PATH[exchange]):
        raise ValueError("calendar trading-rule URL must identify an exchange trading rule")
    if not rule and _NOTICE_PATH[exchange].fullmatch(path) is None:
        raise ValueError("calendar notice URL must identify an exchange market notice")
    return _Original(url, _digest(doc["sha256"]))


def _days(start: date, end: date) -> list[date]:
    return [start + timedelta(days=offset) for offset in range((end - start).days + 1)]


def _intervals(
    value: object, year: int, exchange: str, *, overrides: bool
) -> tuple[dict[date, bool], list[_Original]]:
    if not isinstance(value, list) or len(value) > 366:
        raise ValueError("invalid calendar intervals")
    fields = {"start_date", "end_date"}
    if overrides:
        fields |= {"is_open", "notice"}
    changes: dict[date, bool] = {}
    originals: list[_Original] = []
    for item in value:
        interval = _keys(item, fields, "calendar interval")
        start = _date(interval["start_date"])
        end = _date(interval["end_date"])
        if start.year != year or end.year != year or start > end:
            raise ValueError("calendar interval must fall within the approved year")
        is_open = interval["is_open"] if overrides else False
        if type(is_open) is not bool:
            raise ValueError("calendar override requires a boolean is_open")
        if overrides:
            originals.append(_original(interval["notice"], exchange))
        for day in _days(start, end):
            if day in changes:
                raise ValueError("overlapping calendar intervals")
            changes[day] = is_open
    return changes, originals


def _verify_originals(root: Path, originals: list[_Original]) -> None:
    urls: dict[str, str] = {}
    digests: dict[str, str] = {}
    for original in originals:
        if urls.get(original.url, original.sha256) != original.sha256:
            raise ValueError("one calendar original URL has conflicting digests")
        if digests.get(original.sha256, original.url) != original.url:
            raise ValueError("different calendar original URLs share a digest")
        if original.sha256 not in digests:
            _read_pinned(root / f"{original.sha256}.evidence", original.sha256, _MAX_ORIGINAL_BYTES)
        urls[original.url] = original.sha256
        digests[original.sha256] = original.url


def replay_official_trading_calendar(evidence_root: Path, approval_sha256: str) -> dict:
    """Rebuild the complete annual schedule from a pinned approval and its originals."""
    root = _evidence_directory(evidence_root)
    digest = _digest(approval_sha256)
    approval = _keys(
        _load_json(root / f"{digest}.json", digest),
        {
            "format",
            "exchange",
            "year",
            "annual_notice",
            "trading_rule",
            "holiday_closures",
            "market_overrides",
            "reviewed_through",
            "reviewed_at_utc",
        },
        "calendar approval",
    )
    exchange = approval["exchange"]
    year = approval["year"]
    if approval["format"] != _APPROVAL_FORMAT:
        raise ValueError("invalid calendar approval format")
    if not isinstance(exchange, str) or exchange not in _MARKETS:
        raise ValueError("calendar approval exchange must be SHSE or SZSE")
    if type(year) is not int or not 1 <= year <= 9999:
        raise ValueError("invalid calendar approval year")
    reviewed_at = _review_time(approval["reviewed_at_utc"])
    reviewed_through = approval["reviewed_through"]
    if reviewed_through is not None:
        reviewed_day = _date(reviewed_through)
        cutoff = datetime.combine(reviewed_day, _REVIEW_CUTOFF, _SHANGHAI)
        if reviewed_day.year != year or reviewed_at < cutoff:
            raise ValueError(
                "calendar review does not cover the approved date at the market cutoff"
            )
    annual = _original(approval["annual_notice"], exchange)
    rule = _original(approval["trading_rule"], exchange, rule=True)
    holidays, _ = _intervals(approval["holiday_closures"], year, exchange, overrides=False)
    amendments, notices = _intervals(approval["market_overrides"], year, exchange, overrides=True)
    _verify_originals(root, [annual, rule, *notices])
    schedule_overrides = {**holidays, **amendments}
    return {
        "format": _REPORT_FORMAT,
        "exchange": exchange,
        "year": year,
        "approval_sha256": digest,
        "annual_notice_sha256": annual.sha256,
        "reviewed_through": reviewed_through,
        "reviewed_at_utc": reviewed_at.isoformat().replace("+00:00", "Z"),
        "rows": [
            {
                "exchange": exchange,
                "trade_date": day.isoformat(),
                "is_open": schedule_overrides.get(day, day.weekday() < 5),
            }
            for day in _days(date(year, 1, 1), date(year, 12, 31))
        ],
    }


def _approval_index() -> tuple[Path, dict]:
    index_path = os.getenv("QUOTEMUX_EXCHANGE_CALENDAR_INDEX")
    index_digest = os.getenv("QUOTEMUX_EXCHANGE_CALENDAR_INDEX_SHA256")
    if index_path is None and index_digest is None:
        raise CalendarApprovalUnavailable("no official calendar approval index is configured")
    if not index_path or not index_digest:
        raise ValueError(
            "official calendar index requires both a local path and its independent SHA-256"
        )
    path = _local_path(Path(index_path))
    root = _evidence_directory(path.parent)
    index = _keys(
        _load_json(root / path.name, _digest(index_digest)), {"format", "markets"}, "calendar index"
    )
    if index["format"] != _INDEX_FORMAT:
        raise ValueError("invalid official calendar index format")
    markets = _keys(index["markets"], _MARKETS, "calendar index markets")
    used_digests: set[str] = set()
    for years in markets.values():
        if not isinstance(years, dict):
            raise ValueError("invalid calendar approval year index")
        for year, digest in years.items():
            if not re.fullmatch(r"[0-9]{4}", year) or year == "0000":
                raise ValueError("invalid year in calendar approval index")
            digest = _digest(digest)
            if digest in used_digests:
                raise ValueError("calendar approval index reuses an approval digest")
            used_digests.add(digest)
    return root, markets


def get_official_trading_calendar(exchange: str, start_date: str, end_date: str) -> dict:
    """Return an explicitly approved single-year interval without provider fallback."""
    venue = "SHSE" if exchange == "SSE" else exchange
    if not isinstance(venue, str) or venue not in _MARKETS:
        raise ValueError("official trading calendar exchange must be SHSE or SZSE")
    start = _date(start_date)
    end = _date(end_date)
    if start > end or start.year != end.year:
        raise ValueError("official trading calendar range must lie within one year")
    root, markets = _approval_index()
    digest = markets[venue].get(f"{start.year:04d}")
    if digest is None:
        raise CalendarApprovalUnavailable(f"no official calendar approval for {venue} {start.year}")
    report = replay_official_trading_calendar(root, digest)
    if report["exchange"] != venue or report["year"] != start.year:
        raise ValueError(
            "official calendar approval does not match the requested exchange and year"
        )
    first = (start - date(start.year, 1, 1)).days
    count = (end - start).days + 1
    return {**report, "rows": report["rows"][first : first + count]}

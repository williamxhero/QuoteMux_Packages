"""Read an exact, independently pinned crawler warehouse partition."""

from __future__ import annotations

from contextlib import ExitStack
from datetime import date
from hashlib import sha256
import os
from pathlib import Path
import re
import stat

from platform_models import BoardMemberItem

from .._stock_scope import a_stock_market_for_code


CONCEPT_PROVIDER_BY_BOARD_TYPE = {"ths": "ths", "em": "eastmoney"}
_PARTITION_COLUMNS = ("provider", "trading_date", "concept_code", "stock_code")
_THS_CATALOG_COLUMNS = ("provider", "trading_date", "concept_code", "url_id", "constituent_count")
_THS_ID = re.compile(r"[0-9]{6}")
_BOARD_CODE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
_BARE_CODE = re.compile(r"[0-9]{1,6}")
_MEMBER_VENUE_FIELDS = ("stock_market", "exchange", "market")
_VENUE_BY_TAG = {
    tag: venue
    for venue, tags in (
        ("SHSE", ("SH", "SHSE", "SSE", "XSHG")),
        ("SZSE", ("SZ", "SZSE", "XSHE")),
        ("BJSE", ("BJ", "BJSE", "BSE", "XBEI", "XBSE", "BEIJING", "北交所", "北京证券交易所")),
        ("HKEX", ("HK", "HKEX", "HKSE", "SEHK", "XHKG", "港交所", "香港交易所")),
    )
    for tag in tags
}
_EXCLUDED_STOCK_CODES = {
    "SHSE": re.compile(r"(?:689|900)[0-9]{3}"),
    "SZSE": re.compile(r"(?:200|201)[0-9]{3}"),
    "BJSE": re.compile(r"(?:43|83|87|88|92)[0-9]{4}"),
    "HKEX": re.compile(r"[0-9]{4,5}"),
}


def concept_member_partition_path(
    root: Path, provider: str, board_code: str, trade_date: str,
) -> Path:
    return (
        root / "concept_members" / f"provider={provider}" / f"month={trade_date[:7]}"
        / f"concept_members_{board_code}_{trade_date}.parquet"
    )


def _read_regular_file(descriptor: int) -> bytes:
    with os.fdopen(descriptor, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("concept member partition must be a regular file")
        return stream.read()


def _read_partition_bytes(root: Path, path: Path) -> bytes:
    resolved = path.resolve(strict=True)
    if resolved == root or not resolved.is_relative_to(root):
        raise ValueError("concept member partition escapes the approved warehouse root")

    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    if os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY"):
        flags |= os.O_NOFOLLOW
        with ExitStack() as directories:
            parent = os.open(root, flags | os.O_DIRECTORY)
            directories.callback(os.close, parent)
            for part in resolved.relative_to(root).parts[:-1]:
                parent = os.open(part, flags | os.O_DIRECTORY, dir_fd=parent)
                directories.callback(os.close, parent)
            return _read_regular_file(os.open(resolved.name, flags, dir_fd=parent))

    with resolved.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        current = resolved.resolve(strict=True)
        if (
            current != resolved
            or not stat.S_ISREG(opened.st_mode)
            or not os.path.samestat(opened, resolved.lstat())
        ):
            raise ValueError("concept member partition changed during the approved read")
        return stream.read()


def _member_stock_identity(value: object, *venue_values: object) -> tuple[str, str, bool]:
    """Retain the observed representation and distinguish an exclusion from an error."""
    text = str(value) if type(value) is int else value
    if not isinstance(text, str):
        raise ValueError("invalid stock code in concept member partition")
    code, dot, tag = text.partition(".")
    if dot and code.upper() in _VENUE_BY_TAG:
        code, tag = tag, code
    if not _BARE_CODE.fullmatch(code) or (dot and (len(code) < 4 or tag.upper() not in _VENUE_BY_TAG)):
        raise ValueError(f"invalid stock code in concept member partition: {text}")
    tags = [str(venue).strip().upper() for venue in venue_values if venue is not None and str(venue).strip()]
    if dot:
        tags.append(tag.upper())
    venues = {_VENUE_BY_TAG.get(tag) for tag in tags}
    if None in venues or len(venues) > 1:
        raise ValueError(f"conflicting stock venues in concept member partition: {text}")
    venue = next(iter(venues), "")
    if dot and venue != "HKEX" and len(code) != 6:
        raise ValueError(f"invalid qualified stock code in concept member partition: {text}")
    if len(code) < 6 and venue not in ("SHSE", "SZSE", "HKEX"):
        raise ValueError(f"stock code requires an explicit venue in concept member partition: {text}")
    if venue == "HKEX":
        # A bare numeric Hong Kong code needs its explicit venue after model conversion.
        original_code = text if dot else f"{code.zfill(5)}.HK"
        code = code.zfill(5)
    else:
        code = code.zfill(6)
        original_code = text if dot else code

    a_market = a_stock_market_for_code(code)
    is_a_stock = a_market is not None and (not venue or venue == a_market)
    if not is_a_stock and not any(
        (venue == market or (not venue and market != "HKEX")) and pattern.fullmatch(code)
        for market, pattern in _EXCLUDED_STOCK_CODES.items()
    ):
        raise ValueError(f"unknown or conflicting stock identity in concept member partition: {text}")
    return original_code, code, is_a_stock


def _read_pinned_rows(
    raw: bytes, expected_row_count: int, columns: tuple[str, ...] = _PARTITION_COLUMNS,
    optional_columns: tuple[str, ...] = (),
) -> list[dict[str, object]]:
    from pyarrow import BufferReader, types
    from pyarrow.parquet import ParquetFile

    partition = ParquetFile(BufferReader(raw))
    schema = partition.schema_arrow
    columns = (*columns, *(name for name in optional_columns if name in schema.names))
    if any(schema.names.count(name) != 1 for name in columns):
        raise ValueError("approved concept member partition is missing its required Parquet schema")
    if partition.metadata.num_rows != expected_row_count:
        raise ValueError("approved concept member partition row count mismatch")
    for name in columns:
        kind = schema.field(name).type
        if types.is_dictionary(kind):
            kind = kind.value_type
        is_text = types.is_string(kind) or types.is_large_string(kind)
        valid = (
            is_text
            or (name == "trading_date" and types.is_date(kind))
            or (name not in ("provider", *_MEMBER_VENUE_FIELDS) and types.is_integer(kind))
        )
        if not valid:
            raise ValueError(f"invalid approved concept member Parquet type: {name}")
    data = partition.read(columns=list(columns))
    if data.num_rows != expected_row_count:
        raise ValueError("approved concept member decoded row count mismatch")
    return data.to_pylist()


def read_approved_concept_member_partition(
    root: Path,
    board_type: str,
    board_code: str,
    trade_date: str,
    expected_sha256: str,
    expected_row_count: int,
) -> list[BoardMemberItem]:
    """Verify the pinned bytes, then accept all rows or reject the partition."""
    if not isinstance(board_type, str) or not isinstance(board_code, str):
        raise ValueError("invalid concept member partition provider or board code")
    provider = CONCEPT_PROVIDER_BY_BOARD_TYPE.get(board_type, board_type)
    if provider not in CONCEPT_PROVIDER_BY_BOARD_TYPE.values() or not _BOARD_CODE.fullmatch(board_code):
        raise ValueError("invalid concept member partition provider or board code")
    if not isinstance(trade_date, str) or date.fromisoformat(trade_date).isoformat() != trade_date:
        raise ValueError("approved concept member partition requires a canonical trade date")
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("approved concept member partition requires a SHA-256")
    if type(expected_row_count) is not int or expected_row_count < 0:
        raise ValueError("approved concept member partition requires a nonnegative row count")

    try:
        root = root.resolve(strict=True)
        path = concept_member_partition_path(root, provider, board_code, trade_date)
        raw = _read_partition_bytes(root, path)
    except OSError as exc:
        raise ValueError(
            f"cannot read approved concept member partition {board_type}:{board_code} on {trade_date}"
        ) from exc
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("approved concept member partition SHA-256 mismatch")

    items = []
    valid_row_days = (trade_date, trade_date.replace("-", ""))
    for row in _read_pinned_rows(raw, expected_row_count, optional_columns=_MEMBER_VENUE_FIELDS):
        row_day = row["trading_date"]
        if type(row_day) is date:
            row_day = row_day.isoformat()
        elif type(row_day) is int:
            row_day = str(row_day)
        row_board = row["concept_code"]
        if type(row_board) is int:
            row_board = str(row_board)
        if row["provider"] != provider or row_day not in valid_row_days or row_board != board_code:
            raise ValueError("approved concept member partition row identity mismatch")
        original_code, _, _ = _member_stock_identity(row["stock_code"], *(row.get(field) for field in _MEMBER_VENUE_FIELDS))
        items.append(BoardMemberItem(board_code=board_code, code=original_code, name="", join_date=trade_date))
    return items


def _verify_ths_catalog_pair(
    rows: list[dict[str, object]], trade_date: str, board_code: str, url_id: str, member_row_count: int,
) -> None:
    # Both IDs occupy the same alias namespace. A collision in either direction is ambiguous.
    seen: set[str] = set()
    found = False
    valid_days = (trade_date, trade_date.replace("-", ""))
    for row in rows:
        if row["provider"] != "ths" or str(row["trading_date"]) not in valid_days:
            raise ValueError("THS catalog row identity mismatch")
        code, link = str(row["concept_code"]), str(row["url_id"])
        for identifier in (code, link):
            if not _THS_ID.fullmatch(identifier) or identifier in seen:
                raise ValueError("invalid or ambiguous THS catalog identifier")
            seen.add(identifier)
        if (code, link) == (board_code, url_id):
            count = row["constituent_count"]
            if type(count) is not int or count != member_row_count:
                raise ValueError("THS catalog constituent count mismatch")
            found = True
    if not found:
        raise ValueError("requested THS code and URL ID do not share a catalog row")


def read_approved_ths_member_pair(
    root: Path,
    board_code: str,
    url_id: str,
    trade_date: str,
    catalog_sha256: str,
    catalog_row_count: int,
    member_sha256: str,
    member_row_count: int,
) -> list[BoardMemberItem]:
    """Bind two THS identifiers to one pinned board partition using its exact-day catalog."""
    if board_code == url_id or not all(
        isinstance(value, str) and _THS_ID.fullmatch(value) for value in (board_code, url_id)
    ):
        raise ValueError("expected two distinct six-digit THS identifiers")
    if not isinstance(trade_date, str) or date.fromisoformat(trade_date).isoformat() != trade_date:
        raise ValueError("THS catalog requires a canonical trade date")
    if not isinstance(catalog_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", catalog_sha256):
        raise ValueError("THS catalog requires a SHA-256")
    if not all(type(count) is int and count > 0 for count in (catalog_row_count, member_row_count)):
        raise ValueError("THS catalog and member partitions require positive row counts")

    try:
        root = root.resolve(strict=True)
        path = (
            root / "concept_catalog" / "provider=ths" / f"month={trade_date[:7]}"
            / f"concept_catalog_{trade_date}.parquet"
        )
        raw = _read_partition_bytes(root, path)
    except OSError as exc:
        raise ValueError(f"cannot read approved THS catalog on {trade_date}") from exc
    if sha256(raw).hexdigest() != catalog_sha256:
        raise ValueError("THS catalog SHA-256 mismatch")
    rows = _read_pinned_rows(raw, catalog_row_count, _THS_CATALOG_COLUMNS)
    _verify_ths_catalog_pair(rows, trade_date, board_code, url_id, member_row_count)

    items = read_approved_concept_member_partition(
        root, "ths", board_code, trade_date, member_sha256, member_row_count,
    )
    # The reader validated venue and code. A different spelling cannot add a member.
    codes = {_member_stock_identity(item.code)[1] for item in items}
    if len(codes) != member_row_count:
        raise ValueError("duplicate stock code in THS member partition")
    return items

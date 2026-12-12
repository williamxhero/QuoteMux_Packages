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


CONCEPT_PROVIDER_BY_BOARD_TYPE = {"ths": "ths", "em": "eastmoney"}
_PARTITION_COLUMNS = ("provider", "trading_date", "concept_code", "stock_code")
_BOARD_CODE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
_BARE_CODE = re.compile(r"[0-9]{1,6}")
_VENUE = r"(?:SH|SHSE|SSE|XSHG|SZ|SZSE|XSHE|BJ|BJSE|BSE|XBEI|XBSE)"
_QUALIFIED_CODE = re.compile(rf"(?:{_VENUE}\.[0-9]{{6}}|[0-9]{{6}}\.{_VENUE})", re.IGNORECASE | re.ASCII)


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


def _canonical_member_code(value: object) -> str:
    if type(value) is int:
        value = str(value)
    if isinstance(value, str):
        if _BARE_CODE.fullmatch(value):
            return value.zfill(6)
        if _QUALIFIED_CODE.fullmatch(value):
            return value
    raise ValueError("invalid stock code in approved concept member partition")


def _read_pinned_rows(raw: bytes, expected_row_count: int) -> list[dict[str, object]]:
    from pyarrow import BufferReader, types
    from pyarrow.parquet import ParquetFile

    partition = ParquetFile(BufferReader(raw))
    schema = partition.schema_arrow
    if any(schema.names.count(name) != 1 for name in _PARTITION_COLUMNS):
        raise ValueError("approved concept member partition is missing its required Parquet schema")
    if partition.metadata.num_rows != expected_row_count:
        raise ValueError("approved concept member partition row count mismatch")
    for name in _PARTITION_COLUMNS:
        kind = schema.field(name).type
        if types.is_dictionary(kind):
            kind = kind.value_type
        is_text = types.is_string(kind) or types.is_large_string(kind)
        valid = (
            is_text
            or (name == "trading_date" and types.is_date(kind))
            or (name != "provider" and types.is_integer(kind))
        )
        if not valid:
            raise ValueError(f"invalid approved concept member Parquet type: {name}")
    data = partition.read(columns=list(_PARTITION_COLUMNS))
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
    for row in _read_pinned_rows(raw, expected_row_count):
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
        items.append(BoardMemberItem(
            board_code=board_code, code=_canonical_member_code(row["stock_code"]), name="", join_date=trade_date,
        ))
    return items

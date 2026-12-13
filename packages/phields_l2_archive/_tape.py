"""Offline reconstruction for one frozen phields/a-share-l2-trades partition.

Date and prefix belong to the archive path. The pinned contents identify the
six shards even after flat local staging. Side is the archive's label, including
auction prints. The thresholds are specific to this day's comparison.
"""

from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


CALENDAR_SHA256 = "270b937a0071db50295b2ef0d644b232005d66a9e3996c30744d579890d78a4f"
FILES: dict[str, str] = {
    "00-0.parquet": "afaa6e559ed7b87752e62e431d47ebead414b07afd59e60ea0d3bda5c001bace",
    "00-1.parquet": "589676b69288ebd376d723fbd5bde01254dab444f1b525bec9894d3817abcc66",
    "30-0.parquet": "4f81932770b07ab941fe489af90442ce3367becf0e699424648ed069a29eb1b4",
    "60-0.parquet": "429259f925f3b242c268bafd62a0f274b9b6d13f5f06047ba550a2ecf189c57c",
    "60-1.parquet": "d67f6f91ea5d7f54e5fd44717c0b958485e37519496c32e783bcb6968cebfa60",
    "68-0.parquet": "d567d26d396607b9a3fab65797273d3f40296616ed44561c482429c7aad47687",
}
_DAY = "2026-11-19"
_MAIN_CENTS = {"00": 30_000_000, "60": 30_000_000, "30": 20_000_000, "68": 20_000_000}
_COLUMNS = (
    "ticker", "time_s", "tran_id", "price_x10000", "volume", "buy_order_id", "sale_order_id", "side",
)
_MAX_BYTES = 270_000_000
_I64_MAX = (1 << 63) - 1
_Amounts = tuple[int, int, int, int]


def _verified_bytes(path: Path, expected: str) -> bytes:
    # Parse exactly the snapshot that was hashed, even if the path changes.
    if not path.is_file() or path.stat().st_size > _MAX_BYTES:
        raise ValueError(f"Missing or oversized original: {path.name}")
    with path.open("rb") as stream:
        data = stream.read(_MAX_BYTES + 1)
    if len(data) > _MAX_BYTES or sha256(data).hexdigest() != expected:
        raise ValueError(f"Original digest mismatch: {path.name}")
    return data


class _Bounds(NamedTuple):
    count: int
    first: int
    last: int


def _calendar(path: Path) -> dict[str, _Bounds]:
    data = _verified_bytes(path, CALENDAR_SHA256)
    table = pq.read_table(pa.BufferReader(data), filters=[("trade_date", "=", _DAY)])
    result = {}
    for row in table.to_pylist():
        code = row["ticker"]
        prefix = row["code_prefix"]
        if (prefix not in _MAIN_CENTS or not code.startswith(prefix)
                or len(code) != 6 or not code.isascii() or not code.isdigit() or code in result):
            raise ValueError("Unexpected or duplicate calendar ticker")
        bounds = _Bounds(row["row_count"], row["min_time_s"], row["max_time_s"])
        if bounds.count <= 0 or not 33900 <= bounds.first <= bounds.last == 54000:
            raise ValueError("Invalid calendar bounds")
        result[code] = bounds
    # The fixed archive includes one depositary receipt outside the A-share scope.
    if (len(result) != 5217 or "689009" not in result
            or sum(v.count for k, v in result.items() if k != "689009") != 118_340_644):
        raise ValueError("Unexpected 2026-11-19 coverage")
    return result


class _Stock:
    """Scatter records by the archive's one-based, stock-local transaction ID."""

    def __init__(self, count: int, first: int, last: int):
        self.first, self.last = first, last
        self.times = np.zeros(count, dtype=np.int32)
        self.orders = np.empty(count, dtype=np.int64)
        self.shares = np.empty(count, dtype=np.int64)
        self.cents = np.empty(count, dtype=np.int64)

    def add(self, ids, times, orders, shares, cents) -> None:
        if ids.min() < 1 or ids.max() > self.times.size:
            raise ValueError("Transaction ID outside calendar bounds")
        if (np.diff(ids) <= 0).any() and np.unique(ids).size != ids.size:
            raise ValueError("Duplicate transaction in batch")
        positions = ids - 1
        if self.times[positions].any():
            raise ValueError("Repeated transaction across fragments")
        self.times[positions] = times
        self.orders[positions] = orders
        self.shares[positions] = shares
        self.cents[positions] = cents

    def finish(self, code: str) -> tuple[int, _Amounts]:
        # A zero (unfilled) slot must either violate the first time or follow a
        # positive time. A nondecreasing sequence also checks every interior gap.
        if (self.times[0] != self.first or self.times[-1] != self.last
                or (np.diff(self.times) < 0).any()):
            raise ValueError("Missing trades or inconsistent time order")
        if max(int(self.cents.max()), int(self.shares.max())) * self.times.size > _I64_MAX:
            raise ValueError("Potential overflow in stock totals")

        # The sign encodes the side. Only adjacent executions belong to a run.
        starts = np.flatnonzero(np.r_[True, self.orders[1:] != self.orders[:-1]])
        amounts = np.add.reduceat(self.cents, starts)
        shares = np.add.reduceat(self.shares, starts)
        buy = self.orders[starts] > 0
        main = (amounts >= _MAIN_CENTS[code[:2]]) | (shares >= 60_000)
        inflow = int(amounts[main & buy].sum())
        outflow = int(amounts[main & ~buy].sum())
        active = int(amounts[buy].sum())
        net = active - int(amounts[~buy].sum())
        return len(starts), (inflow, outflow, net, active)


def _add_batch(stocks: dict[str, _Stock], batch: pa.RecordBatch) -> None:
    if any(batch.column(name).null_count for name in _COLUMNS):
        raise ValueError("Null transaction field")
    side = batch.column("side")
    if set(pc.unique(side).to_pylist()) - {"B", "S"}:
        raise ValueError("Unknown transaction side")
    buy = pc.equal(side, "B").to_numpy(zero_copy_only=False)
    times, ids, price, volume, bid, ask = (
        batch.column(name).to_numpy() for name in _COLUMNS[1:-1]
    )
    if ((times < 33900).any() or (times > 54000).any() or (price <= 0).any()
            or (price % 100).any() or (volume <= 0).any()):
        raise ValueError("Invalid trade time, price precision or volume")
    if (bid <= 0).any() or (ask <= 0).any() or (bid == ask).any() or ((bid > ask) != buy).any():
        raise ValueError("Order identifiers disagree with transaction side")
    if int(price.max() // 100) * int(volume.max()) > _I64_MAX:
        raise ValueError("Potential transaction amount overflow")
    orders = np.where(buy, bid, -ask)
    amounts = price // 100 * volume
    groups = pc.run_end_encode(batch.column("ticker"))
    start = 0
    for code, stop in zip(groups.values.to_pylist(), groups.run_ends.to_pylist(), strict=True):
        if code not in stocks:
            raise ValueError("Transaction outside ticker partition")
        span = slice(start, stop)
        stocks[code].add(ids[span], times[span], orders[span], volume[span], amounts[span])
        start = stop


def _partition(directory: Path, prefix: str, calendar: dict[str, _Bounds]):
    # One prefix at a time bounds the scatter buffers to at most 44M trades.
    stocks = {k: _Stock(*v) for k, v in calendar.items() if k.startswith(prefix)}
    for name, digest in FILES.items():
        if not name.startswith(prefix):
            continue
        source = pa.BufferReader(_verified_bytes(directory / name, digest))
        with pq.ParquetFile(source) as parquet:
            for batch in parquet.iter_batches(batch_size=250_000, columns=list(_COLUMNS)):
                _add_batch(stocks, batch)
    for code in sorted(stocks):
        runs, amounts = stocks[code].finish(code)
        if code != "689009":
            yield code, calendar[code].count, runs, amounts


def iter_facts(directory: Path, calendar: Path) -> Iterator[tuple[str, int, int, _Amounts]]:
    """Validate the entire local snapshot before yielding ordered diagnostic rows."""
    layout = _calendar(calendar)
    names = {p.name for p in directory.glob("*.parquet") if p.resolve() != calendar.resolve()}
    if names != set(FILES):
        raise ValueError("Expected precisely the six archive shards")
    facts = []
    for prefix in sorted(_MAIN_CENTS):
        facts.extend(_partition(directory, prefix, layout))
    yield from facts

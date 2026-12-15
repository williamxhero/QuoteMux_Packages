"""Recompute five indicators from a pinned pair of SuperMind research exports."""

import csv
import gzip
import io
import json
import re
from hashlib import sha256

_DAY = "2026-11-19"
_DAYS = frozenset(f"2026-11-{d}" for d in (13, 16, 17, 18, 19, 20, 23, 24))
_SCOPE = "f46a35f56e840f2855a544fe9bd02db28215c5d7de6f4d190dbacf351f865cf3"
_PRICES = "4712d7b0c961056d12f96ea4694f95a03a43ddbfdd47d27fec7c5b65af051fe9"
_CAPITAL = "4c29e3e08c064ffe4118a59be7994271784501105c5f3985582313f7dbe22ee4"
_QUOTE = ("symbol", "quote_date", "close", "volume", "turnover_rate", "is_paused")
_VALUATION = (
    "valuation_symbol", "valuation_date", "valuation_capitalization",
    "valuation_circulating_cap", "valuation_market_cap",
    "valuation_current_market_cap", "valuation_dividend_rate",
    "valuation_dividend_rate_12_months",
)
_FIELDS = ("total_share", "float_share", "total_mv", "float_mv", "turnover_rate")


def _index(text, columns):
    rows = csv.reader(io.StringIO(text, newline=""), strict=True)
    if next(rows, None) != list(columns):
        raise ValueError("unexpected archive columns")
    indexed = {}
    for number, row in enumerate(rows):
        if len(row) != len(columns):
            raise ValueError(f"invalid record width at {number}")
        symbol, day = row[:2]
        if not re.fullmatch(r"(?:(?:60|68)[0-9]{4}\.SH|(?:00|30)[0-9]{4}\.SZ)", symbol):
            raise ValueError(f"invalid SH/SZ symbol at {number}")
        if day not in _DAYS or (symbol, day) in indexed:
            raise ValueError(f"unexpected date or duplicate at {number}")
        indexed[symbol, day] = number, row[2:]
    return indexed


def _archive(data, digest, columns):
    # Validate the exact compressed snapshot before decompressing anything.
    if type(data) is not bytes or sha256(data).hexdigest() != digest:
        raise ValueError(f"wrong snapshot for {columns[0]}")
    result = _index(gzip.decompress(data).decode("utf-8"), columns)
    if len(result) != 5223 * len(_DAYS) or len({k[0] for k in result}) != 5223:
        raise ValueError("incomplete eight-day coverage")
    return result


def _units(text, digits=0):
    if not re.fullmatch(r"[0-9]{1,18}(?:\.[0-9]{1,8})?", text):
        raise ValueError("expected a nonnegative decimal")
    whole, _, fraction = text.partition(".")
    if fraction[digits:].strip("0"):
        raise ValueError("unexpected precision")
    return int(whole + fraction[:digits].ljust(digits, "0"))


def _fixed(value, digits):
    whole, fraction = divmod(value, 10**digits)
    return f"{whole}.{fraction:0{digits}d}"


def _calculate(quote, valuation):
    cents, volume = _units(quote[0], 2), _units(quote[1])
    reported_rate = _units(quote[2], 4)
    total, floating = map(_units, valuation[:2])
    reported_caps = [_units(value, 2) for value in valuation[2:4]]
    if not (total >= floating > 0 and cents and volume and quote[3] == "0.0"):
        raise ValueError("invalid shares or non-trading quote")
    # Integer cents and shares keep both market values exact. Round only
    # the percentage, half up, to a ten-thousandth of a percentage point.
    rate, remainder = divmod(volume * 100 * 10000, floating)
    rate += int(2 * remainder >= floating)
    amounts = [total * cents, floating * cents, rate]
    normalized = [_fixed(total, 4), _fixed(floating, 4)]
    normalized.extend(_fixed(x, n) for x, n in zip(amounts, (6, 6, 4), strict=True))
    differences = [
        key for key, expected, reported in zip(
            _FIELDS[2:], amounts, [*reported_caps, reported_rate], strict=True
        ) if expected != reported
    ]
    return normalized, differences


def review(quotes: bytes, valuations: bytes, delivery: bytes | None = None) -> dict:
    """Return local comparison data. Optional delivery must match canonical CSV bytes."""
    prices = _archive(quotes, _PRICES, _QUOTE)
    capital = _archive(valuations, _CAPITAL, _VALUATION)
    if prices.keys() != capital.keys():
        raise ValueError("security/date sets differ")

    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("symbol", "trade_date", *_FIELDS))
    differences = {field: [] for field in _FIELDS[2:]}
    origins = {}
    markets = []
    for symbol, day in sorted(prices):
        if day != _DAY:
            continue
        q_index, quote = prices[symbol, day]
        v_index, valuation = capital[symbol, day]
        if quote[3] == "1.0":
            if _units(quote[1]) or _units(quote[2], 4):
                raise ValueError("nonzero volume or turnover during suspension")
            continue
        values, changed = _calculate(quote, valuation)
        writer.writerow((symbol, day, *values))
        markets.append((symbol[:6], {"SH": "SHSE", "SZ": "SZSE"}[symbol[-2:]]))
        origins[symbol] = {"quote": q_index, "valuation": v_index}
        for field in changed:
            differences[field].append(symbol)

    keys = json.dumps(markets, separators=(",", ":")).encode("ascii")
    if len(markets) != 5216 or sha256(keys).hexdigest() != _SCOPE:
        raise ValueError("unexpected target cohort")
    payload = output.getvalue().encode("ascii")
    if delivery is not None and (type(delivery) is not bytes or delivery != payload):
        raise ValueError("delivery differs from recomputed canonical CSV")
    return {
        "source": "supermind", "algorithm": "shsz-same-day-v1", "trade_date": _DAY,
        "admitted": False, "inputs": {"quote": _PRICES, "valuation": _CAPITAL},
        "scope_sha256": _SCOPE, "origins": origins, "differences": differences,
        "csv": payload, "sha256": sha256(payload).hexdigest(),
    }

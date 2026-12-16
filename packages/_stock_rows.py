from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from quotemux.infra.common import split_csv
from quotemux.stock_scope import scoped_stock_code, scoped_stock_item_code

from ._stock_scope import a_stock_market_for_code


_VENUE_FIELDS = {
    "exchange": "exchange",
    "stock_market": "stock_market",
    "market": "market",
    "交易所": "exchange",
    "所属交易所": "exchange",
    "市场": "market",
    "所属市场": "market",
}
_VENUE_ALIASES = {
    "上交所": "SHSE",
    "上海证券交易所": "SHSE",
    "沪市": "SHSE",
    "深交所": "SZSE",
    "深圳证券交易所": "SZSE",
    "深市": "SZSE",
}
STOCK_CODE_FIELDS = ("股票代码", "代码", "浠ｇ爜", "证券代码", "code", "ts_code", "SECURITY_CODE")
AUCTION_CODE_FIELDS = (*STOCK_CODE_FIELDS, "symbol")


def requested_stock_code(code: str) -> str | None:
    """Return a canonical code, an unqualified market request, or an invalid request."""
    try:
        return scoped_stock_code(code) if code.strip() else ""
    except ValueError:
        return None


def requested_stock_codes(codes: str) -> tuple[str, ...] | None:
    """Validate all explicit members before any request can use a canonical code."""
    if not isinstance(codes, str):
        return None
    members = split_csv(codes)
    if not members and codes.strip():
        return None
    try:
        return tuple(scoped_stock_code(member) for member in members)
    except ValueError:
        return None


def _text(value: object) -> str:
    return "" if pd.api.types.is_scalar(value) and pd.isna(value) else str(value).strip()


def _auction_symbol_code(symbol: str) -> str:
    # The tick API identifies a stock by a two-letter exchange followed by its code.
    if len(symbol) == 8 and symbol[:2].upper() in {"SH", "SZ", "BJ"}:
        return f"{symbol[:2]}.{symbol[2:]}"
    return symbol


def scoped_stock_row_code(
    row: pd.Series | Mapping[str, object], code_fields: tuple[str, ...] = STOCK_CODE_FIELDS, *, bound_code: str = "",
) -> str:
    """Validate every original code and venue before returning a bare stock code."""
    raw_codes = {field: _text(row.get(field)) for field in code_fields}
    if "symbol" in raw_codes:
        raw_codes["symbol"] = _auction_symbol_code(raw_codes["symbol"])
    try:
        codes = {scoped_stock_code(raw_code) for raw_code in raw_codes.values() if raw_code}
        if bound_code:
            codes.add(bound_code)
        if len(codes) != 1:
            return ""
        code, = codes
        for field, identity_field in _VENUE_FIELDS.items():
            venue = _text(row.get(field))
            if venue:
                scoped_stock_item_code({"code": code, identity_field: _VENUE_ALIASES.get(venue, venue)})
    except ValueError:
        return ""
    return code


def scoped_constituent_code(row: pd.Series | Mapping[str, object], code_fields: tuple[str, ...]) -> str:
    """Recognize an ordinary A share before discarding the observed market or code spelling."""
    if any(_text(row.get(field)).upper() in {"B股", "B股板", "CDR"} for field in _VENUE_FIELDS):
        return ""
    code = scoped_stock_row_code(row, code_fields)
    return code if a_stock_market_for_code(code) is not None else ""

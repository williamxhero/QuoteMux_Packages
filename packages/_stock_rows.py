from __future__ import annotations

import pandas as pd

from quotemux.stock_scope import scoped_stock_code, scoped_stock_item_code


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


def requested_stock_code(code: str) -> str | None:
    """Return a canonical code, an unqualified market request, or an invalid request."""
    try:
        return scoped_stock_code(code) if code.strip() else ""
    except ValueError:
        return None


def _text(value: object) -> str:
    return "" if value is None or pd.isna(value) else str(value).strip()


def scoped_stock_row_code(row: pd.Series, code_fields: tuple[str, ...] = STOCK_CODE_FIELDS) -> str:
    """Validate every original code and venue before returning a bare stock code."""
    raw_codes = (_text(row.get(field)) for field in code_fields)
    try:
        codes = {scoped_stock_code(raw_code) for raw_code in raw_codes if raw_code}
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

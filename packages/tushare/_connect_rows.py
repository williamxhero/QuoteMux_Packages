from __future__ import annotations

import pandas as pd

from quotemux.stock_scope import scoped_stock_code
from .._stock_rows import STOCK_CODE_FIELDS, scoped_stock_row_code


_HK_MARKETS = {"HK", "HKEX", "SEHK", "XHKG", "香港", "港股", "香港交易所", "香港聯合交易所", "香港联合交易所"}
_CODE_FIELDS = (*STOCK_CODE_FIELDS, "symbol")
_VENUE_FIELDS = ("exchange", "stock_market", "market", "交易所", "所属交易所", "市场", "所属市场")


def _text(value: object) -> str:
    return "" if pd.api.types.is_scalar(value) and pd.isna(value) else str(value).strip().upper()


def connect_row_code(row: pd.Series, venue: str) -> str:
    """Keep the original Tushare venue bound to the selected leg."""
    qualified = _text(row.get("ts_code"))
    code, _, suffix = qualified.partition(".")
    if suffix != venue:
        return ""
    if venue != "HK":
        try:
            bound = scoped_stock_code(qualified, venue)
        except ValueError:
            return ""
        return scoped_stock_row_code(row, _CODE_FIELDS, bound_code=bound)
    if len(code) != 5 or not code.isascii() or not code.isdecimal():
        return ""
    for field in _CODE_FIELDS:
        if _text(row.get(field)) not in {"", code, qualified}:
            return ""
    if any(venue_tag and venue_tag not in _HK_MARKETS for venue_tag in (_text(row.get(field)) for field in _VENUE_FIELDS)):
        return ""
    return code

"""Ordinary Shanghai and Shenzhen share identities used by member sources."""

import re


_A_CODE_PATTERNS = {
    "SHSE": r"^(600|601|603|605|688)[0-9]{3}$",
    "SZSE": r"^(000|001|002|003|300|301|302)[0-9]{3}$",
}
_MEMBER_INDEX = re.compile(r"(?:(?:SHSE|SZSE)\.([0-9]{6})|([0-9]{6})(?:\.(?:SH|SZ|SHSE|SZSE|CSI|SI))?)")


def member_index_code(value: object) -> str:
    match = _MEMBER_INDEX.fullmatch(str(value).strip().upper())
    if not match:
        return ""
    code = match[1] or match[2]
    # Pure B-share indexes may be quoted, but must never trigger a constituent fetch.
    if code.startswith("899") or code in {"000003", "399003", "399108"}:
        return ""
    parts = str(value).strip().upper().split(".")
    if len(parts) == 2:
        venue = parts[0] if parts[0] in {"SHSE", "SZSE"} else parts[1]
        venue = {"SHSE": "SH", "SZSE": "SZ"}.get(venue, venue)
        # The numeric member cache has one canonical provider venue per index.
        expected = "CSI" if code == "000985" else "SZ" if code.startswith("399") else "SI" if code.startswith("8") else "SH"
        if venue != expected:
            return ""
    return code


def a_stock_market_for_code(code: str) -> str | None:
    for market, pattern in _A_CODE_PATTERNS.items():
        if re.fullmatch(pattern, code):
            return market
    return None


def a_stock_condition_sql(alias: str, *, market_column: str = "market", code_column: str = "code") -> str:
    return "(" + " or ".join(
        f"({alias}.{market_column} = '{market}' and {alias}.{code_column} ~ '{pattern}')"
        for market, pattern in _A_CODE_PATTERNS.items()
    ) + ")"

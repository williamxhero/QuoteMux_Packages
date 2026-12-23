"""Daily stock observations shared by the TDX and eFinance adapters."""

import pandas as pd

from ._stock_rows import AUCTION_CODE_FIELDS, scoped_stock_row_code


def explicit_suspension(row: pd.Series) -> bool:
    value = row.get("is_suspended")
    return pd.notna(value) and value in (True, 1)


def matching_daily_rows(frame: pd.DataFrame, code: str, *, bound: bool = False) -> pd.DataFrame:
    """Only direct, single-symbol upstream responses may omit the requested code."""
    if frame.empty:
        return frame.copy()
    fields = [key for key in (*AUCTION_CODE_FIELDS, "exchange", "stock_market", "market",
                              "交易所", "所属交易所", "市场", "所属市场") if key in frame]
    if not fields:
        return frame.copy() if bound else frame.iloc[:0].copy()
    identities = frame[fields].drop_duplicates()
    accepted = [
        scoped_stock_row_code(row, AUCTION_CODE_FIELDS, bound_code=code if bound else "") == code
        for row in identities.to_dict("records")
    ]
    if all(accepted):
        return frame.copy()
    matches = pd.MultiIndex.from_frame(frame[fields]).isin(pd.MultiIndex.from_frame(identities.loc[accepted]))
    return frame.loc[matches].copy()


def daily_observations(frame: pd.DataFrame, code: str = "") -> pd.DataFrame:
    """Filter a view only. Keep the provider cache and explicit suspensions intact."""
    if frame.empty:
        return frame.copy()
    if code:
        frame = matching_daily_rows(frame, code)
        frame["code"] = code
        if "freq" in frame:
            frame = frame.loc[frame["freq"].eq("1d")]
    fields = ["open", "high", "low", "close", "volume", "amount"]
    values = frame.reindex(columns=fields).apply(pd.to_numeric, errors="coerce")
    values = values.replace([float("inf"), -float("inf")], float("nan"))
    observed = (values.notna() & values.ne(0)).any(axis=1)
    if "is_suspended" in frame:
        observed |= frame["is_suspended"].eq(True).fillna(False)
    result = frame.loc[observed].copy()
    result[fields] = values.loc[observed]
    return result.sort_values("trade_time")


def daily_metrics(frame: pd.DataFrame, code: str = "") -> pd.DataFrame:
    work = daily_observations(frame, code)
    if work.empty:
        return work
    close = pd.to_numeric(work["close"], errors="coerce")
    valid = close.where(close.gt(0))
    previous = valid.groupby(work["code"]).ffill().groupby(work["code"]).shift()
    if "pre_close" in work:
        # A source window may include sessions absent from this sparse cache.
        prior = pd.to_numeric(work["pre_close"], errors="coerce")
        previous = prior.where(prior.gt(0) & prior.lt(float("inf"))).fillna(previous)
    work["pre_close"] = previous
    work["change"] = valid - previous
    work["pct_chg"] = (work["change"] / previous * 100).replace([float("inf"), -float("inf")], float("nan"))
    return work

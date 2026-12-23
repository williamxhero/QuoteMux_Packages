"""Daily stock observations shared by the TDX and eFinance adapters."""

import pandas as pd


def explicit_suspension(row: pd.Series) -> bool:
    value = row.get("is_suspended")
    return pd.notna(value) and value in (True, 1)


def daily_observations(frame: pd.DataFrame) -> pd.DataFrame:
    """Filter a view only. Keep the provider cache and explicit suspensions intact."""
    if frame.empty:
        return frame.copy()
    values = frame.reindex(columns=["open", "high", "low", "close", "volume", "amount"])
    observed = (values.notna() & values.ne(0)).any(axis=1)
    if "is_suspended" in frame:
        observed |= frame["is_suspended"].eq(True).fillna(False)
    return frame.loc[observed].sort_values("trade_time").copy()


def daily_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    work = daily_observations(frame)
    if work.empty:
        return work
    close = pd.to_numeric(work["close"], errors="coerce")
    valid = close.where(close.gt(0))
    previous = valid.groupby(work["code"]).ffill().groupby(work["code"]).shift()
    if "pre_close" in work:
        # A cached window can begin mid-history. Never reuse a zero lag.
        prior = pd.to_numeric(work["pre_close"], errors="coerce")
        previous = previous.fillna(prior.where(prior.gt(0)))
    work["pre_close"] = previous
    work["change"] = valid - previous
    work["pct_chg"] = work["change"] / previous * 100
    return work

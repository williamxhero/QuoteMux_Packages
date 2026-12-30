from __future__ import annotations

from datetime import datetime, time, timedelta
import hashlib
import threading

import pandas as pd

from quotemux.infra.cache.store import build_cache_path, filter_frame_by_date_range, merge_cache_frame, read_cache_frame, write_cache_frame
from platform_models import AuctionItem, BSECodeMappingItem, HKConnectTargetItem, ManagementRewardItem, NineTurnItem, RankingBrokerPickItem, RankingResearchReportItem, ResearchReportItem, StockAHComparisonItem, StockArchiveItem, StockDailyBasicItem, StockDailyMarketValueItem, StockDailyValuationItem, StockFinanceIndicatorItem, StockManagerItem, StockPremarketItem, StockProfileItem, StockRiskFlagItem, SurveyItem
from quotemux.infra.common import format_date_value, normalize_stock_code, split_csv, stock_code_to_ts
from quotemux.source_packages.instance_context import current_source_instance
from quotemux.stock_scope import STOCK_FINANCIAL_MARKET_SCOPE
from .._stock_rows import AUCTION_CODE_FIELDS, STOCK_CODE_FIELDS, requested_stock_code, scoped_stock_row_code
from ._connect_rows import connect_row_code
from .helpers import cache_trade_day, normalize_date_range, normalize_period_range, plan_days, query_frame, read_cached_once, read_cached_ranges


# Tushare's bse_mapping `list_date` is the issuer's original listing date, not
# the date on which an existing issuer began using its 920 code.  The BSE's
# 2025-04-25 notice makes the first six migrations effective on 2025-05-06;
# the remaining 242 legacy listings changed codes on 2025-10-09.
_BSE_DEFAULT_CODE_MIGRATION_EFFECTIVE_DATE = "20251009"
_BSE_CODE_MIGRATION_EFFECTIVE_DATES = {
    "920167": "20250506",
    "920445": "20250506",
    "920489": "20250506",
    "920682": "20250506",
    "920799": "20250506",
    "920819": "20250506",
}


_DAILY_MARKET_LOCKS: dict[str, threading.Lock] = {}
_DAILY_MARKET_LOCKS_LOCK = threading.Lock()


def _get_daily_market_lock(trade_date: str) -> threading.Lock:
    with _DAILY_MARKET_LOCKS_LOCK:
        lock = _DAILY_MARKET_LOCKS.get(trade_date)
        if lock is None:
            lock = threading.Lock()
            _DAILY_MARKET_LOCKS[trade_date] = lock
        return lock


def _codes_from_params(code: str, codes: str) -> list[str]:
    items = []
    if code:
        items.append(normalize_stock_code(code))
    items.extend(normalize_stock_code(item) for item in split_csv(codes))
    return [item for item in dict.fromkeys(items) if item]


def _fetch_stock_archive_frame(start_value: str, end_value: str) -> pd.DataFrame:
    df = query_frame("bak_basic", start_date=start_value, end_date=end_value)
    if df.empty or "trade_date" not in df.columns:
        return pd.DataFrame()
    work = df.copy()
    work["trade_date"] = work["trade_date"].map(format_date_value)
    work["code"] = work["ts_code"].astype(str).str.split(".").str[0]
    work["exchange"] = work["ts_code"].astype(str).str.split(".").str[1].map({"SH": "SSE", "SZ": "SZSE", "BJ": "BSE"}).fillna("")
    work["market"] = work["code"].map(
        lambda value: "beijing" if value.startswith(("4", "8")) else "star_market" if value.startswith("688") else "chi_next" if value.startswith(("300", "301")) else "main_board"
    )
    work["list_status"] = "listed"
    return work[["trade_date", "code", "name", "exchange", "market", "list_status", "industry", "area"]]


def get_stock_archive(trade_date: str, code: str, name: str, industry: str, area: str, limit: int, offset: int) -> list[StockArchiveItem]:
    if not trade_date:
        return []
    cache_df = read_cached_ranges(["stocks", "catalog", "archive"], {"scope": "all"}, "trade_date", trade_date, trade_date, "day", _fetch_stock_archive_frame)
    filtered_df = filter_frame_by_date_range(cache_df, "trade_date", trade_date, trade_date)
    if filtered_df.empty or "trade_date" not in filtered_df.columns:
        return []
    if code:
        filtered_df = filtered_df[filtered_df["code"] == normalize_stock_code(code)]
    if name:
        filtered_df = filtered_df[filtered_df["name"].astype(str).str.contains(name, na=False)]
    if industry:
        filtered_df = filtered_df[filtered_df["industry"].astype(str).str.contains(industry, na=False)]
    if area:
        filtered_df = filtered_df[filtered_df["area"].astype(str).str.contains(area, na=False)]
    return [
        StockArchiveItem(
            trade_date=str(row["trade_date"]),
            code=str(row["code"]),
            name=str(row["name"]),
            exchange=str(row["exchange"]),
            market=str(row["market"]),
            list_status=str(row["list_status"]),
            industry=str(row["industry"]) if pd.notna(row["industry"]) else "",
            area=str(row["area"]) if pd.notna(row["area"]) else "",
        )
        for _, row in filtered_df.sort_values(["trade_date", "code"]).iloc[offset: offset + limit].iterrows()
    ]


def _fetch_finance_indicator_frame(code: str, start_value: str, end_value: str) -> pd.DataFrame:
    df = query_frame("fina_indicator", ts_code=stock_code_to_ts(code), start_date=start_value, end_date=end_value)
    if df.empty:
        return df
    work = df.copy()
    work["code"] = normalize_stock_code(code)
    work["report_period"] = work["end_date"].astype(str)
    return work[
        ["code", "report_period", "roe", "roa", "grossprofit_margin", "netprofit_margin", "assets_turn", "current_ratio", "debt_to_assets"]
    ].rename(
        columns={"grossprofit_margin": "gross_margin", "netprofit_margin": "net_margin", "assets_turn": "asset_turnover", "debt_to_assets": "debt_to_asset"}
    )


def get_stock_finance_indicators(code: str, codes: str, report_period: str, start_period: str, end_period: str) -> list[StockFinanceIndicatorItem]:
    actual_codes = _codes_from_params(code, codes)
    actual_start, actual_end = normalize_period_range(report_period, start_period, end_period)
    items: list[StockFinanceIndicatorItem] = []
    for actual_code in actual_codes:
        cache_df = read_cached_ranges(
            ["stocks", "finance", "indicators"],
            {"code": actual_code},
            "report_period",
            actual_start,
            actual_end,
            "quarter",
            lambda start_value, end_value: _fetch_finance_indicator_frame(actual_code, start_value, end_value),
        )
        filtered_df = filter_frame_by_date_range(cache_df, "report_period", actual_start, actual_end)
        for _, row in filtered_df.sort_values("report_period").iterrows():
            items.append(
                StockFinanceIndicatorItem(
                    code=str(row["code"]),
                    report_period=str(row["report_period"]),
                    roe=float(row["roe"]) if pd.notna(row["roe"]) else None,
                    roa=float(row["roa"]) if pd.notna(row["roa"]) else None,
                    gross_margin=float(row["gross_margin"]) if pd.notna(row["gross_margin"]) else None,
                    net_margin=float(row["net_margin"]) if pd.notna(row["net_margin"]) else None,
                    asset_turnover=float(row["asset_turnover"]) if pd.notna(row["asset_turnover"]) else None,
                    current_ratio=float(row["current_ratio"]) if pd.notna(row["current_ratio"]) else None,
                    debt_to_asset=float(row["debt_to_asset"]) if pd.notna(row["debt_to_asset"]) else None,
                )
            )
    return items


def _fetch_ah_frame(start_value: str, end_value: str) -> pd.DataFrame:
    df = query_frame("stk_ah_comparison", start_date=start_value, end_date=end_value)
    if df.empty:
        return df
    work = df.copy()
    trade_column = "trade_date" if "trade_date" in work.columns else "end_date"
    work["trade_date"] = work[trade_column].astype(str)
    work["code"] = work["ts_code"].astype(str).str.split(".").str[0]
    work["h_code"] = work["h_ts_code"].astype(str).str.split(".").str[0] if "h_ts_code" in work.columns else ""
    work["premium_ratio"] = work["compare"] if "compare" in work.columns else None
    if "name" not in work.columns:
        work["name"] = ""
    if "a_close" not in work.columns:
        work["a_close"] = None
    if "h_close" not in work.columns:
        work["h_close"] = None
    return work[["code", "name", "h_code", "trade_date", "a_close", "h_close", "premium_ratio"]]


def get_stock_ah_comparisons(code: str, trade_date: str, start_date: str, end_date: str, limit: int, offset: int) -> list[StockAHComparisonItem]:
    actual_start, actual_end = normalize_date_range(trade_date, start_date, end_date)
    cache_df = read_cached_ranges(["stocks", "indicators", "ah-comparisons"], {"scope": "all"}, "trade_date", actual_start, actual_end, "day", _fetch_ah_frame)
    filtered_df = filter_frame_by_date_range(cache_df, "trade_date", actual_start, actual_end)
    if filtered_df.empty or "trade_date" not in filtered_df.columns:
        return []
    if code:
        filtered_df = filtered_df[filtered_df["code"] == normalize_stock_code(code)]
    return [
        StockAHComparisonItem(
            code=str(row["code"]),
            name=str(row["name"]) if pd.notna(row["name"]) else "",
            h_code=str(row["h_code"]) if pd.notna(row["h_code"]) else "",
            trade_date=str(row["trade_date"]),
            a_close=float(row["a_close"]) if pd.notna(row["a_close"]) else None,
            h_close=float(row["h_close"]) if pd.notna(row["h_close"]) else None,
            premium_ratio=float(row["premium_ratio"]) if pd.notna(row["premium_ratio"]) else None,
        )
        for _, row in filtered_df.sort_values(["trade_date", "code"]).iloc[offset: offset + limit].iterrows()
    ]


def _fetch_daily_basic_frame(code: str, start_value: str, end_value: str) -> pd.DataFrame:
    df = query_frame("daily_basic", ts_code=stock_code_to_ts(code), start_date=start_value, end_date=end_value)
    if df.empty:
        return df
    work = df.copy()
    work["code"] = normalize_stock_code(code)
    work["trade_date"] = work["trade_date"].map(format_date_value)
    for column in ("turnover_rate", "volume_ratio", "pe", "pb", "ps", "pcf", "dv_ratio", "dv_ttm", "total_share", "float_share", "free_share", "total_mv", "circ_mv"):
        if column not in work.columns:
            work[column] = None
    return work[["code", "trade_date", "turnover_rate", "volume_ratio", "pe", "pb", "ps", "pcf", "dv_ratio", "dv_ttm", "total_share", "float_share", "free_share", "total_mv", "circ_mv"]]


def _fetch_daily_basic_market_frame(start_value: str, end_value: str) -> pd.DataFrame:
    del end_value
    trade_date = format_date_value(start_value).replace("-", "")
    df = query_frame("daily_basic", trade_date=trade_date)
    if df.empty:
        return df
    work = df.copy()
    work["code"] = work["ts_code"].astype(str).str.split(".").str[0]
    work["trade_date"] = work["trade_date"].map(format_date_value)
    for column in ("turnover_rate", "volume_ratio", "pe", "pb", "ps", "pcf", "dv_ratio", "dv_ttm", "total_share", "float_share", "free_share", "total_mv", "circ_mv"):
        if column not in work.columns:
            work[column] = None
    return work[["code", "trade_date", "turnover_rate", "volume_ratio", "pe", "pb", "ps", "pcf", "dv_ratio", "dv_ttm", "total_share", "float_share", "free_share", "total_mv", "circ_mv"]]


def _build_daily_frames(code: str, trade_date: str, start_date: str, end_date: str) -> pd.DataFrame:
    actual_start, actual_end = normalize_date_range(trade_date, start_date, end_date)
    return read_cached_ranges(
        ["stocks", "indicators", "daily-basic"],
        {"code": normalize_stock_code(code)},
        "trade_date",
        actual_start,
        actual_end,
        "day",
        lambda start_value, end_value: _fetch_daily_basic_frame(code, start_value, end_value),
    )


def _build_daily_market_frames(trade_date: str) -> pd.DataFrame:
    actual_start, actual_end = normalize_date_range(trade_date, "", "")
    lock = _get_daily_market_lock(actual_start)
    with lock:
        cache_path = build_cache_path("tushare", ["stocks", "indicators", "daily-basic", "market"], {"trade_date": actual_start.replace("-", "")})
        cache_df = read_cache_frame(cache_path)
        filtered_df = filter_frame_by_date_range(cache_df, "trade_date", actual_start, actual_end)
        if not _daily_market_cache_needs_fetch(filtered_df):
            return cache_df
        fetched_df = _fetch_daily_basic_market_frame(actual_start, actual_end)
        if fetched_df.empty:
            return cache_df
        merged_df = merge_cache_frame(cache_df, fetched_df, ["code", "trade_date"], ["trade_date", "code"])
        write_cache_frame(cache_path, merged_df)
        return merged_df


def _daily_market_cache_needs_fetch(frame: pd.DataFrame) -> bool:
    required_columns = {
        "code",
        "trade_date",
        "float_share",
        "free_share",
        "circ_mv",
        "dv_ratio",
        "dv_ttm",
    }
    if frame.empty or not required_columns.issubset(frame.columns):
        return True
    return any(frame[column].isna().all() for column in ("float_share", "free_share", "circ_mv", "dv_ratio", "dv_ttm"))


def get_stock_daily_basic(code: str, codes: str, trade_date: str, start_date: str, end_date: str) -> list[StockDailyBasicItem]:
    actual_codes = _codes_from_params(code, codes)
    actual_start, actual_end = normalize_date_range(trade_date, start_date, end_date)
    items: list[StockDailyBasicItem] = []
    if actual_codes == []:
        if actual_start != actual_end:
            return []
        filtered_df = filter_frame_by_date_range(_build_daily_market_frames(actual_start), "trade_date", actual_start, actual_end)
        if filtered_df.empty or "trade_date" not in filtered_df.columns or "code" not in filtered_df.columns:
            return []
        filtered_df = filtered_df.copy()
        filtered_df["trade_date"] = filtered_df["trade_date"].map(format_date_value)
        for _, row in filtered_df.sort_values(["trade_date", "code"]).iterrows():
            items.append(
                StockDailyBasicItem(
                    code=str(row["code"]),
                    trade_date=str(row["trade_date"]),
                    turnover_rate=float(row["turnover_rate"]) if pd.notna(row["turnover_rate"]) else None,
                    volume_ratio=float(row["volume_ratio"]) if pd.notna(row["volume_ratio"]) else None,
                    pe=float(row["pe"]) if pd.notna(row["pe"]) else None,
                    pb=float(row["pb"]) if pd.notna(row["pb"]) else None,
                    total_share=float(row["total_share"]) if pd.notna(row["total_share"]) else None,
                    float_share=float(row["float_share"]) if pd.notna(row["float_share"]) else None,
                    free_share=float(row["free_share"]) if pd.notna(row["free_share"]) else None,
                )
            )
        return items
    for actual_code in actual_codes:
        filtered_df = filter_frame_by_date_range(_build_daily_frames(actual_code, trade_date, start_date, end_date), "trade_date", actual_start, actual_end)
        if filtered_df.empty or "trade_date" not in filtered_df.columns or "code" not in filtered_df.columns:
            continue
        filtered_df = filtered_df.copy()
        filtered_df["trade_date"] = filtered_df["trade_date"].map(format_date_value)
        for _, row in filtered_df.sort_values("trade_date").iterrows():
            items.append(
                StockDailyBasicItem(
                    code=str(row["code"]),
                    trade_date=str(row["trade_date"]),
                    turnover_rate=float(row["turnover_rate"]) if pd.notna(row["turnover_rate"]) else None,
                    volume_ratio=float(row["volume_ratio"]) if pd.notna(row["volume_ratio"]) else None,
                    pe=float(row["pe"]) if pd.notna(row["pe"]) else None,
                    pb=float(row["pb"]) if pd.notna(row["pb"]) else None,
                    total_share=float(row["total_share"]) if pd.notna(row["total_share"]) else None,
                    float_share=float(row["float_share"]) if pd.notna(row["float_share"]) else None,
                    free_share=float(row["free_share"]) if pd.notna(row["free_share"]) else None,
                )
            )
    return items


def get_stock_daily_valuation(code: str, codes: str, trade_date: str, start_date: str, end_date: str) -> list[StockDailyValuationItem]:
    actual_codes = _codes_from_params(code, codes)
    actual_start, actual_end = normalize_date_range(trade_date, start_date, end_date)
    items: list[StockDailyValuationItem] = []
    if actual_codes == []:
        if actual_start != actual_end:
            return []
        filtered_df = filter_frame_by_date_range(_build_daily_market_frames(actual_start), "trade_date", actual_start, actual_end)
        if filtered_df.empty or "trade_date" not in filtered_df.columns or "code" not in filtered_df.columns:
            return []
        filtered_df = filtered_df.copy()
        filtered_df["trade_date"] = filtered_df["trade_date"].map(format_date_value)
        for _, row in filtered_df.sort_values(["trade_date", "code"]).iterrows():
            items.append(
                StockDailyValuationItem(
                    code=str(row["code"]),
                    trade_date=str(row["trade_date"]),
                    pe=float(row["pe"]) if pd.notna(row["pe"]) else None,
                    pb=float(row["pb"]) if pd.notna(row["pb"]) else None,
                    ps=float(row["ps"]) if pd.notna(row["ps"]) else None,
                    pcf=float(row["pcf"]) if pd.notna(row["pcf"]) else None,
                    dv_ratio=float(row["dv_ratio"]) if pd.notna(row["dv_ratio"]) else None,
                    dv_ttm=float(row["dv_ttm"]) if pd.notna(row["dv_ttm"]) else None,
                )
            )
        return items
    for actual_code in actual_codes:
        filtered_df = filter_frame_by_date_range(_build_daily_frames(actual_code, trade_date, start_date, end_date), "trade_date", actual_start, actual_end)
        if filtered_df.empty or "trade_date" not in filtered_df.columns or "code" not in filtered_df.columns:
            continue
        filtered_df = filtered_df.copy()
        filtered_df["trade_date"] = filtered_df["trade_date"].map(format_date_value)
        for _, row in filtered_df.sort_values("trade_date").iterrows():
            items.append(
                StockDailyValuationItem(
                    code=str(row["code"]),
                    trade_date=str(row["trade_date"]),
                    pe=float(row["pe"]) if pd.notna(row["pe"]) else None,
                    pb=float(row["pb"]) if pd.notna(row["pb"]) else None,
                    ps=float(row["ps"]) if pd.notna(row["ps"]) else None,
                    pcf=float(row["pcf"]) if pd.notna(row["pcf"]) else None,
                    dv_ratio=float(row["dv_ratio"]) if pd.notna(row["dv_ratio"]) else None,
                    dv_ttm=float(row["dv_ttm"]) if pd.notna(row["dv_ttm"]) else None,
                )
            )
    return items


def get_stock_daily_market_value(code: str, codes: str, trade_date: str, start_date: str, end_date: str) -> list[StockDailyMarketValueItem]:
    actual_codes = _codes_from_params(code, codes)
    actual_start, actual_end = normalize_date_range(trade_date, start_date, end_date)
    items: list[StockDailyMarketValueItem] = []
    if actual_codes == []:
        if actual_start != actual_end:
            return []
        filtered_df = filter_frame_by_date_range(_build_daily_market_frames(actual_start), "trade_date", actual_start, actual_end)
        if filtered_df.empty or "trade_date" not in filtered_df.columns or "code" not in filtered_df.columns:
            return []
        filtered_df = filtered_df.copy()
        filtered_df["trade_date"] = filtered_df["trade_date"].map(format_date_value)
        for _, row in filtered_df.sort_values(["trade_date", "code"]).iterrows():
            items.append(
                StockDailyMarketValueItem(
                    code=str(row["code"]),
                    trade_date=str(row["trade_date"]),
                    total_mv=float(row["total_mv"]) if pd.notna(row["total_mv"]) else None,
                    float_mv=float(row["circ_mv"]) if pd.notna(row["circ_mv"]) else None,
                    free_mv=None,
                )
            )
        return items
    for actual_code in actual_codes:
        filtered_df = filter_frame_by_date_range(_build_daily_frames(actual_code, trade_date, start_date, end_date), "trade_date", actual_start, actual_end)
        if filtered_df.empty or "trade_date" not in filtered_df.columns or "code" not in filtered_df.columns:
            continue
        filtered_df = filtered_df.copy()
        filtered_df["trade_date"] = filtered_df["trade_date"].map(format_date_value)
        for _, row in filtered_df.sort_values("trade_date").iterrows():
            items.append(
                StockDailyMarketValueItem(
                    code=str(row["code"]),
                    trade_date=str(row["trade_date"]),
                    total_mv=float(row["total_mv"]) if pd.notna(row["total_mv"]) else None,
                    float_mv=float(row["circ_mv"]) if pd.notna(row["circ_mv"]) else None,
                    free_mv=None,
                )
            )
    return items


def _fetch_risk_flag_frame(start_value: str, end_value: str) -> pd.DataFrame:
    df = query_frame("stock_st", start_date=start_value, end_date=end_value)
    if df.empty:
        return df
    work = df.copy()
    work["code"] = work["ts_code"].astype(str).str.split(".").str[0]
    work["name"] = work["name"] if "name" in work.columns else ""
    work["flag_type"] = work["type"].fillna("").astype(str).str.lower() if "type" in work.columns else "st"
    work["trade_date"] = work["trade_date"].astype(str) if "trade_date" in work.columns else start_value
    work["end_date"] = work["end_date"].astype(str) if "end_date" in work.columns else ""
    work["status"] = "active"
    return work[["code", "name", "flag_type", "trade_date", "end_date", "status"]]


def get_stock_risk_flags(trade_date: str, start_date: str, end_date: str, flag_type: str, status: str, limit: int, offset: int) -> list[StockRiskFlagItem]:
    actual_start, actual_end = normalize_date_range(trade_date, start_date, end_date, 180)
    filtered_df = filter_frame_by_date_range(_fetch_risk_flag_frame(actual_start, actual_end), "trade_date", actual_start, actual_end)
    if filtered_df.empty or "trade_date" not in filtered_df.columns:
        return []
    if flag_type:
        filtered_df = filtered_df[filtered_df["flag_type"] == flag_type.lower()]
    if status:
        filtered_df = filtered_df[filtered_df["status"] == status]
    return [
        StockRiskFlagItem(
            code=str(row["code"]),
            name=str(row["name"]) if pd.notna(row["name"]) else "",
            flag_type=str(row["flag_type"]),
            start_date=str(row["trade_date"]),
            end_date=str(row["end_date"]) if pd.notna(row["end_date"]) else "",
            status=str(row["status"]),
        )
        for _, row in filtered_df.sort_values(["trade_date", "code"]).iloc[offset: offset + limit].iterrows()
    ]


def get_bse_code_mappings(old_code: str, new_code: str, status: str) -> list[BSECodeMappingItem]:
    cache_df = read_cached_once(["stocks", "reference", "bse-code-mappings"], {"scope": "all"}, lambda: query_frame("bse_mapping"))
    if cache_df.empty:
        return []
    work = cache_df.copy()
    work["old_code"] = work["o_code"].astype(str).str.split(".").str[0] if "o_code" in work.columns else ""
    work["new_code"] = work["n_code"].astype(str).str.split(".").str[0] if "n_code" in work.columns else ""
    # `bse_mapping` only contains legacy-code migrations.  Its list_date is
    # deliberately ignored here: using it opens a 920-code identity before
    # that code could have traded and hides the corresponding old-code facts.
    work["effective_date"] = work["new_code"].map(_BSE_CODE_MIGRATION_EFFECTIVE_DATES).fillna(_BSE_DEFAULT_CODE_MIGRATION_EFFECTIVE_DATE)
    work["status"] = "active"
    if old_code:
        work = work[work["old_code"] == normalize_stock_code(old_code)]
    if new_code:
        work = work[work["new_code"] == normalize_stock_code(new_code)]
    if status:
        work = work[work["status"] == status]
    return [BSECodeMappingItem(old_code=str(row["old_code"]), new_code=str(row["new_code"]), effective_date=str(row["effective_date"]), status=str(row["status"])) for _, row in work.iterrows()]


_CONNECT_TARGET_LEGS = {"HK_SH": "SH", "HK_SZ": "SZ", "SH_HK": "HK", "SZ_HK": "HK"}
_CONNECT_TARGET_DIRECTIONS = {
    "": tuple(_CONNECT_TARGET_LEGS),
    "north": ("HK_SH", "HK_SZ"),
    "northbound": ("HK_SH", "HK_SZ"),
    "south": ("SH_HK", "SZ_HK"),
    "southbound": ("SH_HK", "SZ_HK"),
}
_CONNECT_TARGET_FIELDS = ("trade_date", "type", "ts_code", "name")


def _connect_target_frame(frame: pd.DataFrame, day: str, leg: str, *, cache: bool) -> pd.DataFrame:
    venue = _CONNECT_TARGET_LEGS[leg]
    rows = {}
    if cache and not set(_CONNECT_TARGET_FIELDS) <= set(frame.columns):
        return pd.DataFrame(columns=_CONNECT_TARGET_FIELDS)
    for _, row in frame.iterrows():
        code = connect_row_code(row, venue)
        if cache_trade_day(row.get("trade_date")) != day or str(row.get("type", "")).strip().upper() != leg or not code:
            if cache:
                return pd.DataFrame(columns=_CONNECT_TARGET_FIELDS)
            continue
        ts_code = f"{code}.{venue}"
        if cache and ts_code in rows:
            return pd.DataFrame(columns=_CONNECT_TARGET_FIELDS)
        name = row.get("name", "")
        rows.setdefault(ts_code, {"trade_date": day, "type": leg, "ts_code": ts_code,
                                  "name": str(name) if pd.api.types.is_scalar(name) and pd.notna(name) else ""})
    return pd.DataFrame(rows.values(), columns=_CONNECT_TARGET_FIELDS)


def _build_hk_connect_target_items(legs: tuple[str, ...], actual_date: str) -> list[HKConnectTargetItem]:
    items: dict[tuple[str, str], HKConnectTargetItem] = {}
    matched_legs = 0
    for leg in legs:
        frame = read_cached_once(
            ["stocks", "reference", "hk-connect-targets"],
            {"type": leg, "trade_date": actual_date, "market_scope": "shsz_hk_legs_v1"},
            lambda: _connect_target_frame(query_frame("stock_hsgt", trade_date=actual_date, type=leg), actual_date, leg, cache=False),
            cache_filter=lambda frame: _connect_target_frame(frame, actual_date, leg, cache=True),
        )
        matched_legs += int(not frame.empty)
        for row in frame.itertuples(index=False):
            code = row.ts_code.partition(".")[0]
            direction = "southbound" if _CONNECT_TARGET_LEGS[leg] == "HK" else "northbound"
            items.setdefault((direction, code), HKConnectTargetItem(
                code=code,
                name=row.name,
                direction=direction,
                status="active",
                effective_date=row.trade_date,
            ))
    return list(items.values()) if matched_legs == len(legs) else []


def get_hk_connect_targets(direction: str, status: str, effective_date: str) -> list[HKConnectTargetItem]:
    legs = _CONNECT_TARGET_DIRECTIONS.get(direction)
    if not legs or status not in ("", "active"):
        return []
    if effective_date:
        day = cache_trade_day(effective_date)
        if not day:
            return []
        return _build_hk_connect_target_items(legs, day)
    today = datetime.now().date()
    query_dates = ((today - timedelta(days=offset)).strftime("%Y%m%d") for offset in range(10))
    for actual_date in query_dates:
        if items := _build_hk_connect_target_items(legs, actual_date):
            return items
    return []


def get_company_profile(code: str) -> StockProfileItem | None:
    cache_df = read_cached_once(["stocks", "profile"], {"code": normalize_stock_code(code)}, lambda: query_frame("stock_company", ts_code=stock_code_to_ts(code)))
    if cache_df.empty:
        return None
    row = cache_df.iloc[0]
    return StockProfileItem(
        code=normalize_stock_code(code),
        company_name=str(row["com_name"]) if "com_name" in cache_df.columns and pd.notna(row["com_name"]) else "",
        full_name=str(row["fullname"]) if "fullname" in cache_df.columns and pd.notna(row["fullname"]) else "",
        chairman=str(row["chairman"]) if "chairman" in cache_df.columns and pd.notna(row["chairman"]) else "",
        manager=str(row["manager"]) if "manager" in cache_df.columns and pd.notna(row["manager"]) else "",
        website=str(row["website"]) if "website" in cache_df.columns and pd.notna(row["website"]) else "",
        employee_count=int(row["employees"]) if "employees" in cache_df.columns and pd.notna(row["employees"]) else None,
        main_business=str(row["main_business"]) if "main_business" in cache_df.columns and pd.notna(row["main_business"]) else "",
        office=str(row["office"]) if "office" in cache_df.columns and pd.notna(row["office"]) else "",
    )


def get_managers(code: str) -> list[StockManagerItem]:
    cache_df = read_cached_once(["stocks", "profile", "managers"], {"code": normalize_stock_code(code)}, lambda: query_frame("stk_managers", ts_code=stock_code_to_ts(code)))
    if cache_df.empty:
        return []
    return [
        StockManagerItem(
            code=normalize_stock_code(code),
            name=str(row["name"]) if "name" in cache_df.columns and pd.notna(row["name"]) else "",
            title=str(row["title"]) if "title" in cache_df.columns and pd.notna(row["title"]) else "",
            gender=str(row["gender"]) if "gender" in cache_df.columns and pd.notna(row["gender"]) else "",
            education=str(row["edu"]) if "edu" in cache_df.columns and pd.notna(row["edu"]) else "",
            begin_date=str(row["begin_date"]) if "begin_date" in cache_df.columns and pd.notna(row["begin_date"]) else "",
            end_date=str(row["end_date"]) if "end_date" in cache_df.columns and pd.notna(row["end_date"]) else "",
        )
        for _, row in cache_df.iterrows()
    ]


def get_management_rewards(code: str, start_date: str, end_date: str) -> list[ManagementRewardItem]:
    cache_df = read_cached_once(["stocks", "profile", "management-rewards"], {"code": normalize_stock_code(code)}, lambda: query_frame("stk_rewards", ts_code=stock_code_to_ts(code)))
    if cache_df.empty:
        return []
    actual_start, actual_end = normalize_date_range("", start_date, end_date, 720)
    filtered_df = filter_frame_by_date_range(cache_df, "ann_date", actual_start, actual_end)
    return [
        ManagementRewardItem(
            code=normalize_stock_code(code),
            ann_date=str(row["ann_date"]) if "ann_date" in filtered_df.columns and pd.notna(row["ann_date"]) else "",
            name=str(row["name"]) if "name" in filtered_df.columns and pd.notna(row["name"]) else "",
            title=str(row["title"]) if "title" in filtered_df.columns and pd.notna(row["title"]) else "",
            reward_amount=float(row["reward"]) if "reward" in filtered_df.columns and pd.notna(row["reward"]) else None,
            hold_amount=float(row["hold_vol"]) if "hold_vol" in filtered_df.columns and pd.notna(row["hold_vol"]) else None,
        )
        for _, row in filtered_df.sort_values("ann_date").iterrows()
    ]


_RANKING_RESEARCH_SCOPE = "shsz_ordinary_a_v1"
_REPORT_PAGE_SIZE = 2000  # Tushare caps report_rc at 3,000 rows per request.
_REPORT_MAX_PAGES = 50
_REPORT_COLUMNS = ("code", "report_date", "name", "institution", "analyst", "rating", "target_price", "title")
_REPORT_KEYS = ("report_date", "code", "institution", "title")
_RANK_REPORT_COLUMNS = (*_REPORT_KEYS, "name", "rating", "target_price")


def _scoped_research_rows(frame: pd.DataFrame, code: str = "", *, require_ts_code: bool = False) -> pd.DataFrame:
    if frame.empty:
        return frame
    if require_ts_code:
        if "ts_code" not in frame:
            return frame.iloc[:0]
        ts_codes = frame["ts_code"].astype("string").str.strip().str.upper()
        frame = frame.loc[ts_codes.str.endswith((".SH", ".SZ"), na=False)]
    work = frame.copy()
    work["code"] = [scoped_stock_row_code(row, STOCK_CODE_FIELDS, bound_code=code) for _, row in work.iterrows()]
    return work.loc[work["code"].ne("")].copy()


def _ranking_cache_scope() -> dict[str, str]:
    instance = current_source_instance()
    instance_key = hashlib.sha256(instance.instance_id.encode("utf-8")).hexdigest() if instance else "direct"
    return {"market_scope": _RANKING_RESEARCH_SCOPE, "source_instance": instance_key}


def _fetch_report_frame(start_value: str, end_value: str, code: str) -> pd.DataFrame:
    kwargs: dict[str, object] = {"start_date": start_value, "end_date": end_value}
    if code:
        kwargs["ts_code"] = stock_code_to_ts(code)
    return _prepare_report_frame(query_frame("report_rc", **kwargs), start_value, end_value, code)


def _prepare_report_frame(
    frame: pd.DataFrame, start_value: str, end_value: str, code: str = "", *, require_ts_code: bool = False,
) -> pd.DataFrame:
    work = _scoped_research_rows(frame, code, require_ts_code=require_ts_code)
    if work.empty:
        return work
    if "report_date" not in work:
        return work.iloc[:0]
    work["report_date"] = work["report_date"].map(cache_trade_day)
    work = work.loc[work["report_date"].between(cache_trade_day(start_value), cache_trade_day(end_value))].copy()
    work["institution"] = work["org_name"] if "org_name" in work.columns else ""
    work["analyst"] = work["author_name"] if "author_name" in work.columns else ""
    work["name"] = work["name"] if "name" in work.columns else ""
    if "target_price" not in work.columns:
        work["target_price"] = None
    if "report_title" in work:
        legacy_title = work["title"] if "title" in work else ""
        title = work["report_title"].astype("string")
        work["title"] = title.where(title.notna() & title.str.strip().ne(""), legacy_title)
    elif "title" not in work:
        work["title"] = ""
    if "rating" not in work.columns:
        work["rating"] = ""
    identities = (*STOCK_CODE_FIELDS, "exchange", "stock_market", "market", "交易所", "所属交易所", "市场", "所属市场")
    retained = [field for field in identities if field != "code" and field in work]
    return work[[*_REPORT_COLUMNS, *retained]]


def get_research_reports(code: str, report_date: str, start_date: str, end_date: str) -> list[ResearchReportItem]:
    requested_code = requested_stock_code(code)
    if requested_code is None:
        return []
    actual_start, actual_end = normalize_date_range(report_date, start_date, end_date, 365)
    cache_df = read_cached_ranges(
        ["stocks", "research", "reports"],
        {"code": requested_code or "all", "market_scope": STOCK_FINANCIAL_MARKET_SCOPE},
        "report_date",
        actual_start,
        actual_end,
        "day",
        lambda start_value, end_value: _fetch_report_frame(start_value, end_value, requested_code),
        extra_key_columns=("institution", "analyst", "title"),
        cache_filter=lambda frame: _scoped_research_rows(frame, requested_code),
    )
    filtered_df = filter_frame_by_date_range(cache_df, "report_date", actual_start, actual_end)
    if filtered_df.empty or "report_date" not in filtered_df.columns:
        return []
    return [
        ResearchReportItem(
            code=str(row["code"]),
            report_date=str(row["report_date"]),
            institution=str(row["institution"]) if pd.notna(row["institution"]) else "",
            analyst=str(row["analyst"]) if pd.notna(row["analyst"]) else "",
            rating=str(row["rating"]) if pd.notna(row["rating"]) else "",
            target_price=float(row["target_price"]) if pd.notna(row["target_price"]) else None,
            title=str(row["title"]) if pd.notna(row["title"]) else "",
        )
        for _, row in filtered_df.sort_values(["report_date", "code"]).iterrows()
    ]


# Registered handlers run only after the SDK has decided a fresh sample
# is needed. Never renew SQL coverage from a previously cached provider file.
def fetch_rank_research_reports(trade_date: str, start_date: str, end_date: str, limit: int) -> list[RankingResearchReportItem]:
    return get_rank_research_reports(trade_date, start_date, end_date, limit, refresh=True)


def fetch_rank_broker_monthly_picks(trade_month: str, limit: int) -> list[RankingBrokerPickItem]:
    return get_rank_broker_monthly_picks(trade_month, limit, refresh=True)


def get_rank_research_reports(trade_date: str, start_date: str, end_date: str, limit: int, *, refresh: bool = False) -> list[RankingResearchReportItem]:
    if limit <= 0:
        return []
    actual_start, actual_end = normalize_date_range(trade_date, start_date, end_date, 365)
    if not cache_trade_day(actual_start) or not cache_trade_day(actual_end) or actual_start > actual_end:
        return []

    def scoped_reports(frame: pd.DataFrame) -> pd.DataFrame:
        if frame.empty or not {*_RANK_REPORT_COLUMNS, "ts_code"}.issubset(frame.columns):
            return frame.iloc[:0]
        work = _scoped_research_rows(frame, require_ts_code=True)
        work["report_date"] = work["report_date"].map(cache_trade_day)
        work = work.loc[work["report_date"].between(actual_start, actual_end), [*_RANK_REPORT_COLUMNS, "ts_code"]].copy()
        work["target_price"] = pd.to_numeric(work["target_price"], errors="coerce").replace(
            [float("inf"), float("-inf")], float("nan"),
        )
        work = work.fillna({"name": "", "rating": "", "institution": "", "title": ""})
        distinct = work.drop_duplicates(subset=list(_RANK_REPORT_COLUMNS))
        if distinct.duplicated(subset=list(_REPORT_KEYS)).any():
            raise RuntimeError("Tushare report_rc returned conflicting duplicate reports")
        return distinct

    reports = read_cached_once(
        ["rankings", "research", "reports"],
        {"start_date": actual_start, "end_date": actual_end, **_ranking_cache_scope()},
        lambda: _fetch_ranking_report_frame(actual_start, actual_end),
        cache_filter=scoped_reports, refresh=refresh,
    )
    if reports.empty:
        return []
    ranked = reports.sort_values(list(_REPORT_KEYS)).head(limit)
    return [
        RankingResearchReportItem(
            trade_date=format_date_value(row["report_date"]),
            code=row["code"],
            name=row["name"],
            institution=row["institution"],
            rating=row["rating"],
            target_price=float(row["target_price"]) if pd.notna(row["target_price"]) else None,
            title=row["title"],
        )
        for _, row in ranked.iterrows()
    ]


def _fetch_ranking_report_frame(start_value: str, end_value: str) -> pd.DataFrame:
    pages: list[pd.DataFrame] = []
    seen_pages: set[tuple[int, ...]] = set()
    for page in range(_REPORT_MAX_PAGES):
        raw = query_frame(
            "report_rc", require_result=True, start_date=start_value, end_date=end_value,
            limit=_REPORT_PAGE_SIZE, offset=page * _REPORT_PAGE_SIZE,
        )
        if not raw.empty:
            if not {"ts_code", "report_date"}.issubset(raw.columns) or len(raw) > _REPORT_PAGE_SIZE:
                raise RuntimeError("Tushare report_rc returned an invalid page")
            signature = tuple(sorted(pd.util.hash_pandas_object(raw, index=False)))
            if signature in seen_pages:
                raise RuntimeError("Tushare report_rc repeated a page")
            seen_pages.add(signature)
            pages.append(raw)
        if len(raw) < _REPORT_PAGE_SIZE:
            frame = pd.concat(pages, ignore_index=True) if pages else pd.DataFrame()
            return _prepare_report_frame(frame, start_value, end_value, require_ts_code=True)
    raise RuntimeError("Tushare report_rc pagination did not reach the last page")


def get_rank_broker_monthly_picks(trade_month: str, limit: int, *, refresh: bool = False) -> list[RankingBrokerPickItem]:
    if limit <= 0:
        return []
    month = trade_month.strip() or datetime.now().strftime("%Y%m")
    actual_month = month.replace("-", "")
    iso_month = f"{actual_month[:4]}-{actual_month[4:]}"
    if month not in {actual_month, iso_month} or len(actual_month) != 6 or not cache_trade_day(f"{actual_month}01"):
        return []

    def scoped_month(frame: pd.DataFrame) -> pd.DataFrame:
        rows = _scoped_research_rows(frame, require_ts_code=True)
        if rows.empty or "month" not in rows:
            return rows.iloc[:0]
        months = rows["month"].astype("string").str.strip()
        work = rows.loc[months.isin((actual_month, iso_month))].copy()
        for field in ("name", "broker", "rating"):
            work[field] = work[field].fillna("") if field in work else ""
        fields = [field for field in ("code", "name", "broker", "rating", "recommend_count") if field in work]
        distinct = work.drop_duplicates(subset=fields)
        if distinct.duplicated(subset=["code", "broker"]).any():
            raise RuntimeError("Tushare broker_recommend returned conflicting duplicate picks")
        return distinct

    cache_df = read_cached_once(
        ["rankings", "research", "broker-monthly-picks"],
        {"trade_month": actual_month, **_ranking_cache_scope()},
        lambda: query_frame("broker_recommend", require_result=True, month=actual_month),
        cache_filter=scoped_month, refresh=refresh,
    )
    if cache_df.empty:
        return []
    ranked = cache_df.sort_values(["name", "code", "broker"]).head(limit)
    items: list[RankingBrokerPickItem] = []
    for index, (_, row) in enumerate(ranked.iterrows(), start=1):
        items.append(
            RankingBrokerPickItem(
                trade_month=actual_month,
                code=str(row["code"]),
                name=str(row["name"]),
                institution=str(row["broker"]),
                rank=index,
                recommend_count=int(row["recommend_count"]) if "recommend_count" in cache_df.columns and pd.notna(row["recommend_count"]) else None,
                rating=str(row["rating"]),
            )
        )
    return items


def _fetch_survey_frame(code: str, start_value: str, end_value: str) -> pd.DataFrame:
    df = query_frame("stk_surv", ts_code=stock_code_to_ts(code), start_date=start_value, end_date=end_value)
    if df.empty:
        return df
    work = df.copy()
    work["code"] = normalize_stock_code(code)
    work["survey_date"] = work["surv_date"].astype(str) if "surv_date" in work.columns else work["trade_date"].astype(str) if "trade_date" in work.columns else ""
    work["org_name"] = work["rece_org"] if "rece_org" in work.columns else ""
    work["survey_method"] = work["rece_mode"] if "rece_mode" in work.columns else ""
    work["topic"] = work["survey_content"] if "survey_content" in work.columns else ""
    work["announcement_date"] = work["ann_date"] if "ann_date" in work.columns else ""
    return work[["code", "survey_date", "org_name", "survey_method", "topic", "announcement_date"]]


def get_surveys(code: str, survey_date: str, start_date: str, end_date: str) -> list[SurveyItem]:
    actual_start, actual_end = normalize_date_range(survey_date, start_date, end_date, 365)
    cache_df = read_cached_ranges(
        ["stocks", "research", "surveys"],
        {"code": normalize_stock_code(code)},
        "survey_date",
        actual_start,
        actual_end,
        "day",
        lambda start_value, end_value: _fetch_survey_frame(code, start_value, end_value),
    )
    filtered_df = filter_frame_by_date_range(cache_df, "survey_date", actual_start, actual_end)
    if filtered_df.empty or "survey_date" not in filtered_df.columns:
        return []
    return [
        SurveyItem(
            code=str(row["code"]),
            survey_date=str(row["survey_date"]),
            org_name=str(row["org_name"]) if pd.notna(row["org_name"]) else "",
            survey_method=str(row["survey_method"]) if pd.notna(row["survey_method"]) else "",
            topic=str(row["topic"]) if pd.notna(row["topic"]) else "",
            announcement_date=str(row["announcement_date"]) if pd.notna(row["announcement_date"]) else "",
        )
        for _, row in filtered_df.sort_values("survey_date").iterrows()
    ]


def _fetch_nine_turn_frame(code: str, freq: str, start_value: str, end_value: str) -> pd.DataFrame:
    df = query_frame("stk_nineturn", ts_code=stock_code_to_ts(code), freq=freq, start_date=start_value, end_date=end_value)
    if df.empty:
        return df
    work = df.copy()
    work["code"] = normalize_stock_code(code)
    time_column = "trade_time" if "trade_time" in work.columns else "trade_date"
    work["trade_time"] = pd.to_datetime(work[time_column], format="mixed", errors="coerce").dt.strftime("%Y-%m-%d")
    work["freq"] = freq
    work["setup_index"] = work["up_count"] if "up_count" in work.columns else work["down_count"] if "down_count" in work.columns else None
    work["countdown_index"] = work["nine_up_turn"] if "nine_up_turn" in work.columns else work["nine_down_turn"] if "nine_down_turn" in work.columns else None
    work["signal"] = work.apply(
        lambda row: "nine_up" if str(row.get("nine_up_turn", "")) in {"1", "True", "true"} else "nine_down" if str(row.get("nine_down_turn", "")) in {"1", "True", "true"} else "",
        axis=1,
    )
    return work.dropna(subset=["trade_time"])[["code", "trade_time", "freq", "setup_index", "countdown_index", "signal"]]


def get_nine_turn(code: str, freq: str, trade_date: str, start_date: str, end_date: str) -> list[NineTurnItem]:
    actual_freq = freq or "daily"
    actual_start, actual_end = normalize_date_range(trade_date, start_date, end_date, 120)
    cache_df = read_cached_ranges(
        ["stocks", "signals", "nine-turn"],
        {"code": normalize_stock_code(code), "freq": actual_freq},
        "trade_time",
        actual_start,
        actual_end,
        "day",
        lambda start_value, end_value: _fetch_nine_turn_frame(code, actual_freq, start_value, end_value),
    )
    filtered_df = filter_frame_by_date_range(cache_df, "trade_time", actual_start, actual_end)
    if filtered_df.empty or "trade_time" not in filtered_df.columns:
        return []
    return [
        NineTurnItem(
            code=str(row["code"]),
            trade_time=str(row["trade_time"])[:10],
            freq=str(row["freq"]),
            setup_index=int(row["setup_index"]) if pd.notna(row["setup_index"]) else None,
            countdown_index=int(row["countdown_index"]) if pd.notna(row["countdown_index"]) else None,
            signal=str(row["signal"]) if pd.notna(row["signal"]) else "",
        )
        for _, row in filtered_df.sort_values("trade_time").iterrows()
    ]


def _fetch_premarket_frame(start_value: str, end_value: str) -> pd.DataFrame:
    df = query_frame("stk_premarket", start_date=start_value, end_date=end_value)
    if df.empty:
        return df
    work = df.copy()
    if "ts_code" not in work.columns:
        return pd.DataFrame()
    work["code"] = work["ts_code"].astype(str).str.split(".").str[0]
    work["trade_date"] = work["trade_date"].astype(str)
    work["limit_up"] = work["up_limit"] if "up_limit" in work.columns else None
    work["limit_down"] = work["down_limit"] if "down_limit" in work.columns else None
    return work[["code", "trade_date", "total_share", "float_share", "limit_up", "limit_down"]]


def _fetch_premarket_fallback_frame(code: str, start_value: str, end_value: str) -> pd.DataFrame:
    ts_code = stock_code_to_ts(code)
    rows: list[dict[str, object]] = []
    for day in plan_days(start_value, end_value):
        basic_df = query_frame("daily_basic", ts_code=ts_code, start_date=day, end_date=day)
        limit_df = query_frame("stk_limit", trade_date=day)
        limit_row = pd.Series(dtype=object)
        if not limit_df.empty and "ts_code" in limit_df.columns:
            matched_limit = limit_df[limit_df["ts_code"].astype(str) == ts_code]
            if not matched_limit.empty:
                limit_row = matched_limit.iloc[0]
        basic_row = pd.Series(dtype=object)
        if not basic_df.empty:
            basic_row = basic_df.iloc[0]
        if basic_row.empty and limit_row.empty:
            continue
        rows.append(
            {
                "code": normalize_stock_code(code),
                "trade_date": format_date_value(day),
                "total_share": basic_row.get("total_share"),
                "float_share": basic_row.get("float_share"),
                "limit_up": limit_row.get("up_limit"),
                "limit_down": limit_row.get("down_limit"),
            }
        )
    return pd.DataFrame(rows)


def _fetch_premarket_market_limit_frame(start_value: str, end_value: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for day in plan_days(start_value, end_value):
        limit_df = query_frame("stk_limit", trade_date=day)
        if limit_df.empty or "ts_code" not in limit_df.columns:
            continue
        work = limit_df.copy()
        work["code"] = work["ts_code"].astype(str).str.split(".").str[0]
        work["trade_date"] = format_date_value(day)
        work["total_share"] = None
        work["float_share"] = None
        work["limit_up"] = work["up_limit"] if "up_limit" in work.columns else None
        work["limit_down"] = work["down_limit"] if "down_limit" in work.columns else None
        frames.append(work[["code", "trade_date", "total_share", "float_share", "limit_up", "limit_down"]])
    if frames == []:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def get_premarket(code: str, trade_date: str, start_date: str, end_date: str) -> list[StockPremarketItem]:
    actual_start, actual_end = normalize_date_range(trade_date, start_date, end_date, 30)
    actual_code = normalize_stock_code(code)
    source_df = _fetch_premarket_frame(actual_start, actual_end)
    filtered_df = filter_frame_by_date_range(source_df, "trade_date", actual_start, actual_end)
    if actual_code != "" and not filtered_df.empty and "code" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["code"] == actual_code]
    if actual_code == "" and (filtered_df.empty or "code" not in filtered_df.columns):
        filtered_df = _fetch_premarket_market_limit_frame(actual_start, actual_end)
    if filtered_df.empty or "code" not in filtered_df.columns:
        filtered_df = _fetch_premarket_fallback_frame(code, actual_start, actual_end)
    if filtered_df.empty or "trade_date" not in filtered_df.columns:
        return []
    return [
        StockPremarketItem(
            code=str(row["code"]),
            trade_date=str(row["trade_date"]),
            total_share=float(row["total_share"]) if pd.notna(row["total_share"]) else None,
            float_share=float(row["float_share"]) if pd.notna(row["float_share"]) else None,
            limit_up=float(row["limit_up"]) if pd.notna(row["limit_up"]) else None,
            limit_down=float(row["limit_down"]) if pd.notna(row["limit_down"]) else None,
        )
        for _, row in filtered_df.sort_values(["trade_date", "code"]).iterrows()
    ]


_AUCTION_VALUES = ("price", "volume", "amount")
_AUCTION_FIELDS = ("code", "trade_date", "auction_time", *_AUCTION_VALUES, "session")


def _usable_auction_cache(frame: pd.DataFrame, code: str, session: str) -> pd.DataFrame:
    if frame.empty or not frame.columns.is_unique or not set(_AUCTION_FIELDS).issubset(frame.columns):
        return pd.DataFrame(columns=_AUCTION_FIELDS)
    days = frame["trade_date"].map(cache_trade_day)
    if days.eq("").any():
        # A row with no identifiable day prevents any day in this file from proving coverage.
        return pd.DataFrame(columns=_AUCTION_FIELDS)

    codes = frame.apply(scoped_stock_row_code, axis=1, args=(AUCTION_CODE_FIELDS,))
    valid = codes.eq(code) if code else codes.ne("")
    valid &= frame["session"].eq(session).fillna(False)
    valid &= frame["auction_time"].isna() | frame["auction_time"].map(lambda value: isinstance(value, str))
    projected = {"trade_date": days, "code": codes}
    for field in _AUCTION_VALUES:
        raw = frame[field]
        number = pd.to_numeric(raw, errors="coerce")
        valid &= raw.isna() | (number.abs() < float("inf"))
        projected[field] = number

    # A valid row on a poisoned date must not suppress its refill.
    usable = valid & ~days.isin(days.loc[~valid])
    return frame.loc[usable, list(_AUCTION_FIELDS)].assign(**{field: values.loc[usable] for field, values in projected.items()})


def _fetch_auction_day(code: str, session: str, trade_date: str) -> pd.DataFrame:
    api_name = "stk_auction_o" if session == "open" else "stk_auction_c"
    df = query_frame(api_name, trade_date=trade_date)
    if df.empty:
        return df
    codes = df.apply(scoped_stock_row_code, axis=1, args=(AUCTION_CODE_FIELDS,))
    in_scope = codes.eq(code) if code else codes.ne("")
    if "trade_date" in df:
        raw_days = df["trade_date"]
        in_scope &= raw_days.isna() | raw_days.eq("") | raw_days.map(cache_trade_day).eq(trade_date)
    work = df.loc[in_scope].assign(code=codes.loc[in_scope])
    if work.empty:
        return work
    work["trade_date"] = trade_date
    work["auction_time"] = (
        work["trade_time"].map(lambda value: str(value) if isinstance(value, (datetime, time)) else value)
        if "trade_time" in work else ""
    )
    work["price"] = work["price"] if "price" in work.columns else work["match_price"] if "match_price" in work.columns else None
    work["volume"] = work["vol"] if "vol" in work.columns else work["volume"] if "volume" in work.columns else None
    work["amount"] = work["amount"] if "amount" in work else None
    work["session"] = session
    return _usable_auction_cache(work, code, session)


def get_auctions(code: str, session: str, trade_date: str, start_date: str, end_date: str) -> list[AuctionItem]:
    requested_code = requested_stock_code(code)
    if requested_code is None:
        return []
    actual_session = session or "open"
    actual_start, actual_end = normalize_date_range(trade_date, start_date, end_date, 30)

    def fetch_range(start: str, end: str) -> pd.DataFrame:
        frames = [_fetch_auction_day(requested_code, actual_session, day) for day in plan_days(start, end)]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    cache_df = read_cached_ranges(
        ["stocks", "quotes", "auctions"],
        {"code": requested_code, "session": actual_session, "market_scope": STOCK_FINANCIAL_MARKET_SCOPE},
        "trade_date",
        actual_start,
        actual_end,
        "day",
        fetch_range,
        cache_filter=lambda frame: _usable_auction_cache(frame, requested_code, actual_session),
    )
    filtered_df = filter_frame_by_date_range(cache_df, "trade_date", actual_start, actual_end)
    if filtered_df.empty or "trade_date" not in filtered_df.columns:
        return []
    return [
        AuctionItem(
            code=str(row["code"]),
            trade_date=str(row["trade_date"]),
            auction_time=str(row["auction_time"]) if pd.notna(row["auction_time"]) else "",
            price=float(row["price"]) if pd.notna(row["price"]) else None,
            volume=float(row["volume"]) if pd.notna(row["volume"]) else None,
            amount=float(row["amount"]) if pd.notna(row["amount"]) else None,
            session=str(row["session"]) if pd.notna(row["session"]) else "",
        )
        for _, row in filtered_df.sort_values(["trade_date", "auction_time"]).iterrows()
    ]



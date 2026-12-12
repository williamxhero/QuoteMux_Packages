from __future__ import annotations

from datetime import date

import pandas as pd

from quotemux.infra.cache.store import filter_frame_by_date_range, normalize_day_key
from platform_models import AuctionItem, BlockTradeItem, ConnectActiveTop10Item, ConnectCapitalFlowItem, ConnectQuotaItem, DragonTigerInstitutionItem, DragonTigerItem, HotMoneyDetailItem, HotMoneyProfileItem
from quotemux.infra.common import normalize_stock_code, split_csv, stock_code_to_ts
from quotemux.stock_scope import STOCK_FINANCIAL_MARKET_SCOPE, scoped_stock_code, scoped_stock_item_code
from .._stock_rows import requested_stock_code, scoped_stock_row_code
from .helpers import normalize_date_range, plan_days, query_frame, read_cached_once, read_cached_ranges
from .stocks import get_auctions


CONNECT_TOP10_MARKETS = {
    "northbound": [("northbound_sh", "hsgt_top10", "1"), ("northbound_sz", "hsgt_top10", "3")],
    "southbound": [("southbound_sh", "ggt_top10", "2"), ("southbound_sz", "ggt_top10", "4")],
    "sh_connect": [("northbound_sh", "hsgt_top10", "1")],
    "sz_connect": [("northbound_sz", "hsgt_top10", "3")],
    "sh_hk": [("southbound_sh", "ggt_top10", "2")],
    "sz_hk": [("southbound_sz", "ggt_top10", "4")],
    "沪股通": [("northbound_sh", "hsgt_top10", "1")],
    "深股通": [("northbound_sz", "hsgt_top10", "3")],
    "港股通": [("southbound_sh", "ggt_top10", "2"), ("southbound_sz", "ggt_top10", "4")],
}
CONNECT_TOP10_DEFAULT_MARKETS = [
    ("northbound_sh", "hsgt_top10", "1"),
    ("northbound_sz", "hsgt_top10", "3"),
    ("southbound_sh", "ggt_top10", "2"),
    ("southbound_sz", "ggt_top10", "4"),
]


def _amount_wan_to_yuan(value: object) -> object:
    if value is None:
        return None
    return pd.to_numeric(value, errors="coerce") * 10000


def _fetch_connect_flow_frame(start_value: str, end_value: str) -> pd.DataFrame:
    df = query_frame("moneyflow_hsgt", start_date=start_value, end_date=end_value)
    if df.empty:
        return df
    rows: list[dict[str, object]] = []
    for _, row in df.iterrows():
        trade_date = str(row["trade_date"])
        northbound_net = row.get("north_money")
        sh_connect_net = row.get("hgt")
        sz_connect_net = row.get("sgt")
        if pd.isna(northbound_net):
            northbound_net = float(sh_connect_net) + float(sz_connect_net) if pd.notna(sh_connect_net) and pd.notna(sz_connect_net) else None
        rows.extend(
            [
                {"trade_date": trade_date, "market": "northbound", "buy_amount": None, "sell_amount": None, "net_amount": _amount_wan_to_yuan(northbound_net)},
                {"trade_date": trade_date, "market": "southbound", "buy_amount": None, "sell_amount": None, "net_amount": _amount_wan_to_yuan(row.get("south_money"))},
                {"trade_date": trade_date, "market": "sh_connect", "buy_amount": None, "sell_amount": None, "net_amount": _amount_wan_to_yuan(sh_connect_net)},
                {"trade_date": trade_date, "market": "sz_connect", "buy_amount": None, "sell_amount": None, "net_amount": _amount_wan_to_yuan(sz_connect_net)},
                {"trade_date": trade_date, "market": "sh_hk", "buy_amount": None, "sell_amount": None, "net_amount": _amount_wan_to_yuan(row.get("ggt_ss"))},
                {"trade_date": trade_date, "market": "sz_hk", "buy_amount": None, "sell_amount": None, "net_amount": _amount_wan_to_yuan(row.get("ggt_sz"))},
            ]
        )
    return pd.DataFrame(rows)


def get_connect_capital_flow(trade_date: str, start_date: str, end_date: str) -> list[ConnectCapitalFlowItem]:
    actual_start, actual_end = normalize_date_range(trade_date, start_date, end_date, 120)
    cache_df = read_cached_ranges(["markets", "connect", "capital-flow"], {"scope": "all"}, "trade_date", actual_start, actual_end, "day", _fetch_connect_flow_frame, extra_key_columns=("market",))
    filtered_df = filter_frame_by_date_range(cache_df, "trade_date", actual_start, actual_end)
    if filtered_df.empty or "trade_date" not in filtered_df.columns:
        return []
    filtered_df = filtered_df.drop_duplicates(subset=["trade_date", "market"], keep="last")
    return [
        ConnectCapitalFlowItem(
            trade_date=str(row["trade_date"]),
            market=str(row["market"]),
            buy_amount=float(row["buy_amount"]) if pd.notna(row["buy_amount"]) else None,
            sell_amount=float(row["sell_amount"]) if pd.notna(row["sell_amount"]) else None,
            net_amount=float(row["net_amount"]) if pd.notna(row["net_amount"]) else None,
        )
        for _, row in filtered_df.sort_values(["trade_date", "market"]).iterrows()
    ]


def get_connect_quotas(trade_date: str, start_date: str, end_date: str, market_type: str) -> list[ConnectQuotaItem]:
    actual_start, actual_end = normalize_date_range(trade_date, start_date, end_date, 120)
    cache_df = read_cached_ranges(["markets", "connect", "quotas"], {"scope": "all"}, "trade_date", actual_start, actual_end, "day", _fetch_connect_quota_frame)
    filtered_df = filter_frame_by_date_range(cache_df, "trade_date", actual_start, actual_end)
    if filtered_df.empty or "trade_date" not in filtered_df.columns:
        return []
    if market_type:
        filtered_df = filtered_df[filtered_df["market"] == market_type]
    return [
        ConnectQuotaItem(
            trade_date=str(row["trade_date"]),
            market=str(row["market"]),
            quota_total=float(row["quota_total"]) if pd.notna(row["quota_total"]) else None,
            quota_balance=float(row["quota_balance"]) if pd.notna(row["quota_balance"]) else None,
            quota_used=float(row["quota_used"]) if pd.notna(row["quota_used"]) else None,
        )
        for _, row in filtered_df.sort_values(["trade_date", "market"]).iterrows()
    ]


def _fetch_connect_quota_frame(start_value: str, end_value: str) -> pd.DataFrame:
    df = query_frame("moneyflow_hsgt", start_date=start_value, end_date=end_value)
    if df.empty:
        return df
    quota_map = {
        "northbound": 1040.0,
        "southbound": 840.0,
        "sh_hk": 420.0,
        "sz_hk": 420.0,
    }
    rows: list[dict[str, object]] = []
    for _, row in df.iterrows():
        trade_date = str(row["trade_date"])
        values = {
            "northbound": row.get("north_money"),
            "southbound": row.get("south_money"),
            "sh_hk": row.get("ggt_ss"),
            "sz_hk": row.get("ggt_sz"),
        }
        for market, quota_used in values.items():
            quota_total = quota_map[market]
            quota_balance = None
            if pd.notna(quota_used):
                quota_balance = quota_total - float(quota_used)
            rows.append(
                {
                    "trade_date": trade_date,
                    "market": market,
                    "quota_total": quota_total,
                    "quota_balance": quota_balance,
                    "quota_used": quota_used,
                }
            )
    return pd.DataFrame(rows)


def _connect_top10_amount_columns(api_name: str, market_value: str) -> tuple[str, str, str]:
    if api_name == "hsgt_top10" and market_value == "1":
        return "sh_buy", "sh_sell", "sh_net_amount"
    if api_name == "hsgt_top10" and market_value == "3":
        return "sz_buy", "sz_sell", "sz_net_amount"
    if api_name == "ggt_top10" and market_value == "2":
        return "sh_buy", "sh_sell", "sh_net_amount"
    if api_name == "ggt_top10" and market_value == "4":
        return "sz_buy", "sz_sell", "sz_net_amount"
    return "buy", "sell", "net_amount"


def _fetch_connect_top10_day(trade_date: str, market_label: str, api_name: str, market_value: str) -> pd.DataFrame:
    df = query_frame(api_name, trade_date=trade_date, market_type=market_value)
    if df.empty:
        return df
    work = df.copy()
    work["trade_date"] = trade_date
    work["market"] = market_label
    work["code"] = work["ts_code"].astype(str).str.split(".").str[0] if "ts_code" in work.columns else ""
    work["rank"] = work["rank"] if "rank" in work.columns else range(1, len(work) + 1)
    buy_column, sell_column, net_column = _connect_top10_amount_columns(api_name, market_value)
    work["buy_amount"] = work[buy_column] if buy_column in work.columns else None
    work["sell_amount"] = work[sell_column] if sell_column in work.columns else None
    work["net_amount"] = work[net_column] if net_column in work.columns else None
    return work[["trade_date", "market", "code", "name", "rank", "buy_amount", "sell_amount", "net_amount"]]


def get_connect_active_top10(trade_date: str, start_date: str, end_date: str, market_type: str, limit: int) -> list[ConnectActiveTop10Item]:
    actual_start, actual_end = normalize_date_range(trade_date, start_date, end_date, 30)
    type_values = CONNECT_TOP10_MARKETS.get(market_type, CONNECT_TOP10_DEFAULT_MARKETS if market_type == "" else [])
    items: list[ConnectActiveTop10Item] = []
    for market_label, api_name, market_value in type_values:
        days = plan_days(actual_start, actual_end)
        filtered_df = pd.concat([_fetch_connect_top10_day(day, market_label, api_name, market_value) for day in days], ignore_index=True) if days else pd.DataFrame()
        if filtered_df.empty or "trade_date" not in filtered_df.columns:
            continue
        for _, row in filtered_df.sort_values(["trade_date", "rank"]).head(limit).iterrows():
            items.append(
                ConnectActiveTop10Item(
                    trade_date=str(row["trade_date"]),
                    market=str(row["market"]),
                    code=str(row["code"]),
                    name=str(row["name"]) if pd.notna(row["name"]) else "",
                    rank=int(row["rank"]) if pd.notna(row["rank"]) else None,
                    buy_amount=float(row["buy_amount"]) if pd.notna(row["buy_amount"]) else None,
                    sell_amount=float(row["sell_amount"]) if pd.notna(row["sell_amount"]) else None,
                    net_amount=float(row["net_amount"]) if pd.notna(row["net_amount"]) else None,
                )
            )
    return items[:limit]


def _scoped_block_trade_frame(frame: pd.DataFrame, requested_code: str) -> pd.DataFrame:
    if frame.empty:
        return frame

    def row_code(row: pd.Series) -> str:
        identity = row.to_dict()
        code = identity.get("code", "")
        if pd.isna(code) or not str(code).strip():
            identity["code"] = identity.get("ts_code", "")
        try:
            code = scoped_stock_item_code(identity)
        except ValueError:
            return ""
        return code if not requested_code or code == requested_code else ""

    codes = frame.apply(row_code, axis=1)
    in_scope = codes != ""
    return frame.loc[in_scope].assign(code=codes.loc[in_scope])


def _fetch_block_trade_frame(start_value: str, end_value: str, code: str) -> pd.DataFrame:
    kwargs: dict[str, object] = {"start_date": start_value, "end_date": end_value}
    if code:
        kwargs["ts_code"] = stock_code_to_ts(code)
    work = _scoped_block_trade_frame(query_frame("block_trade", **kwargs), code)
    if work.empty:
        return work
    work["trade_date"] = work["trade_date"].astype(str)
    if "name" not in work.columns:
        work["name"] = ""
    work["buyer"] = work["buyer"] if "buyer" in work.columns else ""
    work["seller"] = work["seller"] if "seller" in work.columns else ""
    return work[["trade_date", "code", "name", "price", "vol", "amount", "buyer", "seller"]].rename(columns={"vol": "volume"})


def get_block_trades(trade_date: str, start_date: str, end_date: str, code: str, limit: int) -> list[BlockTradeItem]:
    try:
        requested_code = scoped_stock_code(code) if code.strip() else ""
    except ValueError:
        return []
    actual_start, actual_end = normalize_date_range(trade_date, start_date, end_date, 30)
    cache_df = read_cached_ranges(
        ["markets", "events", "block-trades"],
        {"code": requested_code or "all", "market_scope": STOCK_FINANCIAL_MARKET_SCOPE},
        "trade_date",
        actual_start,
        actual_end,
        "day",
        lambda start_value, end_value: _fetch_block_trade_frame(start_value, end_value, requested_code),
        extra_key_columns=("buyer", "seller", "price", "volume", "amount"),
    )
    filtered_df = filter_frame_by_date_range(cache_df, "trade_date", actual_start, actual_end)
    filtered_df = _scoped_block_trade_frame(filtered_df, requested_code)
    if filtered_df.empty or "trade_date" not in filtered_df.columns:
        return []
    return [
        BlockTradeItem(
            trade_date=str(row["trade_date"]),
            code=str(row["code"]),
            name=str(row["name"]) if pd.notna(row["name"]) else "",
            price=float(row["price"]) if pd.notna(row["price"]) else None,
            volume=float(row["volume"]) if pd.notna(row["volume"]) else None,
            amount=float(row["amount"]) if pd.notna(row["amount"]) else None,
            buyer=str(row["buyer"]) if pd.notna(row["buyer"]) else "",
            seller=str(row["seller"]) if pd.notna(row["seller"]) else "",
        )
        for _, row in filtered_df.sort_values(["trade_date", "code"]).head(limit).iterrows()
    ]


def _scoped_stock_event_frame(frame: pd.DataFrame, requested_code: str = "") -> pd.DataFrame:
    if frame.empty:
        return frame
    codes = frame.apply(scoped_stock_row_code, axis=1)
    in_scope = (codes == requested_code) if requested_code else (codes != "")
    return frame.loc[in_scope].assign(code=codes.loc[in_scope])


_STOCK_EVENT_AMOUNTS = ("buy_amount", "sell_amount", "net_amount")
_STOCK_EVENT_IDENTITY = ("trade_date", "code", "name")
_DRAGON_TIGER_FIELDS = (*_STOCK_EVENT_IDENTITY, "reason", *_STOCK_EVENT_AMOUNTS)
_DRAGON_TIGER_INST_FIELDS = (*_STOCK_EVENT_IDENTITY, *_STOCK_EVENT_AMOUNTS, "institution_count")
_HOT_MONEY_DETAIL_FIELDS = (*_STOCK_EVENT_IDENTITY, "stock_name", *_STOCK_EVENT_AMOUNTS)


def _cache_trade_day(value: object) -> str:
    try:
        day = normalize_day_key(value.strip() if isinstance(value, str) else value)
    except (TypeError, ValueError):
        return ""
    if not day or isinstance(value, date):
        return day
    # strptime also accepts some noncanonical dates, such as a seven-digit day.
    iso_day = f"{day[:4]}-{day[4:6]}-{day[6:]}"
    return day if str(value).strip() in {day, iso_day} else ""


def _usable_stock_event_cache(
    frame: pd.DataFrame, fields: tuple[str, ...], text_fields: tuple[str, ...], requested_code: str = "",
) -> pd.DataFrame:
    if frame.empty or not frame.columns.is_unique or not set(fields).issubset(frame.columns):
        return pd.DataFrame(columns=fields)

    days = frame["trade_date"].map(_cache_trade_day)
    if (days == "").any():
        # Without a day for every row, none of this file's existing coverage can be attributed safely.
        return pd.DataFrame(columns=fields)
    codes = frame.apply(scoped_stock_row_code, axis=1)
    valid = (codes == requested_code) if requested_code else (codes != "")
    for field in text_fields:
        valid &= frame[field].isna() | frame[field].map(lambda value: isinstance(value, str))

    projected = {"trade_date": days, "code": codes}
    numeric_fields = _STOCK_EVENT_AMOUNTS + (("institution_count",) if "institution_count" in fields else ())
    for field in numeric_fields:
        raw = frame[field]
        number = pd.to_numeric(raw, errors="coerce")
        finite = number.abs() < float("inf")
        if field == "institution_count":
            finite &= (number >= 0) & (number % 1 == 0)
        valid &= raw.isna() | finite
        projected[field] = number

    # A good row in the same cached day cannot establish coverage for the missing rows.
    bad_days = days.loc[~valid]
    usable = valid & ~days.isin(bad_days)
    return frame.loc[usable].assign(**{field: values.loc[usable] for field, values in projected.items()})


def _fetch_dragon_tiger_frame(start_value: str, end_value: str, code: str) -> pd.DataFrame:
    kwargs: dict[str, object] = {"start_date": start_value, "end_date": end_value}
    if code:
        kwargs["ts_code"] = stock_code_to_ts(code)
    work = _scoped_stock_event_frame(query_frame("top_list", **kwargs), code)
    if work.empty:
        return work
    work["trade_date"] = work["trade_date"].astype(str)
    if "name" not in work:
        work["name"] = ""
    if "reason" not in work:
        work["reason"] = ""
    work["buy_amount"] = work["l_buy"] if "l_buy" in work.columns else None
    work["sell_amount"] = work["l_sell"] if "l_sell" in work.columns else None
    work["net_amount"] = work["net_amount"] if "net_amount" in work.columns else None
    return work[list(_DRAGON_TIGER_FIELDS)]


def get_dragon_tiger(trade_date: str, start_date: str, end_date: str, code: str, limit: int) -> list[DragonTigerItem]:
    requested_code = requested_stock_code(code)
    if requested_code is None:
        return []
    actual_start, actual_end = normalize_date_range(trade_date, start_date, end_date, 30)
    cache_df = read_cached_ranges(
        ["markets", "participants", "dragon-tiger"],
        {"code": requested_code or "all", "market_scope": STOCK_FINANCIAL_MARKET_SCOPE},
        "trade_date",
        actual_start,
        actual_end,
        "day",
        lambda start_value, end_value: _fetch_dragon_tiger_frame(start_value, end_value, requested_code),
        extra_key_columns=("reason",),
        cache_filter=lambda frame: _usable_stock_event_cache(frame, _DRAGON_TIGER_FIELDS, ("name", "reason"), requested_code),
    )
    filtered_df = filter_frame_by_date_range(cache_df, "trade_date", actual_start, actual_end)
    if filtered_df.empty or "trade_date" not in filtered_df.columns:
        return []
    return [
        DragonTigerItem(
            trade_date=str(row["trade_date"]),
            code=str(row["code"]),
            name=str(row["name"]) if pd.notna(row["name"]) else "",
            reason=str(row["reason"]) if pd.notna(row["reason"]) else "",
            buy_amount=float(row["buy_amount"]) if pd.notna(row["buy_amount"]) else None,
            sell_amount=float(row["sell_amount"]) if pd.notna(row["sell_amount"]) else None,
            net_amount=float(row["net_amount"]) if pd.notna(row["net_amount"]) else None,
        )
        for _, row in filtered_df.sort_values(["trade_date", "code"]).head(limit).iterrows()
    ]


def _fetch_dragon_tiger_inst_frame(start_value: str, end_value: str, code: str) -> pd.DataFrame:
    kwargs: dict[str, object] = {"start_date": start_value, "end_date": end_value}
    if code:
        kwargs["ts_code"] = stock_code_to_ts(code)
    work = _scoped_stock_event_frame(query_frame("top_inst", **kwargs), code)
    if work.empty:
        return work
    work["trade_date"] = work["trade_date"].astype(str)
    if "name" not in work:
        work["name"] = ""
    work["buy_amount"] = work["buy"] if "buy" in work.columns else None
    work["sell_amount"] = work["sell"] if "sell" in work.columns else None
    work["net_amount"] = work["net_buy"] if "net_buy" in work.columns else work["net_amount"] if "net_amount" in work.columns else None
    work["institution_count"] = 1
    seat_fields = [field for field in ("exalter", "side", "reason") if field in work]
    return work[[*_DRAGON_TIGER_INST_FIELDS, *seat_fields]]


def get_dragon_tiger_institutions(trade_date: str, start_date: str, end_date: str, code: str, limit: int) -> list[DragonTigerInstitutionItem]:
    requested_code = requested_stock_code(code)
    if requested_code is None:
        return []
    actual_start, actual_end = normalize_date_range(trade_date, start_date, end_date, 30)
    cache_df = read_cached_ranges(
        ["markets", "participants", "dragon-tiger-institutions"],
        {"code": requested_code or "all", "market_scope": STOCK_FINANCIAL_MARKET_SCOPE},
        "trade_date",
        actual_start,
        actual_end,
        "day",
        lambda start_value, end_value: _fetch_dragon_tiger_inst_frame(start_value, end_value, requested_code),
        extra_key_columns=("exalter", "side", "reason", "buy_amount", "sell_amount", "net_amount"),
        cache_filter=lambda frame: _usable_stock_event_cache(frame, _DRAGON_TIGER_INST_FIELDS, ("name",), requested_code),
    )
    filtered_df = filter_frame_by_date_range(cache_df, "trade_date", actual_start, actual_end)
    if filtered_df.empty or "trade_date" not in filtered_df.columns:
        return []
    return [
        DragonTigerInstitutionItem(
            trade_date=str(row["trade_date"]),
            code=str(row["code"]),
            name=str(row["name"]) if pd.notna(row["name"]) else "",
            buy_amount=float(row["buy_amount"]) if pd.notna(row["buy_amount"]) else None,
            sell_amount=float(row["sell_amount"]) if pd.notna(row["sell_amount"]) else None,
            net_amount=float(row["net_amount"]) if pd.notna(row["net_amount"]) else None,
            institution_count=int(row["institution_count"]) if pd.notna(row["institution_count"]) else None,
        )
        for _, row in filtered_df.sort_values(["trade_date", "code"]).head(limit).iterrows()
    ]


def get_hot_money_profiles(name: str) -> list[HotMoneyProfileItem]:
    cache_df = read_cached_once(["markets", "participants", "hot-money"], {"scope": "all"}, lambda: query_frame("hm_list"))
    if cache_df.empty:
        return []
    work = cache_df.copy()
    if name:
        work = work[work["name"].astype(str).str.contains(name, na=False)]
    return [
        HotMoneyProfileItem(
            name=str(row["name"]) if pd.notna(row["name"]) else "",
            alias="",
            tag="",
            style=str(row["desc"]) if "desc" in work.columns and pd.notna(row["desc"]) else "",
        )
        for _, row in work.sort_values("name").iterrows()
    ]


def _hot_money_source_text(row: pd.Series, fields: tuple[str, ...]) -> str:
    for field in fields:
        value = row.get(field)
        if pd.notna(value) and str(value).strip():
            return str(value)
    return ""


def _fetch_hot_money_detail_frame(start_value: str, end_value: str) -> pd.DataFrame:
    work = _scoped_stock_event_frame(query_frame("hm_detail", start_date=start_value, end_date=end_value))
    if work.empty or "trade_date" not in work or not {"hm_name", "name"}.intersection(work.columns):
        return pd.DataFrame(columns=_HOT_MONEY_DETAIL_FIELDS)
    work["name"] = work.apply(lambda row: _hot_money_source_text(row, ("hm_name", "name")), axis=1)
    work["stock_name"] = work.apply(lambda row: _hot_money_source_text(row, ("ts_name", "stock_name")), axis=1)
    for field in _STOCK_EVENT_AMOUNTS:
        if field not in work:
            work[field] = None
    projected = _usable_stock_event_cache(work[list(_HOT_MONEY_DETAIL_FIELDS)], _HOT_MONEY_DETAIL_FIELDS, ("name", "stock_name"))
    return filter_frame_by_date_range(projected, "trade_date", start_value, end_value)


def get_hot_money_details(trade_date: str, start_date: str, end_date: str, name: str, limit: int) -> list[HotMoneyDetailItem]:
    actual_start, actual_end = normalize_date_range(trade_date, start_date, end_date, 30)
    cache_df = read_cached_ranges(
        ["markets", "participants", "hot-money-details"],
        {"scope": "all", "market_scope": STOCK_FINANCIAL_MARKET_SCOPE},
        "trade_date",
        actual_start,
        actual_end,
        "day",
        _fetch_hot_money_detail_frame,
        extra_key_columns=("name", "code", *_STOCK_EVENT_AMOUNTS),
        cache_filter=lambda frame: _usable_stock_event_cache(frame, _HOT_MONEY_DETAIL_FIELDS, ("name", "stock_name")),
    )
    if cache_df.empty:
        return []
    filtered_df = filter_frame_by_date_range(cache_df, "trade_date", actual_start, actual_end)
    if filtered_df.empty or "trade_date" not in filtered_df.columns or "name" not in filtered_df.columns:
        return []
    if name:
        filtered_df = filtered_df[filtered_df["name"].str.contains(name, regex=False, na=False)]
    return [
        HotMoneyDetailItem(
            trade_date=str(row["trade_date"]),
            name=str(row["name"]) if pd.notna(row["name"]) else "",
            code=str(row["code"]),
            stock_name=str(row["stock_name"]) if pd.notna(row["stock_name"]) else "",
            buy_amount=float(row["buy_amount"]) if pd.notna(row["buy_amount"]) else None,
            sell_amount=float(row["sell_amount"]) if pd.notna(row["sell_amount"]) else None,
            net_amount=float(row["net_amount"]) if pd.notna(row["net_amount"]) else None,
        )
        for _, row in filtered_df.sort_values(["trade_date", "name"]).head(limit).iterrows()
    ]


def get_market_open_auctions(codes: str, trade_date: str) -> list[AuctionItem]:
    items: list[AuctionItem] = []
    actual_codes = split_csv(codes)
    if actual_codes == []:
        return get_auctions("", "open", trade_date, "", "")
    for code in actual_codes:
        items.extend(get_auctions(code, "open", trade_date, "", ""))
    return items



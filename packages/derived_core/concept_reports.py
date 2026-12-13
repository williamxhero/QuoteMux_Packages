"""Canonical daily concept facts and coverage from one local database snapshot."""

from __future__ import annotations

import re
from datetime import date
from typing import TypedDict

import pandas as pd
from platform_models import BoardMoneyFlowItem, BoardQuoteItem

from quotemux.stock_scope import STOCK_FINANCIAL_MARKET_SCOPE, stock_market_condition


CONCEPT_MONEY_FLOW_FINANCE_REVIEW_REVISION = 1


class ConceptDailyCoverage(TypedDict):
    trade_date: str
    concept_id: str
    expected_members: int
    observed_members: int
    missing_members: int
    missing_fields: list[str]


class ConceptDailyReport(TypedDict):
    market_scope: str
    items: list[BoardQuoteItem | BoardMoneyFlowItem]
    expected_keys: list[tuple[str, str]]
    missing_keys: list[tuple[str, str]]
    coverage: list[ConceptDailyCoverage]


class ConceptDailyRepairReport(ConceptDailyReport):
    excluded_concept_ids: list[str]


_BEIJING_MARKET_TAGS_SQL = "'BJ', 'BSE', 'BJSE', 'XBEI', 'XBSE', 'BEIJING', '北交所', '北京证券交易所'"


def _report_schema() -> tuple[bool, bool]:
    from quotemux.infra.db.client import query_dataframe

    # Probe only the schema. Read both optional histories together with the facts.
    schema = query_dataframe("""
        select (
            select count(*) = 5 from pg_catalog.pg_attribute
            where attrelid = pg_catalog.to_regclass('ref.stock') and not attisdropped
              and (attname in ('market', 'code', 'identity_status')
                   or (attname in ('listed_date', 'delisted_date') and atttypid = 'date'::regtype))
        ) as exits, (
            select count(*) = 8 from pg_catalog.pg_attribute
            where attrelid = pg_catalog.to_regclass('fact.stock_suspension_history') and not attisdropped
              and ((attname in ('market', 'code', 'status', 'source', 'source_marker')
                    and atttypid in ('text'::regtype, 'varchar'::regtype, 'bpchar'::regtype))
                   or (attname in ('suspend_start_date', 'suspend_end_date', 'resume_date')
                       and atttypid = 'date'::regtype))
        ) as halts
    """)
    if schema.empty:
        raise RuntimeError("local concept report schema query did not complete")
    return bool(schema.iloc[0]["exits"]), bool(schema.iloc[0]["halts"])


def _stock_exits_sql(available: bool) -> str:
    if not available:
        return "select null::text as market, null::text as code, null::date as delisted_date where false"

    # An ambiguous identity cannot remove a member from the coverage denominator.
    return """
        select market, code, max(delisted_date) as delisted_date
        from ref.stock
        where market in ('SHSE', 'SZSE')
        group by market, code
        having count(*) = 1 and bool_and(
            identity_status = 'authoritative'
            and isfinite(listed_date) and isfinite(delisted_date)
            and listed_date < delisted_date
        )
    """


def _confirmed_halts_sql(available: bool) -> str:
    if not available:
        return "select null::text as market, null::text as code, null::date as trade_date where false"

    # MarketHub verifies this marker against full-session boundaries and intraday bars.
    # Count all overlapping records, including conflicting statuses and other sources.
    return """
        select h.market, h.code, h.suspend_start_date as trade_date
        from fact.stock_suspension_history h
        cross join arguments a
        join fact.stock_suspension_history r
          on (r.market, r.code) = (h.market, h.code)
         and (r.suspend_start_date is null or r.suspend_start_date <= h.suspend_start_date)
         and (r.suspend_end_date is null or r.suspend_end_date >= h.suspend_start_date)
        where h.market in ('SHSE', 'SZSE')
          and h.suspend_start_date between a.start_date and a.end_date
          and h.suspend_start_date = h.suspend_end_date and h.resume_date is null
          and h.status = 'suspended'
          and h.source = 'Eastmoney.RPT_CUSTOM_SUSPEND_DATA_INTERFACE'
          and h.source_marker = 'suspend_tfp_em_active_on_trade_date'
        group by h.market, h.code, h.suspend_start_date
        having count(*) = 1
    """


_CONCEPT_MEMBER_DAYS_SQL = f"""
    arguments as (
        select %s::text[] as concept_ids, %s::date as start_date, %s::date as end_date
    ),
    selected_membership as (
        select m.concept_id, c.name, m.stock_market as market, m.stock_code as code,
               m.valid_from, m.valid_to
        from ref.concept_stock_membership m
        join ref.concept c using (concept_id)
        cross join arguments a
        where m.concept_id ~ '^C[0-9]+$'
          and upper(btrim(coalesce(c.market, ''))) not in ({_BEIJING_MARKET_TAGS_SQL})
          and (cardinality(a.concept_ids) = 0 or m.concept_id = any(a.concept_ids))
          and m.valid_from <= a.end_date
          and (m.valid_to is null or m.valid_to >= a.start_date)
    ),
    member_days as (
        select distinct days.day::date as trade_date, membership.concept_id, membership.name,
                        membership.market, membership.code, calendar.is_open
        from selected_membership membership
        left join stock_exits on (stock_exits.market, stock_exits.code) = (membership.market, membership.code)
        cross join arguments a
        cross join lateral generate_series(
            greatest(a.start_date, membership.valid_from)::timestamp,
            least(a.end_date, membership.valid_to, stock_exits.delisted_date)::timestamp,
            interval '1 day'
        ) as days(day)
        left join ref.trade_calendar calendar
          on calendar.exchange = membership.market and calendar.trade_date = days.day::date
        where membership.code ~ '^[0-9]{{6}}$'
          and {stock_market_condition('membership')}
          and calendar.is_open is distinct from false
    )
"""

_EXCLUDED_REPAIR_CONCEPTS_SQL = f"""
    excluded_concepts as (
        select catalog.concept_id
        from arguments a
        join ref.concept catalog on catalog.concept_id = any(a.concept_ids)
        where upper(btrim(coalesce(catalog.market, ''))) in ({_BEIJING_MARKET_TAGS_SQL})
        or coalesce((
            select bool_and(upper(btrim(coalesce(membership.stock_market, ''))) in ({_BEIJING_MARKET_TAGS_SQL}))
            from ref.concept_stock_membership membership
            where membership.concept_id = catalog.concept_id
              and membership.valid_from <= a.end_date
              and (membership.valid_to is null or membership.valid_to >= a.start_date)
        ), false)
    )
"""


_TRADING_MEMBERS_SQL = """
    from member_days m
    left join fact.stock_daily_1d d
      on m.is_open is true and (d.market, d.code, d.trade_date) = (m.market, m.code, m.trade_date)
    left join confirmed_halts h
      on m.is_open is true and d.code is null
     and (h.market, h.code, h.trade_date) = (m.market, m.code, m.trade_date)
    where d.is_suspended is distinct from true and h.code is null
"""


# A stock volume is a count of individual shares. Use the exclusive bigint
# bound so float8 values rounded up to 2**63 cannot pass. NULL must also
# fail inside the legacy aggregate's bool_and.
_POSITIVE_SHARE_VOLUME_SQL = """
    volume is not null and volume > 0 and volume < 9223372036854775808
    and volume = trunc(volume)
"""


_QUOTE_INPUTS_SQL = f"""
    select m.*, (m.is_open is true and d.code is not null) as observed,
           case when d.close > 0 and d.close < 'Infinity'::float8 then d.close end as close,
           case when d.amount > 0 and d.amount < 'Infinity'::float8 then d.amount end as amount,
           case when d.amount > 0 then
                    case when {_POSITIVE_SHARE_VOLUME_SQL} then d.volume end
                when d.volume >= 0 and d.volume < 'Infinity'::float8 then d.volume
           end as volume,
           case when abs(d.pct_chg) < 'Infinity'::float8 then d.pct_chg end as pct_chg
    {_TRADING_MEMBERS_SQL}
      and d.is_st is distinct from true
"""

def _money_flow_inputs_sql(start_date: str, end_date: str) -> str:
    from .source import _FORMAL_FINANCE_DAY, _formal_finance_readable_sql

    readable = _formal_finance_readable_sql(start_date, end_date)
    return f"""
        money_member_days as (
            select m.*
            {_TRADING_MEMBERS_SQL}
        ),
        finance_review as materialized (
            select coalesce({readable}, false) as readable
            where exists (
                select from money_member_days
                where trade_date = date '{_FORMAL_FINANCE_DAY}' and is_open is true
            )
        ),
        inputs as (
            select m.*, (m.is_open is true and f.code is not null) as observed,
                   case when abs(f.main_inflow) < 'Infinity'::float8 then f.main_inflow end as inflow,
                   case when abs(f.main_outflow) < 'Infinity'::float8 then f.main_outflow end as outflow,
                   case when abs(f.net_inflow) < 'Infinity'::float8 then f.net_inflow end as net_inflow
            from money_member_days m
            left join finance_review on m.trade_date = date '{_FORMAL_FINANCE_DAY}'
            left join fact.stock_money_flow_daily f
              on m.is_open is true and (f.market, f.code, f.trade_date) = (m.market, m.code, m.trade_date)
             and (m.trade_date <> date '{_FORMAL_FINANCE_DAY}' or finance_review.readable is true)
        )
    """

def _quote_totals_sql(*, repair: bool) -> str:
    def total(expression: str) -> str:
        # A signed fact digest depends on the accumulator's float8 order.
        return f"sum({expression} order by market, code)" if repair else f"sum({expression})"

    return f"""
        {total('volume')} filter (where close is not null and amount is not null) as volume,
        {total('amount')} filter (where close is not null) as amount,
        {total('pct_chg * amount')} filter (where close is not null and pct_chg is not null)
            / nullif({total('amount')} filter (where close is not null and pct_chg is not null), 0) as pct_chg,
        null::float8 as inflow, null::float8 as outflow, null::float8 as net_inflow
    """

_MONEY_FLOW_TOTALS_SQL = """
    null::float8 as volume, null::float8 as amount, null::float8 as pct_chg,
    sum(inflow) / 100000000.0 as inflow,
    sum(outflow) / 100000000.0 as outflow,
    sum(net_inflow) / 100000000.0 as net_inflow
"""


def _report_input(
    concept_ids: list[str], start_date: str, end_date: str
) -> tuple[list[str], str, str]:
    if not isinstance(concept_ids, (list, tuple)) or not all(
        isinstance(item, str) for item in concept_ids
    ):
        raise ValueError("concept IDs must be a sequence of canonical IDs")
    ids = list(dict.fromkeys(item.strip().upper() for item in concept_ids))
    if any(re.fullmatch(r"C[0-9]+", item) is None for item in ids):
        raise ValueError("concept report requires canonical IDs")
    if not isinstance(start_date, str) or not isinstance(end_date, str):
        raise ValueError("concept report dates must be strings")
    start, end = date.fromisoformat(start_date), date.fromisoformat(end_date)
    if start > end:
        raise ValueError("concept report date range is reversed")
    return ids, start.isoformat(), end.isoformat()


def _read_report_frame(
    params: tuple[list[str], str, str], *, money_flow: bool, quote_repair: bool = False,
) -> pd.DataFrame:
    from quotemux.infra.db.client import query_dataframe

    inputs_sql = _money_flow_inputs_sql(params[1], params[2]) if money_flow else f"inputs as ({_QUOTE_INPUTS_SQL})"
    totals_sql = _MONEY_FLOW_TOTALS_SQL if money_flow else _quote_totals_sql(repair=quote_repair)
    exclusions_cte = f"{_EXCLUDED_REPAIR_CONCEPTS_SQL}," if quote_repair else ""
    exclusion_rows = """
        union all
        select null, concept_id, null, 0, 0, array[]::text[], null, null, null, null, null, null
        from excluded_concepts
    """ if quote_repair else ""
    fields = (
        ("inflow", "net_inflow", "outflow")
        if money_flow
        else ("amount", "close", "pct_chg", "volume")
    )
    missing_fields_sql = ", ".join(
        f"case when bool_or(is_open is true and {field} is null) then '{field}' end"
        for field in fields
    )
    exits_available, halts_available = _report_schema()
    frame = query_dataframe(
        f"""
        with stock_exits as ({_stock_exits_sql(exits_available)}),
        {_CONCEPT_MEMBER_DAYS_SQL},
        confirmed_halts as materialized ({_confirmed_halts_sql(halts_available)}),
        {exclusions_cte}
        {inputs_sql},
        summaries as (
            select trade_date::text as trade_date, concept_id, name,
                   count(*) as expected_members,
                   count(*) filter (where observed) as observed_members,
                   array_remove(array[
                       case when bool_or(is_open is null) then 'calendar' end,
                       {missing_fields_sql}
                   ], null) as missing_fields,
                   {totals_sql}
            from inputs
            group by trade_date, concept_id, name
        )
        select * from summaries
        union all
        select null, null, null, 0, 0, array[]::text[], null, null, null, null, null, null
        where not exists (select 1 from summaries)
        {exclusion_rows}
        order by trade_date, concept_id
        """,
        params,
    )
    # query_dataframe returns an empty frame on failure. The query has its own empty-success row.
    if frame.empty:
        raise RuntimeError("local concept report query did not complete")
    return frame


def _value(value: float | None) -> float | None:
    return float(value) if pd.notna(value) else None


def _concept_report(
    concept_ids: list[str], start_date: str, end_date: str, *, money_flow: bool,
    excluded_concept_ids: list[str] | None = None,
) -> ConceptDailyReport:
    params = _report_input(concept_ids, start_date, end_date)
    frame = _read_report_frame(params, money_flow=money_flow, quote_repair=excluded_concept_ids is not None)
    report: ConceptDailyReport = {
        "market_scope": STOCK_FINANCIAL_MARKET_SCOPE,
        "items": [],
        "expected_keys": [],
        "missing_keys": [],
        "coverage": [],
    }
    for row in frame.itertuples(index=False):
        if row.trade_date is None:
            if excluded_concept_ids is not None and isinstance(row.concept_id, str):
                excluded_concept_ids.append(row.concept_id)
            continue
        key = (row.trade_date, row.concept_id)
        expected = int(row.expected_members)
        observed = int(row.observed_members)
        fields = sorted(row.missing_fields)
        report["expected_keys"].append(key)
        report["coverage"].append(
            {
                "trade_date": row.trade_date,
                "concept_id": row.concept_id,
                "expected_members": expected,
                "observed_members": observed,
                "missing_members": expected - observed,
                "missing_fields": fields,
            }
        )
        if expected != observed or fields:
            report["missing_keys"].append(key)

        if money_flow:
            inflow, outflow, net_inflow = (
                _value(value) for value in (row.inflow, row.outflow, row.net_inflow)
            )
            if any(value is not None for value in (inflow, outflow, net_inflow)):
                report["items"].append(
                    BoardMoneyFlowItem(
                        board_code=row.concept_id,
                        trade_date=row.trade_date,
                        scope="concept",
                        inflow=inflow,
                        outflow=outflow,
                        net_inflow=net_inflow,
                    )
                )
        elif pd.notna(row.amount):
            report["items"].append(
                BoardQuoteItem(
                    board_code=row.concept_id,
                    board_name=row.name,
                    trade_time=row.trade_date,
                    freq="1d",
                    volume=_value(row.volume),
                    amount=_value(row.amount),
                    pct_chg=_value(row.pct_chg),
                )
            )
    return report


def get_shsz_concept_daily_report(
    concept_ids: list[str], start_date: str, end_date: str
) -> ConceptDailyReport:
    """Compute canonical daily concept metrics and source coverage without writing facts."""
    return _concept_report(concept_ids, start_date, end_date, money_flow=False)


def get_shsz_concept_daily_repair_report(
    concept_ids: list[str], start_date: str, end_date: str,
) -> ConceptDailyRepairReport:
    """Compute repeatable daily repair facts and known exclusions in one snapshot."""
    excluded_concept_ids: list[str] = []
    report = _concept_report(
        concept_ids, start_date, end_date, money_flow=False, excluded_concept_ids=excluded_concept_ids,
    )
    return {**report, "excluded_concept_ids": sorted(excluded_concept_ids)}


def get_shsz_concept_money_flow_report(
    concept_ids: list[str], start_date: str, end_date: str
) -> ConceptDailyReport:
    """Sum same-day canonical member funds in 亿元 and report source completeness."""
    return _concept_report(concept_ids, start_date, end_date, money_flow=True)

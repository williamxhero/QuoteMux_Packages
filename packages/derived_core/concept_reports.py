"""Canonical daily concept facts and coverage from one local database snapshot."""

from __future__ import annotations

import re
from datetime import date
from typing import TypedDict

import pandas as pd
from platform_models import BoardMoneyFlowItem, BoardQuoteItem

from quotemux.stock_scope import STOCK_FINANCIAL_MARKET_SCOPE

from .._stock_scope import a_stock_condition_sql


CONCEPT_MONEY_FLOW_FINANCE_REVIEW_REVISION = 2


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
_HONG_KONG_MARKET_TAGS_SQL = "'HK', 'HKEX', 'HKSE', 'SEHK', 'XHKG', '港交所', '香港交易所'"


def _known_outside_stock_sql(alias: str) -> str:
    market = f"upper(btrim({alias}.market))"
    code = f"{alias}.code"
    return f"""
        ({market} in ('SH', 'SHSE', 'SSE', 'XSHG') and {code} ~ '^(689|900)[0-9]{{3}}$')
        or ({market} in ('SZ', 'SZSE', 'XSHE') and {code} ~ '^(200|201)[0-9]{{3}}$')
        or ({market} in ({_BEIJING_MARKET_TAGS_SQL}) and {code} ~ '^(43|83|87|88|92)[0-9]{{4}}$')
        or ({market} in ({_HONG_KONG_MARKET_TAGS_SQL}) and {code} ~ '^[0-9]{{4,5}}$')
    """


def _report_schema() -> tuple[bool, bool, bool]:
    from quotemux.infra.db.client import query_dataframe

    # Probe only the schema. Read both optional histories together with the facts.
    schema = query_dataframe("""
        with recovery as (
            select relation.oid, relation.relkind, namespace.oid as schema_oid
            from pg_catalog.pg_class relation
            join pg_catalog.pg_namespace namespace on namespace.oid = relation.relnamespace
            where namespace.nspname = 'audit' and relation.relname = 'stock_daily_recovery_scope'
        )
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
        ) as halts, exists (select from recovery) as actions_present, exists (
            select from recovery
            where relkind in ('r', 'p')
              and pg_catalog.has_schema_privilege(schema_oid, 'USAGE')
              and pg_catalog.has_table_privilege(oid, 'SELECT')
              and not pg_catalog.row_security_active(oid)
              and 6 = (
                  select count(*) from pg_catalog.pg_attribute attribute
                  where attribute.attrelid = recovery.oid and not attribute.attisdropped
                    and ((attname = 'trade_date' and atttypid = 'date'::regtype)
                         or (attname in ('baseline_active', 'baseline_halted', 'expected_priced',
                                         'reviewed_changes', 'provisional_keys')
                             and atttypid = 'jsonb'::regtype))
              )
        ) as actions, 3 = (
            select count(*) from pg_catalog.pg_attribute
            where attrelid = (select oid from recovery) and not attisdropped
              and attname in ('reference_sha256', 'notice_receipt_sha256', 'fact_rehearsal_sha256')
              and atttypid in ('text'::regtype, 'varchar'::regtype)
        ) as action_pins
    """)
    if schema.empty:
        raise RuntimeError("local concept report schema query did not complete")
    state = schema.iloc[0]
    if state["actions_present"] and not state["actions"]:
        raise RuntimeError("local concept report cannot read audit.stock_daily_recovery_scope completely")
    return bool(state["exits"]), bool(state["halts"]), bool(state["actions"] and state["action_pins"])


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
               m.valid_from, m.valid_to,
               upper(btrim(coalesce(c.market, ''))) in
                   ({_BEIJING_MARKET_TAGS_SQL}, {_HONG_KONG_MARKET_TAGS_SQL}) as outside_catalog
        from ref.concept_stock_membership m
        join ref.concept c using (concept_id)
        cross join arguments a
        where m.concept_id ~ '^C[0-9]+$'
          and (cardinality(a.concept_ids) = 0 or m.concept_id = any(a.concept_ids))
          and (m.valid_from is null or m.valid_from <= a.end_date)
          and (m.valid_to is null or m.valid_to >= a.start_date)
    ),
    scoped_membership as (
        select membership.*,
               case
                   when valid_from is null or valid_to < valid_from then 'unknown'
                   when (membership.market, membership.code) = ('SZSE', '000000')
                        or {_known_outside_stock_sql('membership')} then 'outside'
                   when not outside_catalog and {a_stock_condition_sql('membership')} then 'in_scope'
                   else 'unknown'
               end as member_scope
        from selected_membership membership
    ),
    membership_evidence as (
        select concept_id, bool_and(member_scope = 'outside') as wholly_outside,
               bool_or(member_scope = 'unknown') as unknown,
               range_agg(daterange(valid_from, valid_to, '[]'))
                   filter (where member_scope <> 'unknown') as covered_dates
        from scoped_membership
        group by concept_id
    ),
    calendar_days as materialized (
        select calendar.exchange, calendar.trade_date,
               case when count(*) = 1 then bool_and(calendar.is_open) end as is_open
        from ref.trade_calendar calendar
        cross join arguments a
        where calendar.exchange in ('SHSE', 'SZSE') and calendar.trade_date between a.start_date and a.end_date
        group by calendar.exchange, calendar.trade_date
    ),
    possible_trade_days as (
        select days.day::date as trade_date
        from arguments a
        cross join lateral generate_series(a.start_date::timestamp, a.end_date::timestamp, interval '1 day') days(day)
        left join calendar_days sh on sh.exchange = 'SHSE' and sh.trade_date = days.day::date
        left join calendar_days sz on sz.exchange = 'SZSE' and sz.trade_date = days.day::date
        where sh.is_open is distinct from false or sz.is_open is distinct from false
    ),
    evidence_issues as (
        select concept_id, 'unknown member identity' as status, null::text as evidence_date
        from membership_evidence
        where unknown and exists (select from possible_trade_days)
        union all
        select ids.concept_id, 'no dated members', min(d.trade_date)::text
        from arguments a
        cross join lateral unnest(a.concept_ids) ids(concept_id)
        left join membership_evidence evidence using (concept_id)
        join possible_trade_days d on (evidence.covered_dates @> d.trade_date) is not true
        group by ids.concept_id
        union all
        select null, 'no dated members', min(d.trade_date)::text
        from arguments a
        cross join possible_trade_days d
        where cardinality(a.concept_ids) = 0
          and not exists (select from membership_evidence e where e.covered_dates @> d.trade_date)
        having count(*) > 0
    ),
    member_days as (
        select distinct days.day::date as trade_date, membership.concept_id, membership.name,
                        membership.market, membership.code, calendar.is_open
        from scoped_membership membership
        left join stock_exits on (stock_exits.market, stock_exits.code) = (membership.market, membership.code)
        cross join arguments a
        cross join lateral generate_series(
            greatest(a.start_date, membership.valid_from)::timestamp,
            least(a.end_date, membership.valid_to, stock_exits.delisted_date)::timestamp,
            interval '1 day'
        ) as days(day)
        left join calendar_days calendar
          on calendar.exchange = membership.market and calendar.trade_date = days.day::date
        where membership.member_scope = 'in_scope'
          and calendar.is_open is distinct from false
    )
"""

_TRADING_MEMBERS_SQL = """
    from {members} m
    left join fact.stock_daily_1d d
      on m.is_open is true and (d.market, d.code, d.trade_date) = (m.market, m.code, m.trade_date)
    left join confirmed_halts h
      on m.is_open is true and d.code is null
     and (h.market, h.code, h.trade_date) = (m.market, m.code, m.trade_date)
    where d.is_suspended is distinct from true and h.code is null
"""


_QUOTE_VISIBILITY_SQL = """
    quote_visibility_issues as materialized (
        select null::text as concept_id, 'incomplete evidence visibility for ' || relation as status,
               null::text as evidence_date
        from (values ('ref.concept'), ('ref.concept_stock_membership'), ('ref.trade_calendar'),
                     ('ref.stock'), ('fact.stock_daily_1d'), ('fact.stock_suspension_history'),
                     ('audit.stock_daily_recovery_scope')) evidence(relation)
        where pg_catalog.row_security_active(pg_catalog.to_regclass(relation))
    )
"""


def _reviewed_quote_exits_sql(*, catalog_available: bool, actions_available: bool) -> str:
    if not (catalog_available and actions_available):
        return """
            quote_delisting_visibility_issues as (
                select null::text as concept_id, null::text as status, null::text as evidence_date where false
            ),
            reviewed_quote_exits as (
                select null::date as trade_date, null::text as market, null::text as code where false
            )
        """

    from .dated_stock_identity import reviewed_actions_ctes

    date_scope = """
        scope.trade_date between (select start_date from arguments) and (select end_date from arguments)
        and scope.reference_sha256 ~ '^[0-9a-f]{64}$'
        and scope.notice_receipt_sha256 ~ '^[0-9a-f]{64}$'
        and scope.fact_rehearsal_sha256 ~ '^[0-9a-f]{64}$'
        and not exists (
            select from jsonb_array_elements(
                case when jsonb_typeof(scope.reviewed_changes) = 'array' then scope.reviewed_changes
                     else '[]'::jsonb end
            ) notice(item)
            where jsonb_typeof(notice.item->'notice_sha256') is distinct from 'string'
               or (notice.item->>'notice_sha256' ~ '^[0-9a-f]{64}$') is not true
        )
    """
    return f"""
        {reviewed_actions_ctes(True, date_scope)},
        reviewed_delistings as materialized (
            select review.trade_date, review.market, review.code,
                   case when event.valid_transition then (event.identity->>'effective_date')::date end
                       as effective_date
            from reviewed_actions review
            join checked_actions event
              on (event.trade_date, event.market, event.code, event.action) =
                 (review.trade_date, review.market, review.code, review.action)
            where review.action = 'delisted'
        ),
        quote_delisting_visibility_issues as materialized (
            select null::text as concept_id, 'unverified delisting evidence relation ' || relation as status,
                   null::text as evidence_date
            from (values ('ref.stock'), ('fact.stock_daily_1d'), ('ref.trade_calendar'),
                         ('audit.stock_daily_recovery_scope')) evidence(relation)
            where exists (select from reviewed_delistings)
              and not exists (
                  select from pg_catalog.pg_class tab
                  where tab.oid = pg_catalog.to_regclass(relation)
                    and case tab.relkind
                        when 'r' then not exists (
                            select from pg_catalog.pg_inherits
                            where inhparent = tab.oid or (inhrelid = tab.oid and not tab.relispartition)
                        )
                        when 'p' then not exists (
                            select from pg_catalog.pg_partition_tree(tab.oid) partition
                            join pg_catalog.pg_class child on child.oid = partition.relid
                            where child.relkind not in ('r', 'p')
                        )
                        else false
                    end
              )
        ),
        reviewed_quote_exits as materialized (
            select review.trade_date, review.market, review.code
            from reviewed_delistings review
            join ref.stock stock on stock.code = review.code
            where review.effective_date is not null
              and not exists (select from quote_visibility_issues)
              and not exists (select from quote_delisting_visibility_issues)
              and 1 = (
                  select count(*) from audit.stock_daily_recovery_scope scope
                  where scope.trade_date = review.trade_date
              )
              and not exists (
                  select from fact.stock_daily_1d bar
                  where (bar.market, bar.code, bar.trade_date) =
                        (review.market, review.code, review.trade_date)
              )
            group by review.trade_date, review.market, review.code, review.effective_date
            having count(*) filter (where stock.market = review.market) = 1
               and (bool_and(
                   stock.identity_status = 'authoritative'
                   and isfinite(stock.listed_date) and stock.listed_date < review.effective_date
                   and (stock.delisted_date is null or stock.delisted_date = review.effective_date)
               ) filter (where stock.market = review.market)) is true
               and not bool_or(
                   stock.market is distinct from review.market
                   and (stock.listed_date is null or not isfinite(stock.listed_date)
                        or stock.listed_date <= review.trade_date)
                   and (stock.delisted_date is null or not isfinite(stock.delisted_date)
                        or stock.delisted_date >= review.trade_date)
               )
        )
    """


# Preserve float8's round-trip decimal representation at the inclusive
# CNY 0.50 edges. A direct cast to numeric rounds to 15 significant digits.
# The CASE protects the bigint cast, and numeric products cannot overflow
# even for a finite float8 high. Invalid members remain visible to coverage.
def _validated_turnover_sql(stock: str) -> str:
    def decimal_input(field: str) -> str:
        value = f"{stock}.{field}"
        return f"""
            (case when current_setting('extra_float_digits')::int > 0
                  then {value}::text::numeric
                  else (
                    with bits as (
                        select ('x' || encode(float8send({value}), 'hex'))::bit(64)::bigint as raw
                    ), parts as (
                        select greatest(raw >> 52, 1) - 1075 as exponent,
                               (raw & 4503599627370495) +
                               case when raw >> 52 = 0 then 0 else 4503599627370496 end as significand
                        from bits
                    ), exact_value as materialized (
                        select significand::numeric *
                               case when exponent >= 0 then power(2::numeric, exponent::numeric)
                                    else power(5::numeric, -exponent::numeric) *
                                         ('1e' || exponent)::numeric end as exact
                        from parts
                    ), magnitude as (
                        select exact,
                               case when exact >= 1 then 1 - length(trunc(exact)::text)
                                    else length(split_part(exact::text, '.', 2)) -
                                         length(ltrim(split_part(exact::text, '.', 2), '0')) + 1 end as first_scale
                        from exact_value
                    ), candidates as (
                        select exact, scale_digits, candidate
                        from magnitude
                        cross join lateral generate_series(first_scale, first_scale + 16) scales(scale_digits)
                        cross join lateral (values
                            (floor(exact * power(10::numeric, scale_digits)) /
                                power(10::numeric, scale_digits)),
                            (ceil(exact * power(10::numeric, scale_digits)) /
                                power(10::numeric, scale_digits))
                        ) rounded(candidate)
                    )
                    select candidate from candidates
                    where candidate > 0 and candidate <= 1.7976931348623157e308
                      and candidate::float8 = {value}
                    order by scale_digits, abs(candidate - exact), candidate
                    limit 1
                  ) end)
        """

    # PostgreSQL's low-precision float8 text output can differ from its shortest
    # round-trip decimal by at most 1e-14 relative. Guard both sides of the
    # inclusive turnover interval and use exact reconstruction only near an edge.
    return f"""
        case when {stock}.amount > 0 and {stock}.amount < 'Infinity'::float8
              and {stock}.volume > 0 and {stock}.volume < 9223372036854775808
              and {stock}.volume = trunc({stock}.volume)
              and {stock}.low > 0 and {stock}.low <= {stock}.high and {stock}.high < 'Infinity'::float8
             then (
                 with fast as materialized (
                     select {stock}.amount::numeric as amount,
                            {stock}.low::numeric as low,
                            {stock}.high::numeric as high,
                            {stock}.volume::bigint::numeric as volume
                 ), bounds as materialized (
                     select amount, low * volume - 0.50 as lower_bound,
                            high * volume + 0.50 as upper_bound,
                            (abs(amount) + (abs(low) + abs(high)) * volume) * 0.00000000000001 as guard
                     from fast
                 )
                 select {stock}.amount
                 from bounds
                 where case
                     when amount >= lower_bound + guard and amount <= upper_bound - guard then true
                     when amount < lower_bound - guard or amount > upper_bound + guard then false
                     else {decimal_input('amount')} between
                              {decimal_input('low')} * {stock}.volume::bigint::numeric - 0.50
                          and {decimal_input('high')} * {stock}.volume::bigint::numeric + 0.50
                 end
             )
        end
    """

_QUOTE_INPUTS_SQL = f"""
    with validated as materialized (
        select m.*, (m.is_open is true and d.code is not null) as observed,
               case when d.close > 0 and d.close < 'Infinity'::float8 then d.close end as close,
               {_validated_turnover_sql('d')} as valid_amount,
               d.amount as raw_amount, d.volume as raw_volume,
               case when abs(d.pct_chg) < 'Infinity'::float8 then d.pct_chg end as pct_chg
        {_TRADING_MEMBERS_SQL.format(members='member_days')}
          and d.is_st is distinct from true
          and not exists (
              select from reviewed_quote_exits exit
              where m.is_open is true
                and (exit.market, exit.code, exit.trade_date) = (m.market, m.code, m.trade_date)
          )
    )
    select validated.*, valid_amount as amount,
           case when raw_amount > 0 then
                    case when valid_amount is not null then raw_volume end
                when raw_volume >= 0 and raw_volume < 'Infinity'::float8 then raw_volume
           end as volume
    from validated
"""

def _money_flow_inputs_sql(
    start_date: str, end_date: str, *, catalog_available: bool, actions_available: bool,
) -> str:
    from .dated_stock_identity import dated_identity_join_sql, reviewed_actions_ctes
    from .source import _FORMAL_FINANCE_DAY, _formal_finance_readable_sql

    readable = _formal_finance_readable_sql(start_date, end_date)
    return f"""
        {reviewed_actions_ctes(actions_available, 'scope.trade_date between (select start_date from arguments) and (select end_date from arguments)')},
        money_dated_members as materialized (
            select member.trade_date, member.concept_id, member.name, member.market, member.code,
                   case when shse.is_open is true then member.is_open end as is_open, identity.state
            from member_days member
            left join calendar_days shse on shse.exchange = 'SHSE' and shse.trade_date = member.trade_date
            {dated_identity_join_sql('member', catalog_available)}
            where shse.is_open is distinct from false
        ),
        active_money_members as (
            select * from money_dated_members where state = 'active'
        ),
        money_identity_issues as (
            select concept_id, 'unresolved stock identity' as status, min(trade_date)::text as evidence_date
            from money_dated_members where state = 'unknown'
            group by concept_id
        ),
        money_member_days as (
            select m.*, d.is_suspended is true as suspension_unresolved
            from active_money_members m
            left join fact.stock_daily_1d d
              on m.is_open is true and (d.market, d.code, d.trade_date) = (m.market, m.code, m.trade_date)
            left join confirmed_halts h
              on m.is_open is true and (h.market, h.code, h.trade_date) = (m.market, m.code, m.trade_date)
            where h.code is null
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
             and not m.suspension_unresolved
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

    identity_issues = ""
    if money_flow:
        from .dated_stock_identity import dated_stock_schema

        catalog_available, actions_available, halts_available = dated_stock_schema()
        exits_available = False
        inputs_sql = _money_flow_inputs_sql(
            params[1], params[2], catalog_available=catalog_available, actions_available=actions_available,
        )
        identity_issues = "union all select concept_id, status, evidence_date from money_identity_issues"
    else:
        exits_available, halts_available, actions_available = _report_schema()
        reviewed_exits = _reviewed_quote_exits_sql(
            catalog_available=exits_available, actions_available=actions_available,
        )
        inputs_sql = f"{_QUOTE_VISIBILITY_SQL}, {reviewed_exits}, inputs as ({_QUOTE_INPUTS_SQL})"
        identity_issues = """
            union all select concept_id, status, evidence_date from quote_visibility_issues
            union all select concept_id, status, evidence_date from quote_delisting_visibility_issues
        """
    totals_sql = _MONEY_FLOW_TOTALS_SQL if money_flow else _quote_totals_sql(repair=quote_repair)
    exclusion_rows = """
        union all
        select null, concept_id, null, 0, 0, array[]::text[], null, null, null, null, null, null, 'outside', null
        from membership_evidence
        cross join arguments a
        where wholly_outside and concept_id = any(a.concept_ids)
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
    frame = query_dataframe(
        f"""
        with stock_exits as ({_stock_exits_sql(exits_available)}),
        {_CONCEPT_MEMBER_DAYS_SQL},
        confirmed_halts as materialized ({_confirmed_halts_sql(halts_available)}),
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
        select *, null::text as status, null::text as evidence_date from summaries
        union all
        select null, null, null, 0, 0, array[]::text[], null, null, null, null, null, null, null, null
        where not exists (select 1 from summaries)
        union all
        select null, concept_id, null, 0, 0, array[]::text[], null, null, null, null, null, null, status, evidence_date
        from (
            select concept_id, status, evidence_date from evidence_issues
            {identity_issues}
        ) report_issues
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
            if row.status == "outside" and excluded_concept_ids is not None:
                excluded_concept_ids.append(row.concept_id)
            elif row.status is not None:
                subject = row.concept_id or "all concepts"
                day = f" on {row.evidence_date}" if row.evidence_date is not None else ""
                raise RuntimeError(f"concept report has {row.status}: {subject}{day}")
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

"""Read authoritative and reviewed stock identities on a fact's trading date."""

from .._stock_scope import a_stock_condition_sql


_VENUE_ALIASES = {
    "SHSE": ("SHSE", "SH", "SSE", "XSHG"),
    "SZSE": ("SZSE", "SZ", "XSHE"),
    "BJSE": ("BJSE", "BSE", "BJ", "XBEI", "XBSE", "BEIJING", "北交所", "北京证券交易所"),
    "HKEX": ("HKEX", "HK", "HKSE", "SEHK", "XHKG", "香港", "港股", "港交所", "香港交易所"),
}
_OUTSIDE_PATTERNS = {
    "SHSE": r"^(689|900)[0-9]{3}$",
    "SZSE": r"^(200|201)[0-9]{3}$",
    "BJSE": r"^(43|83|87|88|92)[0-9]{4}$",
    "HKEX": r"^[0-9]{4,5}$",
}
_VENUE_PAIRS = ", ".join(
    f"('{base}', '{alias}')" for aliases in _VENUE_ALIASES.values() for base in aliases for alias in aliases
)


def ordinary_a_stock_sql(alias: str) -> str:
    return f"({alias}.code <> '000000' and {a_stock_condition_sql(alias)}) is true"


def _outside_stock_sql(alias: str) -> str:
    cases = [
        f"({alias}.market in ({', '.join(repr(venue) for venue in venues)})"
        f" and {alias}.code ~ '{_OUTSIDE_PATTERNS[market]}')"
        for market, venues in _VENUE_ALIASES.items()
    ]
    return "(" + " or ".join(cases) + ") is true"


def dated_stock_schema(*, strategy_halt_intervals: bool = False) -> tuple[bool, bool, bool]:
    from quotemux.infra.db.client import query_dataframe

    scan = query_dataframe("""
        with recovery_scope as (
            select relation.oid, relation.relkind, schema.oid as schema_oid
            from pg_catalog.pg_class relation
            join pg_catalog.pg_namespace schema on schema.oid = relation.relnamespace
            where schema.nspname = 'audit' and relation.relname = 'stock_daily_recovery_scope'
        ), suspension_history as (
            select relation.oid,
                (relation.relkind in ('r', 'p') and pg_catalog.has_schema_privilege(schema.oid, 'USAGE')
                    and pg_catalog.has_table_privilege(relation.oid, 'SELECT')
                    and not pg_catalog.row_security_active(relation.oid)) is true as readable
            from pg_catalog.pg_class relation
            join pg_catalog.pg_namespace schema on schema.oid = relation.relnamespace
            where schema.nspname = 'fact' and relation.relname = 'stock_suspension_history'
        )
        select exists (
            select from pg_catalog.pg_class relation
            join pg_catalog.pg_namespace schema on schema.oid = relation.relnamespace
            where schema.nspname = 'ref' and relation.relname = 'stock'
              and pg_catalog.has_schema_privilege(schema.oid, 'USAGE')
              and pg_catalog.has_table_privilege(relation.oid, 'SELECT')
              and 5 = (
                  select count(*) from pg_catalog.pg_attribute a where a.attrelid = relation.oid
                    and not a.attisdropped and (
                        a.attname in ('market','code','identity_status') or
                        (a.attname in ('listed_date','delisted_date') and a.atttypid = 'date'::regtype)
                    )
              )
        ) as catalog, exists (select from recovery_scope) as actions_present, exists (
            select from recovery_scope relation
            where relation.relkind in ('r', 'p')
              and pg_catalog.has_schema_privilege(relation.schema_oid, 'USAGE')
              and pg_catalog.has_table_privilege(relation.oid, 'SELECT')
              and not pg_catalog.row_security_active(relation.oid)
              and 6 = (
                  select count(*) from pg_catalog.pg_attribute a where a.attrelid = relation.oid
                    and not a.attisdropped and (
                        (a.attname = 'trade_date' and a.atttypid = 'date'::regtype) or
                        (a.attname in ('baseline_active','baseline_halted','expected_priced','reviewed_changes','provisional_keys')
                            and a.atttypid = 'jsonb'::regtype)
                    )
              )
        ) as actions, exists (
            select from suspension_history relation
            where relation.readable
              and 5 = (
                  select count(*) from pg_catalog.pg_attribute a where a.attrelid = relation.oid
                    and not a.attisdropped and (
                        (a.attname in ('market','code','status')
                            and a.atttypid in ('text'::regtype,'varchar'::regtype,'bpchar'::regtype)) or
                        (a.attname in ('suspend_start_date','suspend_end_date') and a.atttypid = 'date'::regtype)
                    )
              )
              and (%s::boolean or 3 = (
                  select count(*) from pg_catalog.pg_attribute a where a.attrelid = relation.oid
                    and not a.attisdropped and (
                        (a.attname in ('source','source_marker')
                            and a.atttypid in ('text'::regtype,'varchar'::regtype,'bpchar'::regtype)) or
                        (a.attname = 'resume_date' and a.atttypid = 'date'::regtype)
                    )
              ))
        ) as halts, exists (select from suspension_history) as halts_present, exists (
            select from pg_catalog.pg_class relation
            join pg_catalog.pg_namespace schema on schema.oid = relation.relnamespace
            where (schema.nspname, relation.relname) in (
                ('ref', 'stock'), ('ref', 'trade_calendar'), ('fact', 'stock_suspension_history')
            ) and pg_catalog.row_security_active(relation.oid)
        ) as incomplete_identity
    """, (strategy_halt_intervals,))
    if scan.empty:
        raise RuntimeError("local dated stock schema query did not complete")
    catalog, actions_present, actions, halts = scan.iloc[0][["catalog", "actions_present", "actions", "halts"]]
    # Reverting to the catalog can resurrect a reviewed delisting. Only
    # databases that never installed the recovery table may use that fallback.
    if actions_present and not actions:
        raise RuntimeError("local dated identity cannot read audit.stock_daily_recovery_scope completely")
    if scan.iloc[0]["incomplete_identity"] or (strategy_halt_intervals and scan.iloc[0]["halts_present"] and not halts):
        raise RuntimeError("local dated identity needs complete stock, calendar and suspension evidence")
    return bool(catalog), bool(actions), bool(halts)


def reviewed_actions_ctes(available: bool, scope_date_condition: str) -> str:
    if not available:
        return """reviewed_actions as (
            select null::date as trade_date, null::text as market, null::text as code, null::text as action
            where false
        )"""
    return f"""
        reviewed_sets as materialized (
            select scope.trade_date, entry.kind, entry.items
            from audit.stock_daily_recovery_scope scope
            cross join lateral (values
                ('active',scope.baseline_active), ('halted',scope.baseline_halted),
                ('priced',scope.expected_priced), ('action',scope.reviewed_changes),
                ('provisional',scope.provisional_keys)
            ) entry(kind, items)
            where {scope_date_condition}
        ),
        reviewed_rows as materialized (
            select stock.trade_date, stock.kind, item.code, item.market, item.identity,
                   {ordinary_a_stock_sql('item')} as ordinary,
                   {_outside_stock_sql('item')} as archived_outside,
                   (
                       jsonb_typeof(item.identity->'market') = 'string'
                       and jsonb_typeof(item.identity->'code') = 'string'
                       and not exists (
                           select from (values ('exchange'),('stock_market'),('ts_code')) fields(name)
                           where coalesce(item.identity->>fields.name,'') <> '' and (
                               jsonb_typeof(item.identity->fields.name) <> 'string'
                               or not (
                                   (fields.name = 'ts_code' and upper(btrim(item.identity->>fields.name)) = item.code)
                                   or exists (
                                       select from (values {_VENUE_PAIRS}) venues(base, alias)
                                       where venues.base = item.market and (
                                           (fields.name <> 'ts_code' and upper(btrim(item.identity->>fields.name)) = venues.alias)
                                           or (fields.name = 'ts_code' and upper(btrim(item.identity->>fields.name))
                                               in (venues.alias||'.'||item.code,item.code||'.'||venues.alias))
                                       )
                                   )
                               )
                           )
                       )
                   ) is true as valid_identity
            from reviewed_sets stock
            cross join lateral jsonb_array_elements(
                case when jsonb_typeof(stock.items) = 'array' then stock.items else '[]'::jsonb end
            ) entry(identity)
            cross join lateral (
                select entry.identity->>'code' as code, entry.identity->>'market' as market, entry.identity
            ) item
        ),
        valid_roster as materialized (
            select * from reviewed_rows where ordinary and valid_identity
        ),
        action_candidates as (
            select event.*, event.identity->>'action' as action,
                case when event.identity->>'effective_date' ~ '^[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}}$'
                      and pg_input_is_valid(event.identity->>'effective_date', 'date')
                     then (event.identity->>'effective_date')::date <= event.trade_date
                     else false end as effective,
                exists (
                    select from valid_roster active where active.kind = 'active'
                      and (active.trade_date,active.market,active.code)=(event.trade_date,event.market,event.code)
                ) as active,
                exists (
                    select from valid_roster halted where halted.kind = 'halted'
                      and (halted.trade_date,halted.market,halted.code)=(event.trade_date,event.market,event.code)
                ) as halted
            from valid_roster event where event.kind = 'action'
        ),
        checked_actions as materialized (
            select *, (
                effective and ((action = 'listed' and not active) or (action = 'delisted' and active and not halted))
            ) is true as valid_transition
            from action_candidates
        ),
        calculated_priced as (
            (select trade_date,market,code from valid_roster where kind = 'active'
             union select trade_date,market,code from checked_actions where valid_transition and action = 'listed')
            except
            (select trade_date,market,code from valid_roster where kind = 'halted'
             union select trade_date,market,code from checked_actions where valid_transition and action = 'delisted')
        ),
        approved_priced as (
            select trade_date,market,code from valid_roster where kind = 'priced'
        ),
        priced_conflicts as (
            (select * from calculated_priced except select * from approved_priced)
            union
            (select * from approved_priced except select * from calculated_priced)
        ),
        invalid_receipts as materialized (
            select trade_date from reviewed_sets where jsonb_typeof(items) is distinct from 'array'
            union select trade_date from priced_conflicts
            union select trade_date from checked_actions where not valid_transition
            union select trade_date from reviewed_rows where not valid_identity or (not ordinary and not archived_outside)
            union select trade_date from valid_roster group by trade_date,market,code,kind having count(*) > 1
            union
            select item.trade_date
            from valid_roster item
            where (item.kind = 'halted' and not exists (
                select from valid_roster active where active.kind = 'active'
                  and (active.trade_date,active.market,active.code)=(item.trade_date,item.market,item.code)
            )) or (item.kind = 'provisional' and not exists (
                select from checked_actions listed where listed.valid_transition and listed.action = 'listed'
                  and (listed.trade_date,listed.market,listed.code)=(item.trade_date,item.market,item.code)
            ))
        ),
        reviewed_actions as materialized (
            select event.trade_date,event.market,event.code,event.action
            from checked_actions event where not exists (
                select from invalid_receipts bad where bad.trade_date = event.trade_date
            )
            union
            select event.trade_date,venue.market,event.code,'invalid'
            from reviewed_rows event join invalid_receipts using (trade_date)
            cross join (values ('SHSE'),('SZSE')) venue(market)
            cross join lateral (select venue.market,event.code) canonical
            where event.kind = 'action' and {ordinary_a_stock_sql('canonical')}
        )
    """


def dated_identity_join_sql(alias: str, catalog_available: bool) -> str:
    if not catalog_available:
        return "cross join lateral (select 'unknown'::text as state) identity"
    return f"""
        left join reviewed_actions review
          on (review.trade_date,review.market,review.code)=({alias}.trade_date,{alias}.market,{alias}.code)
        cross join lateral (
            select case
                when review.action = 'invalid' or catalog.conflicting or catalog.same_venue_count > 1 then 'unknown'
                when review.action = 'delisted' then 'inactive'
                when catalog.authoritative and catalog.delisted_date <= {alias}.trade_date then 'inactive'
                when review.action = 'listed' then
                    case when catalog.delisted_date <= {alias}.trade_date then 'unknown' else 'active' end
                when catalog.authoritative and isfinite(catalog.listed_date)
                    then case when catalog.listed_date <= {alias}.trade_date then 'active' else 'inactive' end
                else 'unknown'
            end as state
            from (
                select count(*) filter (where stock.market = {alias}.market) as same_venue_count,
                    bool_or(stock.identity_status = 'authoritative') filter (where stock.market = {alias}.market) as authoritative,
                    max(stock.listed_date) filter (where stock.market = {alias}.market) as listed_date,
                    max(stock.delisted_date) filter (where stock.market = {alias}.market) as delisted_date,
                    bool_or(stock.market is distinct from {alias}.market and
                        (stock.listed_date is null or stock.listed_date <= {alias}.trade_date) and
                        (stock.delisted_date is null or stock.delisted_date > {alias}.trade_date)) as conflicting
                from ref.stock stock where stock.code = {alias}.code
            ) catalog
        ) identity
    """


def independent_halt_sql(alias: str, available: bool) -> str:
    if not available:
        return "false"
    return f"""
        (
            select count(*) = 1 and bool_and((
                halt.status = 'suspended' and isfinite(halt.suspend_start_date) and isfinite(halt.suspend_end_date)
            ) is true)
            from fact.stock_suspension_history halt
            where (halt.market,halt.code)=({alias}.market,{alias}.code)
              and (halt.suspend_start_date is null or halt.suspend_start_date <= {alias}.trade_date)
              and (halt.suspend_end_date is null or halt.suspend_end_date >= {alias}.trade_date)
        )
    """

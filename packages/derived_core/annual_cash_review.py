"""Offline FY2025 cash distribution review for the 2026-11-19 traded cohort.

The two scenarios share the same year-end price. The undated control never
selects an event or a scenario. Neither series is an approved market field.
"""

import gzip
import json
from collections import defaultdict
from datetime import date
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256

from .._stock_scope import a_stock_market_for_code

_SCOPE = "f46a35f56e840f2855a544fe9bd02db28215c5d7de6f4d190dbacf351f865cf3"
_CONTROL = "ed55751c373182ccda7f8e92cc67b3cf217f3075d7be030b857e77358080c945"
_PAGES = {
    "fy25SHprice.raw": "d889a0485fa8e53c59240ea5157dec38b43bee2437bfffff500ddaf598ffee92",
    "fy25SHreport.raw": "6514e3649e3fd93edd05bbbba6fa545df6259b9c2a5dc594cb7c263667238439",
    "fy25SHreport2.raw": "617246f78ed9da23615f34881708cc6b37b0f1e05d0501cb9542f4a665e3de76",
    "fy25SHreport3.raw": "b020d8cc6e78f6e60ed56221c4c3d537f9186112b2d6095b22f147f527197629",
    "fy25SHreport4.raw": "a919e7af69d9ab3ed231e8945f9f96951e2040265e249cfe0948b476f34fdbdf",
    "fy25SHreport5.raw": "3f923ad68d23054af6e145109db47bc614f95f4b9e72332510649d9d9fe248cf",
    "fy25SZprice.raw": "1979c7dad04a43a6c49dc139eeb47e2cf73beda5c012a7fd0dcf026e8e78d206",
    "fy25SZreport.raw": "59520cea99b4506c42c570c0d4333f98d6514a2b50546c45ed9f2adc7169b5f3",
    "fy25SZreport2.raw": "622e4e11d1f0996ceb5b6ec09f692e3cd9262dd653c753ae3b81027498d54938",
    "fy25SZreport3.raw": "e9ae3430ee2eecfd31b6fa282424e01102349f59f9238063c7f0d9d12abeaa2e",
    "fy25SZreport4.raw": "795f72e2ab1109eba566b864077ba696f231ea2ca8bc870f158c3bb70e5145f2",
    "fy25SZreport5.raw": "2a652d332138ee3735ce78196a72671958dd0d4151fcee720372c4579d7f5b67",
}

# Manually transcribed additional RMB per ten A shares from the pinned
# implementation notices. For 002709 only the special distribution is extra.
# Equal amounts on different dates are not duplicates. Keep 603727 even
# though including its special dividend disagrees with the control.
_NOTICES = (
    ("000538.SZ", "000538-1224663922.pdf", "2025-09-24", "10.190",
     "8658b2d0a01f6d51d64a03bbaae9a28515594e9572bbb773275284e80b6b3eec"),
    ("002709.SZ", "002709-1225139214.pdf", "2026-04-29", "1",
     "cbdd94149088dc264f69f551711d00a3801936f9f1ddf3b421303b861723757e"),
    ("300760.SZ", "300760-1224604252.pdf", "2025-09-05", "13.10",
     "0ceeb14f1802b05bffd9719f7af606fc7ae20b04ea054def3d101443a9938d55"),
    ("600219.SH", "600219-1224850617.pdf", "2025-12-12", "2.5840",
     "764f68fe0e89f57688c8b1fe2cd2d4b83b989cb57500da38da799a4619c47788"),
    ("600930.SH", "600930-1224964356.pdf", "2026-02-11", "0.30",
     "6e1471723bc71cc25ee1614273097d52ccef5dbd6a8dafef1543420670442e66"),
    ("601918.SH", "601918-1224955681.pdf", "2026-02-06", "0.50",
     "4e99c26cd96d66b89195e1679cb4f306229168a01b13c223ab3e37f755e2bb87"),
    ("601966.SH", "601966-1224713535.pdf", "2025-10-23", "1.10",
     "d33cd20903dce8ae630bdaef3e4cd6ee38172b9605f569d15126aa56df8ff01d"),
    ("601966.SH", "601966-1225371939.pdf", "2026-06-24", "0.420",
     "a4b3740ee871fdbcf1e5d0e1c0f53994f9ecf459d1e3c545932c9cf1035dd9b7"),
    ("603259.SH", "603259-1223543249.pdf", "2025-05-21", "3.5",
     "903021b449b18291b6b4604495141085c7fc98336161ed556b73d0a22b6dd895"),
    ("603288.SH", "603288-1224960015.pdf", "2026-02-06", "3.00",
     "c9d192d0d4283aa90f8882d935a8fb34961be8dd4c80ea2b885f07fcc1b21378"),
    ("603727.SH", "603727-1224956776.pdf", "2026-02-05", "0.50",
     "5e87647b9fa170653e070cabaa848915d04859917820fcab5349fa10aac2d948"),
    ("603998.SH", "603998-1224928905.pdf", "2026-01-16", "1.50",
     "d93aa7d2fd5322b7d574bb68a9f40dc535bcfe5e8faf66e6b1ae96652bf94722"),
    ("688101.SH", "688101-1225255281.pdf", "2026-05-12", "2.10",
     "0b002860c392aeab8b76e56e9e413ed0877fc92f8400fd03c1eb0bf386cbd62b"),
)


def _verify_inputs(symbols, originals):
    symbols = list(symbols)
    markets = []
    for symbol in symbols:
        if not isinstance(symbol, str):
            raise ValueError("expected qualified stock code")
        code, _, venue = symbol.partition(".")
        market = a_stock_market_for_code(code)
        if not market or venue != market[:2]:
            raise ValueError(f"invalid A-share identity: {symbol}")
        markets.append((code, market))
    keys = json.dumps(sorted(markets), separators=(",", ":")).encode("ascii")
    if len(symbols) != 5216 or sha256(keys).hexdigest() != _SCOPE:
        raise ValueError("wrong dated cohort")

    pins = {**_PAGES, "control.json.gz": _CONTROL}
    pins.update({name: digest for _, name, _, _, digest in _NOTICES})
    if originals.keys() != pins.keys():
        raise ValueError("expected exactly the fixed set of originals")
    for name, digest in pins.items():
        raw = originals[name]
        if type(raw) is not bytes or sha256(raw).hexdigest() != digest:
            raise ValueError(f"archive mismatch: {name}")
    return set(symbols), pins


def _index_pages(scope, originals):
    prices = {}
    events = defaultdict(list)
    seen = set()
    for name in _PAGES:
        page = json.loads(originals[name], parse_float=Decimal)["result"]
        for index, row in enumerate(page["data"]):
            key = row["SECUCODE"]
            if key not in scope:
                continue
            origin = {"object": name, "pointer": f"/result/data/{index}"}
            if "CLOSE_PRICE" in row:
                if key in prices or row["TRADE_DATE"] != "2025-12-31 00:00:00" or row["CLOSE_PRICE"] <= 0:
                    raise ValueError(f"invalid year-end close: {key}")
                prices[key] = {**origin, "rmb": str(row["CLOSE_PRICE"])}
                continue

            period = date.fromisoformat(row["REPORT_DATE"][:10])
            ex_day = date.fromisoformat(row["EX_DIVIDEND_DATE"][:10])
            identity = key, period, ex_day
            if (identity in seen or period.year != 2025 or ex_day > date(2026, 11, 19)
                    or row["ASSIGN_PROGRESS"] != "实施分配" or row["PRETAX_BONUS_RMB"] <= 0):
                raise ValueError(f"invalid distribution: {identity}")
            seen.add(identity)
            events[key].append({
                **origin, "period": period.isoformat(), "ex_date": ex_day.isoformat(),
                "rmb_per_ten": str(row["PRETAX_BONUS_RMB"]),
            })
    return prices, events


def _percent(value):
    scaled = int(value * 1_000_000)
    return f"{scaled // 1_000_000}.{scaled % 1_000_000:06d}"


def _cash(items):
    # Decimal strings are exact. The fixed inputs have at most 9 decimal
    # places per ten shares. Never round a cash amount before computing yield.
    if not items:
        return None
    amount = sum(Fraction(item["rmb_per_ten"]) for item in items) / 10
    units = amount * 10**10
    if units.denominator != 1:
        raise ValueError("unexpected distribution precision")
    return f"{int(units) // 10**10}.{int(units) % 10**10:010d}".rstrip("0").rstrip(".")


def _yield_pct(cash, price):
    if cash is None or price is None:
        return None
    return _percent(Fraction(cash) * 100 / Fraction(price["rmb"]))


def _supplements(scope, events):
    extra = defaultdict(list)
    seen = set()
    for key, name, ex_day, amount, _ in _NOTICES:
        if (key not in scope or not name.startswith(key[:6] + "-") or name in seen
                or not date(2025, 1, 1) <= date.fromisoformat(ex_day) <= date(2026, 11, 19)
                or Fraction(amount) <= 0):
            raise ValueError(f"invalid or duplicate notice: {name}")
        seen.add(name)
        same_day = [row for row in events[key] if row["ex_date"] == ex_day]
        if name == "002709-1225139214.pdf":
            # One combined notice. The table already includes only the annual part.
            if (ex_day != "2026-04-29" or len(same_day) != 1 or amount != "1"
                    or same_day[0]["period"] != "2025-12-31" or Fraction(same_day[0]["rmb_per_ten"]) != 2):
                raise ValueError("unexpected 002709 annual/special split")
        elif same_day:
            raise ValueError(f"notice overlaps table: {name}")
        if any(row["ex_date"] == ex_day for row in extra[key]):
            raise ValueError(f"duplicate supplemental distribution: {key}")
        extra[key].append({"object": name, "ex_date": ex_day, "rmb_per_ten": amount})
    return extra


def review(symbols, originals):
    """Return an offline diagnostic from a dated symbol list and filename -> bytes.

    Pass the 12 Eastmoney pages, 13 implementation PDFs and one compressed
    comparison file. Pinned PDFs authenticate fixed transcriptions, not the
    completeness of the event history or availability at the trading cutoff.
    """
    originals = dict(originals)
    scope, pins = _verify_inputs(symbols, originals)
    prices, events = _index_pages(scope, originals)
    extra = _supplements(scope, events)
    controls = {}
    comparison = json.loads(gzip.decompress(originals["control.json.gz"]), parse_float=Decimal)
    for record, item in enumerate(comparison):
        key = item["股票代码"]
        if key not in scope:
            continue
        if key in controls:
            raise ValueError(f"duplicate control: {key}")
        controls[key] = (f"/{record}", item["股息率(股票获利率)"])

    rows = {}
    for key in sorted(scope):
        pointer, observed = controls.get(key, (None, None))
        price = prices.get(key)
        base = _cash(events[key])
        combined = _cash(events[key] + extra[key])
        first = _yield_pct(base, price)
        second = _yield_pct(combined, price)
        control = None if observed is None else _percent(Fraction(observed))
        rows[key] = {
            "events": events[key], "supplements": extra[key], "close": price,
            "base_rmb_per_share": base, "supplemented_rmb_per_share": combined,
            "base_pct": first, "supplemented_pct": second,
            "control_pointer": pointer, "control_pct": control,
            "missing": [label for label, value in (("year_end_close", price), ("cash_event", combined),
                                                  ("control", control)) if value is None],
            "conflicts": [label for label, value in (("base", first), ("supplemented", second))
                          if control is not None and value is not None and value != control],
        }
    report = {
        "provider": "derived_core", "capability": "offline.derived.fy2025_cash_yield.v1",
        "trade_date": "2026-11-19", "price_date": "2025-12-31", "scope_sha256": _SCOPE,
        "admitted": False, "point_in_time_attested": False, "inputs": pins, "rows": rows,
    }
    payload = json.dumps(report, sort_keys=True, separators=(",", ":")).encode("ascii")
    return {**report, "sha256": sha256(payload).hexdigest()}

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from packages.tushare import source


def _daily_frame(rows: list[tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ts_code": code,
                "trade_date": day,
                "open": 10,
                "high": 11,
                "low": 9,
                "close": 10,
                "pre_close": 10,
                "change": 0,
                "pct_chg": 0,
                "vol": 1,
                "amount": 1,
            }
            for code, day in rows
        ]
    )


def test_daily_snapshot_keeps_only_ordinary_a_share_identities() -> None:
    frame = _daily_frame(
        [
            ("600000.SH", "20261216"),
            ("688001.SH", "20261216"),
            ("000001.SZ", "20261216"),
            ("302132.SZ", "20261216"),
            ("900901.SH", "20261216"),
            ("200002.SZ", "20261216"),
            ("00700.HK", "20261216"),
            ("600000.XX", "20261216"),
            ("920001.BJ", "20261216"),
            ("689009.SH", "20261216"),
            ("600001.SZ", "20261216"),
            ("000002.SH", "20261216"),
        ]
    )

    items = source._stock_daily_snapshot_items_from_frame(frame, "2026-12-16")

    assert [item.code for item in items] == ["000001", "302132", "600000", "688001"]


@pytest.mark.parametrize(
    ("ts_code", "canonical"),
    [
        ("600001.SH", "600001"),
        ("601001.SH", "601001"),
        ("603001.SH", "603001"),
        ("605001.SH", "605001"),
        ("688001.SH", "688001"),
        ("000001.SZ", "000001"),
        ("001001.SZ", "001001"),
        ("002001.SZ", "002001"),
        ("003001.SZ", "003001"),
        ("300001.SZ", "300001"),
        ("301001.SZ", "301001"),
        ("302132.SZ", "302132"),
    ],
)
def test_daily_snapshot_accepts_each_supported_a_share_code_family(ts_code: str, canonical: str) -> None:
    frame = _daily_frame([(ts_code, "20261216")])

    items = source._stock_daily_snapshot_items_from_frame(frame, "2026-12-16")

    assert [item.code for item in items] == [canonical]


def test_daily_snapshot_rejects_duplicate_in_scope_identity() -> None:
    frame = _daily_frame([("600000.SH", "20261216"), ("600000.SH", "20261216")])

    with pytest.raises(RuntimeError, match="duplicate identity"):
        source._stock_daily_snapshot_items_from_frame(frame, "2026-12-16")


def test_daily_snapshot_caches_only_filtered_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = _daily_frame([("600000.SH", "20261216"), ("900901.SH", "20261216"), ("920001.BJ", "20261216")])
    written: list[pd.DataFrame] = []
    monkeypatch.setattr(source, "build_cache_path", lambda *_args, **_kwargs: "cache")
    monkeypatch.setattr(source, "_cached_stock_daily_snapshot_items", lambda *_args: [])
    monkeypatch.setattr(source, "_fetch_stock_daily_snapshot_frame", lambda _day: frame)
    monkeypatch.setattr(source, "write_cache_frame", lambda _path, value: written.append(value.copy()))

    items = source.get_stock_daily_snapshot_full("2026-12-16")

    assert [item.code for item in items] == ["600000"]
    assert written and written[0]["ts_code"].tolist() == ["600000.SH"]


def test_legacy_daily_cache_drops_out_of_scope_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = _daily_frame([("600000.SH", "20261216"), ("200002.SZ", "20261216"), ("00700.HK", "20261216")])
    monkeypatch.setattr(source, "read_cache_frame", lambda _path: frame)

    items = source._cached_stock_daily_snapshot_items("legacy-cache", "2026-12-16")

    assert [item.code for item in items] == ["600000"]


def test_adjustment_factor_target_rejects_out_of_scope_before_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_provider():
        raise AssertionError("provider must not be initialized for out-of-scope targets")

    monkeypatch.setattr(source, "get_ts_pro", unexpected_provider)
    for code in ("900901", "200002", "00700.HK", "430001", "920001", "689009", "600000.SZ"):
        assert source.get_adj_factors(code, "2026-12-16", "2026-12-16", "2026-12-16") == []


def test_adjustment_factor_request_uses_canonical_scoped_target(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, dict[str, object]]] = []
    pro = SimpleNamespace(adj_factor=lambda **_kwargs: None, daily=lambda **_kwargs: None)
    monkeypatch.setattr(source, "get_ts_pro", lambda: pro)

    def fake_call(api_name, _fetcher, **kwargs):
        calls.append((api_name, kwargs))
        if api_name == "adj_factor":
            return pd.DataFrame([{"ts_code": "302132.SZ", "trade_date": "20261216", "adj_factor": 1.5}])
        return pd.DataFrame([{"trade_date": "20261216"}])

    monkeypatch.setattr(source, "call_tushare_api", fake_call)

    items = source.get_adj_factors("SZSE.302132", "2026-12-16", "2026-12-16", "2026-12-16")

    assert calls[0][1]["ts_code"] == "302132.SZ"
    assert [(item.code, item.adj_factor) for item in items] == [("302132", 1.5)]


def test_adjustment_factor_snapshot_filters_mixed_market_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = pd.DataFrame(
        [
            {"ts_code": "600000.SH", "trade_date": "20261216", "adj_factor": 1},
            {"ts_code": "302132.SZ", "trade_date": "20261216", "adj_factor": 2},
            {"ts_code": "900901.SH", "trade_date": "20261216", "adj_factor": 3},
            {"ts_code": "200002.SZ", "trade_date": "20261216", "adj_factor": 4},
            {"ts_code": "00700.HK", "trade_date": "20261216", "adj_factor": 5},
            {"ts_code": "920001.BJ", "trade_date": "20261216", "adj_factor": 6},
            {"ts_code": "689009.SH", "trade_date": "20261216", "adj_factor": 7},
            {"ts_code": "600001.SZ", "trade_date": "20261216", "adj_factor": 8},
        ]
    )
    monkeypatch.setattr(source, "get_ts_pro", lambda: SimpleNamespace(adj_factor=lambda **_kwargs: None))
    monkeypatch.setattr(source, "call_tushare_api", lambda *_args, **_kwargs: frame)

    items = source.get_adj_factor_snapshot("2026-12-16")

    assert [(item.code, item.adj_factor) for item in items] == [("302132", 2), ("600000", 1)]


def test_adjustment_factor_snapshot_rejects_duplicate_a_share_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = pd.DataFrame(
        [
            {"ts_code": "600000.SH", "trade_date": "20261216", "adj_factor": 1},
            {"ts_code": "600000.SH", "trade_date": "20261216", "adj_factor": 2},
        ]
    )
    monkeypatch.setattr(source, "get_ts_pro", lambda: SimpleNamespace(adj_factor=lambda **_kwargs: None))
    monkeypatch.setattr(source, "call_tushare_api", lambda *_args, **_kwargs: frame)

    with pytest.raises(RuntimeError, match="duplicate identity"):
        source.get_adj_factor_snapshot("2026-12-16")

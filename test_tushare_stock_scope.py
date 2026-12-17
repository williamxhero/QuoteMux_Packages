from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from packages.tushare import source
from packages.tushare.rate_limit import TushareRateLimiter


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


def test_explicit_snapshot_target_validator_accepts_all_supported_code_families() -> None:
    codes = ["600001", "601001", "603001", "605001", "688001", "000001", "001001", "002001", "003001", "300001", "301001", "302132"]
    assert [code for code, _suffix in source._explicit_snapshot_targets(codes)] == codes


def test_daily_snapshot_rejects_duplicate_in_scope_identity() -> None:
    frame = _daily_frame([("600000.SH", "20261216"), ("600000.SH", "20261216")])

    with pytest.raises(RuntimeError, match="duplicate identity"):
        source._stock_daily_snapshot_items_from_frame(frame, "2026-12-16")


def test_snapshots_without_targets_do_not_initialize_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_provider():
        raise AssertionError("provider must not be initialized without explicit targets")

    monkeypatch.setattr(source, "get_ts_pro", unexpected_provider)
    assert source.get_stock_daily_snapshot_full("2026-12-16") == []
    assert source.get_stock_daily_snapshot_full("2026-12-16", []) == []
    assert source.get_adj_factor_snapshot("2026-12-16") == []
    assert source.get_adj_factor_snapshot("2026-12-16", []) == []


@pytest.mark.parametrize("bad", ["900901", "200002", "00700.HK", "430001", "920001", "689009", "600000.SZ"])
def test_snapshot_mixed_targets_are_rejected_before_provider(monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    def unexpected_provider():
        raise AssertionError("provider must not be initialized for invalid targets")

    monkeypatch.setattr(source, "get_ts_pro", unexpected_provider)
    with pytest.raises(ValueError, match="ordinary A share"):
        source.get_stock_daily_snapshot_full("2026-12-16", ["600000", bad])
    with pytest.raises(ValueError, match="ordinary A share"):
        source.get_adj_factor_snapshot("2026-12-16", ["600000", bad])


def test_daily_snapshot_requests_each_explicit_target(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, object]] = []
    pro = SimpleNamespace(daily=lambda **_kwargs: None)
    monkeypatch.setattr(source, "get_ts_pro", lambda: pro)
    monkeypatch.setattr(source, "build_cache_path", lambda _provider, namespace, params: (tuple(namespace), tuple(sorted(params.items()))))
    monkeypatch.setattr(source, "read_cache_frame", lambda _path: pd.DataFrame())
    monkeypatch.setattr(source, "_cached_stock_daily_snapshot_items", lambda *_args: [])
    monkeypatch.setattr(source, "write_cache_frame", lambda *_args: None)

    def fake_call(_api, _fetcher, **kwargs):
        calls.append(kwargs)
        return _daily_frame([(kwargs["ts_code"], kwargs["trade_date"])])

    monkeypatch.setattr(source, "call_tushare_api", fake_call)
    items = source.get_stock_daily_snapshot_full("2026-12-16", ["600000", "SZSE.302132"])

    assert [call["ts_code"] for call in calls] == ["600000.SH", "302132.SZ"]
    assert all("trade_date" in call and "fields" in call for call in calls)
    assert [item.code for item in items] == ["302132", "600000"]


def test_daily_snapshot_rejects_provider_identity_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(source, "get_ts_pro", lambda: SimpleNamespace(daily=lambda **_kwargs: None))
    monkeypatch.setattr(source, "build_cache_path", lambda *_args, **_kwargs: "cache")
    monkeypatch.setattr(source, "read_cache_frame", lambda _path: pd.DataFrame())
    monkeypatch.setattr(source, "_cached_stock_daily_snapshot_items", lambda *_args: [])
    monkeypatch.setattr(source, "call_tushare_api", lambda *_args, **_kwargs: _daily_frame([("600001.SH", "20261216")]))
    with pytest.raises(RuntimeError, match="outside requested target"):
        source.get_stock_daily_snapshot_full("2026-12-16", ["600000"])


def test_daily_snapshot_none_response_fails_without_cache_write(monkeypatch: pytest.MonkeyPatch) -> None:
    writes: list[object] = []
    monkeypatch.setattr(source, "get_ts_pro", lambda: SimpleNamespace(daily=lambda **_kwargs: None))
    monkeypatch.setattr(source, "build_cache_path", lambda *_args, **_kwargs: "cache")
    monkeypatch.setattr(source, "read_cache_frame", lambda _path: pd.DataFrame())
    monkeypatch.setattr(source, "call_tushare_api", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(source, "write_cache_frame", lambda *args: writes.append(args))

    with pytest.raises(RuntimeError, match="response is None"):
        source.get_stock_daily_snapshot_full("2026-12-16", ["600000"])
    assert writes == []


def test_stock_quotes_rejects_raw_pro_bar_identity_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(source, "get_provider_api_key", lambda: "test")
    monkeypatch.setattr(source, "ts", SimpleNamespace(set_token=lambda _token: None, pro_bar=lambda **_kwargs: pd.DataFrame()))
    monkeypatch.setattr(source, "call_tushare_api", lambda *_args, **_kwargs: pd.DataFrame([{
        "ts_code": "200002.SZ",
        "trade_date": "20261216",
        "open": 1,
        "high": 1,
        "low": 1,
        "close": 1,
        "vol": 100,
        "amount": 1,
    }]))

    with pytest.raises(RuntimeError, match="identity mismatch"):
        source._fetch_stock_quotes_frame("600000", "1d", None, None, "none")


def test_tushare_rate_limiter_wait_is_bounded_by_call_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    limiter = TushareRateLimiter(1, period_seconds=60, state_key="", max_wait_seconds=0.01)
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    limiter.call(lambda: "first")
    with pytest.raises(TimeoutError, match="rate limit unavailable"):
        limiter.call(lambda: "second")


def test_daily_snapshot_cache_isolated_by_exact_target_set(monkeypatch: pytest.MonkeyPatch) -> None:
    paths: list[object] = []
    monkeypatch.setattr(source, "get_ts_pro", lambda: SimpleNamespace(daily=lambda **_kwargs: None))
    monkeypatch.setattr(source, "build_cache_path", lambda _provider, namespace, params: (tuple(namespace), tuple(sorted(params.items()))))
    monkeypatch.setattr(source, "read_cache_frame", lambda path: paths.append(path) or pd.DataFrame())
    monkeypatch.setattr(source, "_cached_stock_daily_snapshot_items", lambda *_args: [])
    monkeypatch.setattr(source, "call_tushare_api", lambda _api, _fetcher, **kwargs: _daily_frame([(kwargs["ts_code"], "20261216")]))
    monkeypatch.setattr(source, "write_cache_frame", lambda *_args: None)

    source.get_stock_daily_snapshot_full("2026-12-16", ["600000"])
    source.get_stock_daily_snapshot_full("2026-12-16", ["600000", "000001"])

    target_paths = [path for path in paths if path[0] == tuple(source._DAILY_SNAPSHOT_CACHE_NAMESPACE)]
    assert len(target_paths) == 2
    assert target_paths[0] != target_paths[1]


def test_partial_target_cache_resumes_only_missing_codes(monkeypatch: pytest.MonkeyPatch) -> None:
    requests: list[str] = []
    partial = _daily_frame([("600000.SH", "20261216")])
    monkeypatch.setattr(source, "build_cache_path", lambda _provider, namespace, params: (tuple(namespace), tuple(sorted(params.items()))))

    def read_cache(path):
        return partial if path[0] == tuple(source._DAILY_SNAPSHOT_CACHE_NAMESPACE) else pd.DataFrame()

    monkeypatch.setattr(source, "read_cache_frame", read_cache)
    monkeypatch.setattr(source, "_cached_stock_daily_snapshot_items", lambda path, day: source._stock_daily_snapshot_items_from_frame(read_cache(path), day))
    monkeypatch.setattr(source, "get_ts_pro", lambda: SimpleNamespace(daily=lambda **_kwargs: None))

    def fake_call(_api, _fetcher, **kwargs):
        requests.append(kwargs["ts_code"])
        return _daily_frame([(kwargs["ts_code"], "20261216")])

    monkeypatch.setattr(source, "call_tushare_api", fake_call)
    monkeypatch.setattr(source, "write_cache_frame", lambda *_args: None)

    items = source.get_stock_daily_snapshot_full("2026-12-16", ["600000", "000001"])

    assert requests == ["000001.SZ"]
    assert [item.code for item in items] == ["000001", "600000"]


def test_daily_snapshot_compatibility_returns_empty_then_quotes_fetch_only_target(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(source, "get_ts_pro", lambda: SimpleNamespace(daily=lambda **_kwargs: None))
    monkeypatch.setattr(source, "build_cache_path", lambda *_args, **_kwargs: "cache")
    monkeypatch.setattr(source, "read_cache_frame", lambda _path: pd.DataFrame())
    monkeypatch.setattr(source, "_cached_stock_daily_snapshot_items", lambda *_args: [])
    monkeypatch.setattr(source, "write_cache_frame", lambda *_args: None)
    monkeypatch.setattr(source, "ts", SimpleNamespace(pro_bar=lambda **_kwargs: None, set_token=lambda _token: None))
    monkeypatch.setattr(source, "get_provider_api_key", lambda: "test-token")

    assert source.get_stock_daily_snapshot_full("2026-12-16") == []

    def fake_call(api_name, _fetcher, **kwargs):
        assert api_name == "pro_bar"
        calls.append(kwargs["ts_code"])
        return _daily_frame([(kwargs["ts_code"], "20261216")])

    monkeypatch.setattr(source, "call_tushare_api", fake_call)
    rows = source.get_stock_quotes(["600000"], "1d", "2026-12-16", "", "", "", "", None, "none")
    assert calls == ["600000.SH"]
    assert [item.code for item in rows] == ["600000"]


def test_stock_quotes_validates_entire_code_list_before_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(source, "_fetch_stock_quotes_frame", lambda *_args: pytest.fail("provider fetch must not run"))
    with pytest.raises(ValueError, match="ordinary A share"):
        source.get_stock_quotes(["600000", "00700.HK"], "1d", "2026-12-16", "", "", "", "", None, "none")


def test_legacy_daily_cache_drops_out_of_scope_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = _daily_frame([("600000.SH", "20261216"), ("200002.SZ", "20261216"), ("00700.HK", "20261216")])
    monkeypatch.setattr(source, "read_cache_frame", lambda _path: frame)

    items = source._cached_stock_daily_snapshot_items("legacy-cache", "2026-12-16")

    assert [item.code for item in items] == ["600000"]


def test_legacy_mixed_snapshot_cache_is_read_only_and_scope_filtered(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = _daily_frame([("600000.SH", "20261216"), ("200002.SZ", "20261216"), ("00700.HK", "20261216"), ("920001.BJ", "20261216")])
    paths: list[object] = []

    def cache_reader(path):
        paths.append(path)
        namespace = path[1] if isinstance(path, tuple) and len(path) > 1 else ()
        return frame if namespace == tuple(source._LEGACY_DAILY_SNAPSHOT_CACHE_NAMESPACE) else pd.DataFrame()

    monkeypatch.setattr(source, "build_cache_path", lambda _provider, namespace, params: ("tushare", tuple(namespace), tuple(sorted(params.items()))))
    monkeypatch.setattr(source, "read_cache_frame", cache_reader)
    monkeypatch.setattr(source, "get_ts_pro", lambda: pytest.fail("complete legacy cache should avoid provider access"))
    monkeypatch.setattr(source, "write_cache_frame", lambda *_args: pytest.fail("legacy cache must remain read-only"))

    items = source.get_stock_daily_snapshot_full("2026-12-16", ["600000"])

    assert [item.code for item in items] == ["600000"]
    assert any(path[1] == tuple(source._LEGACY_DAILY_SNAPSHOT_CACHE_NAMESPACE) for path in paths)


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


def test_adjustment_factor_snapshot_requests_each_explicit_target(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(source, "get_ts_pro", lambda: SimpleNamespace(adj_factor=lambda **_kwargs: None))
    monkeypatch.setattr(source, "build_cache_path", lambda *_args, **_kwargs: "cache")
    monkeypatch.setattr(source, "read_cache_frame", lambda _path: pd.DataFrame())

    def fake_call(_api, _fetcher, **kwargs):
        calls.append(kwargs)
        return pd.DataFrame([{"ts_code": kwargs["ts_code"], "trade_date": kwargs["trade_date"], "adj_factor": 1.25}])

    monkeypatch.setattr(source, "call_tushare_api", fake_call)
    monkeypatch.setattr(source, "write_cache_frame", lambda *_args: None)
    items = source.get_adj_factor_snapshot("2026-12-16", ["600000", "SZSE.302132"])

    assert [call["ts_code"] for call in calls] == ["600000.SH", "302132.SZ"]
    assert all("trade_date" in call and "ts_code" in call for call in calls)
    assert [item.code for item in items] == ["302132", "600000"]


def test_adjustment_factor_snapshot_rejects_provider_identity_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(source, "get_ts_pro", lambda: SimpleNamespace(adj_factor=lambda **_kwargs: None))
    monkeypatch.setattr(source, "build_cache_path", lambda *_args, **_kwargs: "cache")
    monkeypatch.setattr(source, "read_cache_frame", lambda _path: pd.DataFrame())
    monkeypatch.setattr(source, "call_tushare_api", lambda *_args, **_kwargs: pd.DataFrame([{"ts_code": "600001.SH", "trade_date": "20261216", "adj_factor": 1}]))
    with pytest.raises(RuntimeError, match="outside requested target"):
        source.get_adj_factor_snapshot("2026-12-16", ["600000"])


def test_adjustment_factor_snapshot_none_response_fails_without_cache_write(monkeypatch: pytest.MonkeyPatch) -> None:
    writes: list[object] = []
    monkeypatch.setattr(source, "get_ts_pro", lambda: SimpleNamespace(adj_factor=lambda **_kwargs: None))
    monkeypatch.setattr(source, "build_cache_path", lambda *_args, **_kwargs: "cache")
    monkeypatch.setattr(source, "read_cache_frame", lambda _path: pd.DataFrame())
    monkeypatch.setattr(source, "call_tushare_api", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(source, "write_cache_frame", lambda *args: writes.append(args))

    with pytest.raises(RuntimeError, match="response is None"):
        source.get_adj_factor_snapshot("2026-12-16", ["600000"])
    assert writes == []


def test_adjustment_factor_snapshot_cache_isolated_by_target_set(monkeypatch: pytest.MonkeyPatch) -> None:
    paths: list[object] = []
    monkeypatch.setattr(source, "get_ts_pro", lambda: SimpleNamespace(adj_factor=lambda **_kwargs: None))
    monkeypatch.setattr(source, "build_cache_path", lambda _provider, namespace, params: (tuple(namespace), tuple(sorted(params.items()))))
    monkeypatch.setattr(source, "read_cache_frame", lambda path: paths.append(path) or pd.DataFrame())
    monkeypatch.setattr(source, "call_tushare_api", lambda _api, _fetcher, **kwargs: pd.DataFrame([{"ts_code": kwargs["ts_code"], "trade_date": "20261216", "adj_factor": 1}]))
    monkeypatch.setattr(source, "write_cache_frame", lambda *_args: None)

    source.get_adj_factor_snapshot("2026-12-16", ["600000"])
    source.get_adj_factor_snapshot("2026-12-16", ["600000", "000001"])

    assert paths[0] != paths[1]


def test_adjustment_factor_snapshot_merges_partial_cache_with_fetched_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    cached = pd.DataFrame([{"ts_code": "600000.SH", "trade_date": "20261216", "adj_factor": 1.0}])
    written: list[pd.DataFrame] = []
    monkeypatch.setattr(source, "get_ts_pro", lambda: SimpleNamespace(adj_factor=lambda **_kwargs: None))
    monkeypatch.setattr(source, "build_cache_path", lambda *_args, **_kwargs: "cache")
    monkeypatch.setattr(source, "read_cache_frame", lambda _path: cached)

    def fake_call(_api, _fetcher, **kwargs):
        if kwargs["ts_code"] == "600000.SH":
            return pd.DataFrame(columns=["ts_code", "trade_date", "adj_factor"])
        return pd.DataFrame([{"ts_code": "000001.SZ", "trade_date": "20261216", "adj_factor": 2.0}])

    monkeypatch.setattr(source, "call_tushare_api", fake_call)
    monkeypatch.setattr(source, "write_cache_frame", lambda _path, frame: written.append(frame.copy()))

    items = source.get_adj_factor_snapshot("2026-12-16", ["600000", "000001"])

    assert [(item.code, item.adj_factor) for item in items] == [("000001", 2.0), ("600000", 1.0)]
    assert len(written) == 2
    # A valid factor row is itself a completion checkpoint. The marker is
    # needed only to remember a valid empty response for a target.
    assert set(written[-1].loc[~written[-1]["_snapshot_complete"].fillna(False), "ts_code"]) == {"600000.SH", "000001.SZ"}
    assert set(written[-1].loc[written[-1]["_snapshot_complete"].fillna(False), "ts_code"]) == {"000001.SZ"}


def test_daily_snapshot_checkpoint_survives_mid_target_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    cache = pd.DataFrame()
    calls: list[str] = []
    fail = True
    monkeypatch.setattr(source, "build_cache_path", lambda *_args, **_kwargs: "cache")
    monkeypatch.setattr(source, "read_cache_frame", lambda _path: cache.copy())
    monkeypatch.setattr(source, "get_ts_pro", lambda: SimpleNamespace(daily=lambda **_kwargs: None))
    monkeypatch.setattr(source, "_cached_stock_daily_snapshot_items", lambda *_args: [])

    def fake_call(_api, _fetcher, **kwargs):
        nonlocal fail
        code = kwargs["ts_code"]
        calls.append(code)
        if code == "000001.SZ" and fail:
            raise TimeoutError("simulated limiter wait")
        return _daily_frame([(code, "20261216")])

    def write_cache(_path, frame):
        nonlocal cache
        cache = frame.copy()

    monkeypatch.setattr(source, "call_tushare_api", fake_call)
    monkeypatch.setattr(source, "write_cache_frame", write_cache)

    with pytest.raises(TimeoutError, match="simulated limiter wait"):
        source.get_stock_daily_snapshot_full("2026-12-16", ["600000", "000001"])
    assert calls == ["600000.SH", "000001.SZ"]
    fail = False
    items = source.get_stock_daily_snapshot_full("2026-12-16", ["600000", "000001"])
    assert calls == ["600000.SH", "000001.SZ", "000001.SZ"]
    assert [item.code for item in items] == ["000001", "600000"]


def test_daily_snapshot_real_handler_resumes_5000_single_code_targets_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the real package handler across a full target set with fake provider/cache."""
    import warnings

    codes = [f"{code:06d}" for code in range(1, 4000)] + [f"{code:06d}" for code in range(600000, 601001)]
    assert len(codes) == 5000
    cache: dict[object, pd.DataFrame] = {}
    provider_calls = 0
    simulated_wait_seconds = 0
    failed_code = codes[2500]
    fail_once = True
    monkeypatch.setattr(source, "get_ts_pro", lambda: SimpleNamespace(daily=lambda **_kwargs: None))
    monkeypatch.setattr(
        source,
        "build_cache_path",
        lambda _provider, namespace, params: (tuple(namespace), tuple(sorted(params.items()))),
    )
    monkeypatch.setattr(source, "read_cache_frame", lambda path: cache.get(path, pd.DataFrame()).copy())
    monkeypatch.setattr(source, "_cached_stock_daily_snapshot_items", lambda *_args: [])

    def write_cache(path, frame):
        cache[path] = frame.copy()

    def call_provider(_api, _fetcher, **kwargs):
        nonlocal provider_calls, simulated_wait_seconds, fail_once
        code = kwargs["ts_code"].split(".", 1)[0]
        provider_calls += 1
        if provider_calls % 700 == 0:
            simulated_wait_seconds += 60
        if code == failed_code and fail_once:
            fail_once = False
            raise TimeoutError("simulated rolling-window wait")
        return _daily_frame([(kwargs["ts_code"], kwargs["trade_date"])])

    monkeypatch.setattr(source, "call_tushare_api", call_provider)
    monkeypatch.setattr(source, "write_cache_frame", write_cache)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        first_result = []
        for code in codes:
            try:
                first_result.extend(source.get_stock_daily_snapshot_full("2026-12-16", [code]))
            except TimeoutError:
                continue
        retry_result = []
        for code in codes:
            retry_result.extend(source.get_stock_daily_snapshot_full("2026-12-16", [code]))

    assert len(first_result) == 4999
    assert len(retry_result) == 5000
    assert provider_calls == 5001
    assert simulated_wait_seconds == 420


def test_daily_snapshot_caches_valid_empty_response_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    cache = pd.DataFrame()
    calls: list[str] = []
    monkeypatch.setattr(source, "build_cache_path", lambda *_args, **_kwargs: "cache")
    monkeypatch.setattr(source, "read_cache_frame", lambda _path: cache.copy())
    monkeypatch.setattr(source, "get_ts_pro", lambda: SimpleNamespace(daily=lambda **_kwargs: None))
    monkeypatch.setattr(source, "_cached_stock_daily_snapshot_items", lambda *_args: [])
    monkeypatch.setattr(source, "call_tushare_api", lambda *_args, **kwargs: calls.append(kwargs["ts_code"]) or pd.DataFrame())

    def write_cache(_path, frame):
        nonlocal cache
        cache = frame.copy()

    monkeypatch.setattr(source, "write_cache_frame", write_cache)
    assert source.get_stock_daily_snapshot_full("2026-12-16", ["600000"]) == []
    assert source.get_stock_daily_snapshot_full("2026-12-16", ["600000"]) == []
    assert calls == ["600000.SH"]


def test_adjustment_factor_snapshot_rejects_duplicate_a_share_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = pd.DataFrame(
        [
            {"ts_code": "600000.SH", "trade_date": "20261216", "adj_factor": 1},
            {"ts_code": "600000.SH", "trade_date": "20261216", "adj_factor": 2},
        ]
    )
    monkeypatch.setattr(source, "get_ts_pro", lambda: SimpleNamespace(adj_factor=lambda **_kwargs: None))
    monkeypatch.setattr(source, "build_cache_path", lambda *_args, **_kwargs: "cache")
    monkeypatch.setattr(source, "read_cache_frame", lambda _path: pd.DataFrame())
    monkeypatch.setattr(source, "call_tushare_api", lambda *_args, **_kwargs: frame)

    with pytest.raises(RuntimeError, match="duplicate identity"):
        source.get_adj_factor_snapshot("2026-12-16", ["600000"])


def test_index_quote_handler_still_reads_index_cache_without_stock_targets(monkeypatch: pytest.MonkeyPatch) -> None:
    index_frame = pd.DataFrame(
        [{
            "index_code": "000001.SH",
            "trade_time": "2026-12-16",
            "open": 10,
            "high": 11,
            "low": 9,
            "close": 10,
            "pre_close": 9,
            "change": 1,
            "pct_chg": 11.11,
            "volume2": 100,
            "amount": 1000,
        }]
    )
    monkeypatch.setattr(source, "build_cache_path", lambda *_args, **_kwargs: "index-cache")
    monkeypatch.setattr(source, "read_cache_frame", lambda _path: index_frame)
    monkeypatch.setattr(source, "plan_missing_ranges", lambda *_args: [])

    items = source.get_index_quotes(["000001.SH"], "1d", "2026-12-16", "", "", None)

    assert len(items) == 1
    assert items[0].index_code == "000001"
    assert items[0].close == 10

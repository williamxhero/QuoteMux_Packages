from __future__ import annotations

import json
from pathlib import Path


MANIFEST_PATH = Path(__file__).parents[1] / "packages" / "a_stock_data" / "quotemux_package.json"
EXPECTED_CAPABILITIES = {
    "stocks.quotes.daily",
    "stocks.quotes.daily_snapshot",
    "stocks.quotes.daily_no_trade",
    "stocks.indicators.price_band_snapshot",
}


def _manifest() -> dict[str, object]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def test_a_stock_data_manifest_advertises_daily_contracts() -> None:
    manifest = _manifest()
    capabilities = manifest["capabilities"]
    assert manifest["package_id"] == "a_stock_data"
    assert {item["capability_id"] for item in capabilities} == EXPECTED_CAPABILITIES

    handlers = manifest["handler_targets"]
    assert set(handlers) == {
        "get_stock_quotes",
        "get_stock_daily_snapshot_full",
        "get_stock_daily_no_trade_placeholders",
        "get_stock_price_band_snapshot",
    }
    assert all(target.startswith("quotemux_packages.a_stock_data.") for target in handlers.values())


def test_daily_no_trade_is_internal_non_mergeable_capability() -> None:
    manifest = _manifest()
    no_trade = next(
        item for item in manifest["capabilities"]
        if item["capability_id"] == "stocks.quotes.daily_no_trade"
    )
    assert no_trade["handler_name"] == "get_stock_daily_no_trade_placeholders"
    assert no_trade["mergeable"] is False

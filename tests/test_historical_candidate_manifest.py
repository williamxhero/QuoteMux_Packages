from __future__ import annotations

import json
from pathlib import Path


MANIFEST_PATH = (
    Path(__file__).parents[1]
    / "packages"
    / "historical_candidate"
    / "quotemux_package.json"
)

EXPECTED_CANDIDATE_CAPABILITIES = {
    "stocks.trades.transactions",
    "stocks.indicators.money_flow.source_native",
    "stocks.indicators.dividend_source_native",
    "stocks.indicators.volume_ratio_source_native",
    "stocks.indicators.daily_market_value_derived_candidate",
    "stocks.indicators.daily_valuation_pytdx_derived_candidate",
    "stocks.finance.pytdx_finance_info_source_native",
    "stocks.corporate_actions.pytdx_xdxr_source_native",
}


def _manifest() -> dict[str, object]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def test_historical_candidate_manifest_registers_candidate_capabilities() -> None:
    manifest = _manifest()
    assert manifest["package_id"] == "historical_candidate"

    capabilities = manifest["capabilities"]
    capability_ids = {item["capability_id"] for item in capabilities}
    assert EXPECTED_CANDIDATE_CAPABILITIES <= capability_ids

    handlers = manifest["handler_targets"]
    for handler_name, target in handlers.items():
        assert target.startswith("quotemux_packages.historical_candidate.source:")
        assert handler_name in target.rsplit(":", 1)[1]


def test_historical_candidate_capabilities_are_non_mergeable() -> None:
    manifest = _manifest()
    by_id = {item["capability_id"]: item for item in manifest["capabilities"]}
    assert all(by_id[item]["mergeable"] is False for item in EXPECTED_CANDIDATE_CAPABILITIES)

from __future__ import annotations

import json
from pathlib import Path

import pytest

from quotemux_packages.historical_candidate import source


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


def test_daily_candidate_loader_rejects_symlinked_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows_path = tmp_path / "rows.json"
    rows_path.write_text("[]", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")

    original_is_symlink = Path.is_symlink
    monkeypatch.setattr(
        Path,
        "is_symlink",
        lambda path: path == manifest_path or original_is_symlink(path),
    )

    with pytest.raises(source.HistoricalCandidateUnavailable, match="manifest must not be a symlink"):
        source._load_daily_rows(rows_path, "2026-12-29")


@pytest.mark.parametrize(
    ("loader_name", "arguments"),
    [
        ("_load_intraday_rows", ("2026-12-29", "1m")),
        ("_load_index_rows", ()),
        ("_load_transaction_direction_summary_rows", ("2026-12-29",)),
        ("_load_transaction_rows", ("2026-12-29",)),
        ("_load_adj_factor_rows", ()),
        ("_indicator_rows", ("", "", "", "", "")),
    ],
)
def test_candidate_loaders_reject_symlinked_manifests(
    loader_name: str,
    arguments: tuple[str, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows_path = tmp_path / "rows.json"
    rows_path.write_text("[]", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")
    if loader_name == "_indicator_rows":
        monkeypatch.setenv("QUOTEMUX_HISTORICAL_CANDIDATE_ROOT", str(rows_path))

    original_is_symlink = Path.is_symlink
    monkeypatch.setattr(
        Path,
        "is_symlink",
        lambda path: path == manifest_path or original_is_symlink(path),
    )

    loader = getattr(source, loader_name)
    with pytest.raises(source.HistoricalCandidateUnavailable, match="manifest must not be a symlink"):
        loader(rows_path, *arguments) if loader_name != "_indicator_rows" else loader(*arguments)

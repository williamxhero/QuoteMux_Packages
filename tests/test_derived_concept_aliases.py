from __future__ import annotations

import copy
import json
from importlib.resources import files

import pytest
from quotemux_packages.derived_core.concept_aliases import derive_concept_alias_asset


def snapshot(provider: str, code: str, name: str, members: list[str], **extra: object) -> dict[str, object]:
    return {
        "provider": provider,
        "board_type": "em",
        "board_code": code,
        "board_name": name,
        "category": "concept",
        "trade_date": "20261230",
        "member_stock_codes": members,
        **extra,
    }


def run(snapshots: list[dict[str, object]], registry: dict[str, object] | None = None) -> dict[str, object]:
    return derive_concept_alias_asset(
        "2026-12-30",
        snapshots,
        [],
        registry or {"next_id": 1, "signature_to_id": {}},
    )


def test_manifest_declares_pure_derived_alias_capability() -> None:
    manifest = json.loads(files("quotemux_packages.derived_core").joinpath("quotemux_package.json").read_text(encoding="utf-8"))
    capability = next(item for item in manifest["capabilities"] if item["capability_id"] == "concepts.aliases.derive")
    assert capability["support_level"] == "derived"
    assert capability["handler_name"] == "derive_concept_alias_asset"
    assert manifest["handler_targets"][capability["handler_name"]] == (
        "quotemux_packages.derived_core.concept_aliases:derive_concept_alias_asset"
    )


def test_matching_snapshots_derive_deterministic_alias_and_review_candidate() -> None:
    rows = [
        snapshot("akshare", "BK0001", "Alpha Concept", ["000001", "600000"]),
        snapshot("tushare", "BK0002", "Alpha", ["000001", "600000"]),
        snapshot("akshare", "BK0003", "Zeta Sector", ["002001"]),
    ]
    first = run(rows)
    second = run(list(reversed(rows)))
    assert first == second
    assert [item["concept_id"] for item in first["groups"]] == ["C1", "C2"]
    assert first["groups"][0]["canonical_name"] == "Alpha"
    assert first["candidates"][0]["status"] == "confirmed"
    assert first["registry_state"]["signature_to_id"]


def test_registry_preserves_existing_concept_id_and_does_not_mutate_input() -> None:
    rows = [snapshot("akshare", "BK0001", "Alpha", ["000001", "600000"])]
    state = {"next_id": 9, "signature_to_id": {"akshare|em|BK0001": "C4"}}
    before = copy.deepcopy(state)
    result = run(rows, state)
    assert state == before
    assert result["groups"][0]["concept_id"] == "C4"
    assert result["registry_state"]["next_id"] >= 5


def test_manual_confirmed_alias_groups_snapshots_and_keeps_canonical_name() -> None:
    rows = [
        snapshot("akshare", "BK0001", "Alpha", ["000001"]),
        snapshot("tushare", "BK0002", "AI Industry", ["600000"]),
    ]
    result = derive_concept_alias_asset(
        "20261230",
        rows,
        [
            {
                "provider": "akshare",
                "board_type": "em",
                "board_code": "BK0001",
                "concept_id": "C8",
                "canonical_name": "AI Industry",
                "decision": "confirmed",
            },
            {
                "provider": "tushare",
                "board_type": "em",
                "board_code": "BK0002",
                "concept_id": "C8",
                "canonical_name": "AI Industry",
                "decision": "confirmed",
            },
        ],
        {"next_id": 9, "signature_to_id": {"akshare|em|BK0001\ntushare|em|BK0002": "C8"}},
    )
    assert len(result["groups"]) == 1
    assert result["groups"][0]["concept_id"] == "C8"
    assert result["groups"][0]["canonical_name"] == "AI Industry"


def test_filters_out_non_shsz_and_invalid_venue_members() -> None:
    result = run(
        [
            snapshot(
                "akshare",
                "BK0001",
                "SHSZ Scope",
                ["000001", "600000", "430001", "900901", "688001", "000002", "000003"],
                member_markets={"000001": "SZSE", "600000": "SHSE", "000002": "SHSE", "000003": "TEST"},
            )
        ]
    )
    members = result["groups"][0]["members"]
    assert len(members) == 1
    assert members[0]["provider_concept_code"] == "BK0001"
    assert result["groups"][0]["start_date"] == "20000101"


def test_rejects_bad_dates_duplicate_snapshots_and_bad_registry() -> None:
    with pytest.raises(ValueError, match="trade date"):
        run([snapshot("akshare", "BK0001", "Concept", [], trade_date="bad")])
    duplicate = snapshot("akshare", "BK0001", "Concept", [])
    with pytest.raises(ValueError, match="duplicate"):
        run([duplicate, duplicate])
    with pytest.raises(ValueError, match="registry"):
        run([], {"next_id": True, "signature_to_id": {}})


def test_empty_input_is_pure_and_deterministic() -> None:
    expected = {"groups": [], "candidates": [], "registry_state": {"next_id": 1, "signature_to_id": {}}}
    assert run([]) == expected
    assert run([]) == expected
    assert run([snapshot("akshare", "BK0001", "Empty", ["430001", "900901"])]) == expected


def test_rejects_malformed_snapshot_range_and_conflicting_registry_ids() -> None:
    with pytest.raises(ValueError, match="snapshot dates"):
        run([snapshot("akshare", "BK0001", "Concept", ["000001"], start_date="not-a-date")])
    with pytest.raises(ValueError, match="conflicting IDs"):
        run([], {"next_id": 3, "signature_to_id": {"x": "C1", "y": "C1"}})

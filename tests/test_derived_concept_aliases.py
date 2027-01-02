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


def test_input_receipt_is_deterministic_and_binds_complete_inputs() -> None:
    from quotemux_packages.derived_core.concept_aliases import _input_receipt

    source = snapshot("alpha", "A1", "新能源", ["600000", "000001"])
    registry = {"next_id": 2, "signature_to_id": {"alpha|em|A1": "C1"}}
    first = _input_receipt("20261230", [source], [], registry)
    reordered = _input_receipt(
        "20261230",
        [dict(reversed(tuple(source.items())))],
        [],
        {"signature_to_id": {"alpha|em|A1": "C1"}, "next_id": 2},
    )
    assert first == reordered
    assert first["snapshot_count"] == 1
    assert first["sha256"] != _input_receipt(
        "20261230", [{**source, "board_name": "新能源2"}], [], registry
    )["sha256"]
    assert first["sha256"] != _input_receipt(
        "20261229", [source], [], registry
    )["sha256"]
    empty = _input_receipt("20261230", [], [], registry)
    assert empty["snapshot_count"] == 0
    assert len(empty["sha256"]) == 64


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


def test_filters_out_non_shsz_members_and_rejects_invalid_venue() -> None:
    result = run(
        [
            snapshot(
                "akshare",
                "BK0001",
                "SHSZ Scope",
                ["000001", "600000", "430001", "900901", "688001", "000002"],
                member_markets={"000001": "SZSE", "600000": "SHSE", "000002": "SHSE"},
            )
        ]
    )
    members = result["groups"][0]["members"]
    assert len(members) == 1
    assert members[0]["provider_concept_code"] == "BK0001"
    assert result["groups"][0]["start_date"] == "20000101"
    with pytest.raises(ValueError, match="venue"):
        run([snapshot("akshare", "BK0002", "Bad Venue", ["000003"], member_markets={"000003": "TEST"})])
    with pytest.raises(ValueError, match="malformed"):
        run([snapshot("akshare", "BK0003", "Bad Code", ["ABC"] )])


def test_rejects_bad_dates_duplicate_snapshots_and_bad_registry() -> None:
    with pytest.raises(ValueError, match="trade date"):
        run([snapshot("akshare", "BK0001", "Concept", [], trade_date="bad")])
    duplicate = snapshot("akshare", "BK0001", "Concept", [])
    with pytest.raises(ValueError, match="duplicate"):
        run([duplicate, duplicate])
    with pytest.raises(ValueError, match="registry"):
        run([], {"next_id": True, "signature_to_id": {}})
    with pytest.raises(ValueError, match="trade date"):
        run([snapshot("akshare", "BK0002", "Impossible", [], trade_date="2026-02-30")])
    with pytest.raises(TypeError, match="snapshots"):
        derive_concept_alias_asset("20261230", None, [], {"next_id": 1, "signature_to_id": {}})
    with pytest.raises(ValueError, match="signature"):
        run([], {"next_id": 1, "signature_to_id": {"malformed": "C1"}})


def test_empty_input_is_pure_and_deterministic() -> None:
    expected = {"groups": [], "candidates": [], "registry_state": {"next_id": 1, "signature_to_id": {}}}
    first = run([])
    second = run([])
    assert {key: first[key] for key in expected} == expected
    assert first == second
    assert first["input_receipt"]["snapshot_count"] == 0
    assert len(first["input_receipt"]["sha256"]) == 64
    no_shsz = run([snapshot("akshare", "BK0001", "Empty", ["430001", "900901"])])
    assert {key: no_shsz[key] for key in expected} == expected
    assert no_shsz["input_receipt"]["snapshot_count"] == 1


def test_rejects_malformed_snapshot_range_and_conflicting_registry_ids() -> None:
    with pytest.raises(ValueError, match="snapshot dates"):
        run([snapshot("akshare", "BK0001", "Concept", ["000001"], start_date="not-a-date")])
    with pytest.raises(ValueError, match="conflicting IDs"):
        run([], {"next_id": 3, "signature_to_id": {"akshare|em|BK0001": "C1", "tushare|em|BK0002": "C1"}})


def test_manual_decisions_are_validated_and_rejections_override_auto_match() -> None:
    rows = [
        snapshot("akshare", "BK0001", "Alpha", ["000001", "600000"]),
        snapshot("tushare", "BK0002", "Alpha", ["000001", "600000"]),
    ]
    rejection = {
        "provider": "akshare",
        "board_type": "em",
        "board_code": "BK0001",
        "concept_id": "",
        "canonical_name": "",
        "decision": "rejected",
    }
    result = derive_concept_alias_asset("20261230", rows, [rejection], {"next_id": 1, "signature_to_id": {}})
    assert len(result["groups"]) == 2
    assert result["candidates"][0]["status"] == "rejected"
    with pytest.raises(ValueError, match="concept ID"):
        derive_concept_alias_asset(
            "20261230",
            rows,
            [{**rejection, "decision": "confirmed", "concept_id": "bad", "canonical_name": "Alpha"}],
            {"next_id": 1, "signature_to_id": {}},
        )
    with pytest.raises(ValueError, match="duplicate"):
        derive_concept_alias_asset("20261230", rows, [rejection, rejection], {"next_id": 1, "signature_to_id": {}})
    with pytest.raises(ValueError, match="must not assign"):
        derive_concept_alias_asset(
            "20261230",
            rows,
            [{**rejection, "concept_id": "C8"}],
            {"next_id": 1, "signature_to_id": {}},
        )
    with pytest.raises(TypeError, match="member codes"):
        run([snapshot("akshare", "BK0003", "Malformed", ["000001", 1])])
    with pytest.raises(ValueError, match="registry separator"):
        run([snapshot("akshare", "BK|0004", "Malformed identity", ["000001"])])
    with pytest.raises(ValueError, match="registry separator"):
        run([snapshot("akshare", "BK\v0004", "Malformed identity", ["000001"])])


def test_manual_group_order_does_not_change_derived_ids() -> None:
    rows = [
        snapshot("akshare", "BK0001", "Alpha", ["000001"]),
        snapshot("akshare", "BK0002", "Beta", ["600000"]),
    ]
    decisions = [
        {"provider": "akshare", "board_type": "em", "board_code": "BK0001", "concept_id": "C8", "canonical_name": "Alpha", "decision": "confirmed"},
        {"provider": "akshare", "board_type": "em", "board_code": "BK0002", "concept_id": "C9", "canonical_name": "Beta", "decision": "confirmed"},
    ]
    state = {"next_id": 10, "signature_to_id": {}}
    first = derive_concept_alias_asset("20261230", rows, decisions, state)
    second = derive_concept_alias_asset("20261230", rows, list(reversed(decisions)), state)
    assert first == second


def test_manual_ids_are_reserved_before_automatic_allocation() -> None:
    rows = [
        snapshot("akshare", "BK0001", "Manual", ["000001"]),
        snapshot("akshare", "BK0002", "Automatic", ["600000"]),
    ]
    result = derive_concept_alias_asset(
        "20261230",
        rows,
        [
            {
                "provider": "akshare",
                "board_type": "em",
                "board_code": "BK0001",
                "concept_id": "C1",
                "canonical_name": "Manual",
                "decision": "confirmed",
            }
        ],
        {"next_id": 1, "signature_to_id": {}},
    )
    ids = {group["canonical_name"]: group["concept_id"] for group in result["groups"]}
    assert ids == {"Automatic": "C2", "Manual": "C1"}


def test_manual_rejection_blocks_transitive_auto_grouping() -> None:
    rows = [
        snapshot("akshare", "BK0001", "Alpha", ["000001", "600000"]),
        snapshot("crawler_provider", "BK0002", "Alpha", ["000001", "600000"]),
        snapshot("tushare", "BK0003", "Alpha", ["000001", "600000"]),
    ]
    result = derive_concept_alias_asset(
        "20261230",
        rows,
        [
            {
                "provider": "akshare",
                "board_type": "em",
                "board_code": "BK0001",
                "concept_id": "",
                "canonical_name": "",
                "decision": "rejected",
            }
        ],
        {"next_id": 1, "signature_to_id": {}},
    )
    assert len(result["groups"]) == 2
    assert any(item["status"] == "rejected" for item in result["candidates"])
    assert any(item["status"] == "confirmed" for item in result["candidates"])


def test_manual_decision_identity_rejects_registry_separators() -> None:
    with pytest.raises(ValueError, match="registry separator"):
        derive_concept_alias_asset(
            "20261230",
            [],
            [{"provider": "bad\nprovider", "board_type": "em", "board_code": "BK0001", "concept_id": "", "canonical_name": "", "decision": "rejected"}],
            {"next_id": 1, "signature_to_id": {}},
        )

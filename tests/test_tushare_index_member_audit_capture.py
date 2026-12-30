from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from platform_models.migration_contracts import (
    IndexMemberAuditData,
    IndexMembersAuditRequest,
    MigrationPage,
    MigrationRecord,
)
from platform_models.provider_contracts import canonical_json_sha256
from quotemux.config_runtime.models import SourceInstanceConfig
from quotemux.source_packages.instance_context import use_source_instance
from quotemux_packages.tushare import index_members_contract
from quotemux_packages.tushare.index_members_contract import (
    AUDIT_CAPTURE_CAPABILITY_ID,
    IndexMembersAuditCapture,
)
from quotemux_packages.tushare.migration_errors import TushareMigrationError
from quotemux_packages.tushare.source import capture_index_members_audit


INDEX_CODE = "000985"
TRADE_DATE = "2026-12-29"
INSTANCE = SourceInstanceConfig(
    "tushare-audit-1", "tushare", "Tushare audit", True, 1, None, {}, {}, ()
)


def _page(code: str, cursor: str, next_cursor: str) -> MigrationPage[IndexMemberAuditData]:
    suffix = "SZ" if code.startswith(("000", "001", "002", "003", "300", "301", "302")) else "SH"
    raw = {
        "index_code": INDEX_CODE,
        "con_code": f"{code}.{suffix}",
        "trade_date": TRADE_DATE.replace("-", ""),
        "weight": "12.5",
    }
    record = MigrationRecord[IndexMemberAuditData](
        source_event_id=f"{INDEX_CODE}:{TRADE_DATE}:{code}",
        raw_hash=canonical_json_sha256(raw),
        raw_projection=raw,
        data=IndexMemberAuditData(
            index_code=INDEX_CODE,
            code=code,
            as_of_date=TRADE_DATE,
            weight="12.5",
            weight_unit="percent",
        ),
    )
    return MigrationPage[IndexMemberAuditData](
        capability_id="indexes.members",
        data_version="quotemux.indexes.members.v2",
        provider="tushare",
        source="tushare_index_weight",
        source_version="tushare.index_weight.v1",
        fetched_at="2026-12-30T00:00:00Z",
        confirmed_empty=False,
        next_cursor=next_cursor,
        records=[record],
    )


def test_manifest_declares_explicit_historical_capture_handler() -> None:
    manifest_path = Path(__file__).resolve().parents[1] / "packages/tushare/quotemux_package.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    capability = next(
        item for item in manifest["capabilities"]
        if item["capability_id"] == AUDIT_CAPTURE_CAPABILITY_ID
    )

    assert capability["handler_name"] == "capture_index_members_audit"
    assert capability["default_priority"] is None
    assert manifest["handler_targets"][capability["handler_name"]] == (
        "quotemux_packages.tushare.source:capture_index_members_audit"
    )
    declared_by = []
    for candidate in (manifest_path.parents[2] / "packages").glob("*/quotemux_package.json"):
        candidate_manifest = json.loads(candidate.read_text(encoding="utf-8"))
        if any(
            item.get("capability_id") == AUDIT_CAPTURE_CAPABILITY_ID
            for item in candidate_manifest.get("capabilities", ())
        ):
            declared_by.append(candidate_manifest["package_id"])
    assert declared_by == ["tushare"]


def test_handler_captures_and_binds_all_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    pages = iter((_page("600000", "", "next"), _page("000001", "next", "")))
    seen: list[IndexMembersAuditRequest] = []

    def query(request: IndexMembersAuditRequest) -> MigrationPage[IndexMemberAuditData]:
        seen.append(request)
        return next(pages)

    monkeypatch.setattr(index_members_contract, "query_index_members", query)
    with use_source_instance(INSTANCE):
        result = IndexMembersAuditCapture.model_validate(
            capture_index_members_audit(INDEX_CODE, TRADE_DATE)
        )

    assert len(seen) == 2
    assert [request.cursor for request in seen] == ["", "next"]
    assert all(request.index_code == INDEX_CODE for request in seen)
    assert all(request.provider_instance_id == INSTANCE.instance_id for request in seen)
    assert result.capability_id == AUDIT_CAPTURE_CAPABILITY_ID
    assert result.provider_instance_id == INSTANCE.instance_id
    assert result.record_count == 2
    assert result.page_count == 2
    assert [record.data.code for page in result.pages for record in page.records] == [
        "600000", "000001",
    ]


def test_capture_rejects_unbound_or_disabled_instance_without_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def query(_request: IndexMembersAuditRequest):
        nonlocal calls
        calls += 1
        raise AssertionError("query must not be called")

    monkeypatch.setattr(index_members_contract, "query_index_members", query)
    with pytest.raises(TushareMigrationError, match="instance context"):
        capture_index_members_audit(INDEX_CODE, TRADE_DATE)

    disabled = replace(INSTANCE, enabled=False)
    with use_source_instance(disabled):
        with pytest.raises(TushareMigrationError, match="instance context"):
            capture_index_members_audit(INDEX_CODE, TRADE_DATE)
    assert calls == 0


def test_envelope_rejects_receipt_tampering_and_incomplete_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(index_members_contract, "query_index_members", lambda _request: _page("600000", "", ""))
    with use_source_instance(INSTANCE):
        result = capture_index_members_audit(INDEX_CODE, TRADE_DATE)

    tampered = dict(result)
    tampered["receipt_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="receipt hash"):
        IndexMembersAuditCapture.model_validate(tampered)

    incomplete = dict(result)
    incomplete["pages"] = [dict(result["pages"][0], next_cursor="missing-page")]
    with pytest.raises(ValidationError):
        IndexMembersAuditCapture.model_validate(incomplete)


def test_capture_rejects_wrong_date_and_duplicate_member_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wrong_date = _page("600000", "", "")
    wrong_date = wrong_date.model_copy(update={
        "records": [wrong_date.records[0].model_copy(update={
            "data": wrong_date.records[0].data.model_copy(update={"as_of_date": "2026-12-28"})
        })]
    })
    monkeypatch.setattr(index_members_contract, "query_index_members", lambda _request: wrong_date)
    with use_source_instance(INSTANCE):
        with pytest.raises(TushareMigrationError, match="身份、日期"):
            capture_index_members_audit(INDEX_CODE, TRADE_DATE)

    duplicate_page = _page("600000", "", "again")
    monkeypatch.setattr(
        index_members_contract,
        "query_index_members",
        lambda _request: duplicate_page,
    )
    with use_source_instance(INSTANCE):
        with pytest.raises(TushareMigrationError, match="记录"):
            capture_index_members_audit(INDEX_CODE, TRADE_DATE)


@pytest.mark.parametrize("tamper", ["event_id", "raw_code", "raw_weight"])
def test_envelope_rejects_cross_field_evidence_mismatch_with_valid_hashes(
    monkeypatch: pytest.MonkeyPatch, tamper: str
) -> None:
    monkeypatch.setattr(index_members_contract, "query_index_members", lambda _request: _page("600000", "", ""))
    with use_source_instance(INSTANCE):
        result = capture_index_members_audit(INDEX_CODE, TRADE_DATE)

    envelope = dict(result)
    page = dict(envelope["pages"][0])
    record = dict(page["records"][0])
    raw = dict(record["raw_projection"])
    if tamper == "event_id":
        record["source_event_id"] = f"{INDEX_CODE}:{TRADE_DATE}:600001"
    elif tamper == "raw_code":
        raw["con_code"] = "600001.SH"
        record["raw_hash"] = canonical_json_sha256(raw)
        record["raw_projection"] = raw
    else:
        raw["weight"] = "13.5"
        record["raw_hash"] = canonical_json_sha256(raw)
        record["raw_projection"] = raw
    page["records"] = [record]
    envelope["pages"] = [page]
    unsigned = {key: value for key, value in envelope.items() if key != "receipt_sha256"}
    envelope["receipt_sha256"] = canonical_json_sha256(unsigned)

    with pytest.raises(ValidationError):
        IndexMembersAuditCapture.model_validate(envelope)


@pytest.mark.parametrize("index_code,trade_date", [("985", TRADE_DATE), (INDEX_CODE, "2026/12/29")])
def test_capture_rejects_invalid_scope_before_query(
    monkeypatch: pytest.MonkeyPatch, index_code: str, trade_date: str
) -> None:
    monkeypatch.setattr(
        index_members_contract,
        "query_index_members",
        lambda _request: pytest.fail("invalid scope reached provider contract"),
    )
    with use_source_instance(INSTANCE):
        with pytest.raises(TushareMigrationError):
            capture_index_members_audit(index_code, trade_date)

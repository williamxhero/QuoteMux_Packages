from __future__ import annotations

import base64
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
import math
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from platform_models.migration_contracts import (
    IndexMemberAuditData,
    IndexMembersAuditRequest,
    MigrationPage,
    MigrationRecord,
)
from platform_models.provider_contracts import canonical_json_sha256
from quotemux_packages.tushare.migration_errors import TushareMigrationError

from .._stock_scope import member_index_code
from .helpers import constituent_code


SOURCE = "tushare_index_weight"
AUDIT_CAPTURE_CAPABILITY_ID = "indexes.members.audit_capture"
AUDIT_CAPTURE_DATA_VERSION = "quotemux.indexes.members.audit_capture.v1"
AUDIT_CAPTURE_SOURCE_VERSION = "tushare.index_weight.v1"
PAGE_SIZE = 500
MAX_CAPTURE_PAGES = 200
MAX_RECORDS = 100_000
REQUIRED_COLUMNS = {"index_code", "con_code", "trade_date", "weight"}


class IndexMembersAuditCapture(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    capability_id: Literal["indexes.members.audit_capture"]
    provider: Literal["tushare"]
    provider_instance_id: str = Field(min_length=1)
    index_code: str = Field(min_length=6, max_length=6)
    trade_date: str
    data_version: Literal["quotemux.indexes.members.audit_capture.v1"]
    source_version: Literal["tushare.index_weight.v1"]
    pages: tuple[MigrationPage[IndexMemberAuditData], ...]
    page_count: int = Field(ge=1, le=MAX_CAPTURE_PAGES)
    record_count: int = Field(ge=0, le=MAX_RECORDS)
    receipt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("index_code")
    @classmethod
    def _validate_index_code(cls, value: str) -> str:
        if not value.isdigit():
            raise ValueError("index_code 必须为六位数字")
        return value

    @model_validator(mode="after")
    def _validate_snapshot(self) -> IndexMembersAuditCapture:
        try:
            date.fromisoformat(self.trade_date)
        except ValueError as exc:
            raise ValueError("trade_date 必须是 YYYY-MM-DD") from exc
        if self.page_count != len(self.pages):
            raise ValueError("page_count 与审计页数量不匹配")
        records = [record for page in self.pages for record in page.records]
        if self.record_count != len(records):
            raise ValueError("record_count 与审计记录数量不匹配")
        if len({record.source_event_id for record in records}) != len(records):
            raise ValueError("审计快照含重复成员事件")
        cursor = ""
        for page_number, page in enumerate(self.pages):
            if (
                page.capability_id != "indexes.members"
                or page.data_version != "quotemux.indexes.members.v2"
                or page.provider != self.provider
                or page.source != SOURCE
                or page.source_version != self.source_version
            ):
                raise ValueError("审计页来源或版本与 capture 不匹配")
            if page.confirmed_empty:
                if len(self.pages) != 1 or page.records or page.next_cursor:
                    raise ValueError("空审计页与其他页面矛盾")
            elif not page.records:
                raise ValueError("非空审计快照包含未确认空结果页")
            for record in page.records:
                raw_index = member_index_code(str(record.raw_projection.get("index_code", "")))
                raw_code = constituent_code(pd.Series(record.raw_projection))
                raw_date = _date_text(record.raw_projection.get("trade_date", ""))
                try:
                    raw_weight = Decimal(str(record.raw_projection.get("weight", "")))
                except (InvalidOperation, ValueError) as exc:
                    raise ValueError("审计成员原始 weight 非法") from exc
                if (
                    record.data.index_code != self.index_code
                    or record.data.as_of_date != self.trade_date
                    or raw_index != record.data.index_code
                    or raw_code != record.data.code
                    or raw_date != record.data.as_of_date
                    or not raw_weight.is_finite()
                    or raw_weight != record.data.weight
                    or record.source_event_id
                    != f"{record.data.index_code}:{record.data.as_of_date}:{record.data.code}"
                    or canonical_json_sha256(record.raw_projection) != record.raw_hash
                ):
                    raise ValueError("审计成员身份、日期或原始摘要不匹配")
            if page.next_cursor and page_number == len(self.pages) - 1:
                raise ValueError("审计页链未完成")
            if not page.next_cursor and page_number < len(self.pages) - 1:
                raise ValueError("审计页链提前结束")
            cursor = page.next_cursor
        if not cursor and not self.pages:
            raise ValueError("审计快照缺少页面")
        expected_receipt = canonical_json_sha256({
            "capability_id": self.capability_id,
            "provider": self.provider,
            "provider_instance_id": self.provider_instance_id,
            "index_code": self.index_code,
            "trade_date": self.trade_date,
            "data_version": self.data_version,
            "source_version": self.source_version,
            "pages": [page.model_dump(mode="json") for page in self.pages],
            "page_count": self.page_count,
            "record_count": self.record_count,
        })
        if expected_receipt != self.receipt_sha256:
            raise ValueError("审计快照 receipt hash 不匹配")
        return self


def query_index_members(
    request: IndexMembersAuditRequest,
) -> MigrationPage[IndexMemberAuditData]:
    # Lazy import prevents a parallel Provider implementation and keeps the existing
    # Tushare client/config seam authoritative.
    from quotemux_packages.tushare.rate_limit import call_tushare_api
    from quotemux_packages.tushare.source import _tushare_index_code, get_ts_pro

    if not member_index_code(request.index_code):
        raise TushareMigrationError("contract_error", "该指数不提供沪深 A 股成分审核")
    pro = get_ts_pro()
    if pro is None:
        raise TushareMigrationError(
            "permission_error", "Tushare token 未配置或 SDK 不可用"
        )
    try:
        frame = call_tushare_api(
            "index_weight",
            pro.index_weight,
            index_code=_tushare_index_code(member_index_code(request.index_code)),
            start_date=request.range_start.replace("-", ""),
            end_date=request.range_end.replace("-", ""),
        )
    except TimeoutError as exc:
        raise TushareMigrationError(
            "timeout_error", "Tushare index_weight 超时"
        ) from exc
    except TushareMigrationError:
        raise
    except Exception as exc:
        text = str(exc).lower()
        if any(token in text for token in ("权限", "permission", "积分", "token")):
            kind = "permission_error"
        elif any(token in text for token in ("频率", "rate limit", "too many")):
            kind = "rate_limit_error"
        else:
            kind = "request_error"
        raise TushareMigrationError(kind, f"Tushare index_weight 失败: {exc}") from exc
    if frame is None:
        raise TushareMigrationError("schema_error", "index_weight 返回 None")
    if not isinstance(frame, pd.DataFrame):
        raise TushareMigrationError("schema_error", "index_weight 必须返回 DataFrame")
    if frame.empty:
        return _page(request, [], "", True)
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise TushareMigrationError(
            "schema_error", f"index_weight 缺少字段: {','.join(sorted(missing))}"
        )

    records = [_record(request, row) for _, row in frame.iterrows()]
    if request.query_mode == "current":
        records = [
            record for record in records if record.data.as_of_date == request.as_of_date
        ]
    records.sort(key=lambda record: (record.data.as_of_date, record.data.code))
    if len(records) > MAX_RECORDS:
        raise TushareMigrationError("contract_error", "index_weight 超过最大记录数")
    event_ids = [record.source_event_id for record in records]
    if len(event_ids) != len(set(event_ids)):
        raise TushareMigrationError("contract_error", "index_weight 事件身份重复")
    if records == []:
        return _page(request, [], "", True)

    page_number = _cursor_page(request)
    offset = (page_number - 1) * PAGE_SIZE
    if offset >= len(records):
        raise TushareMigrationError("contract_error", "index_weight cursor 越界")
    selected = records[offset : offset + PAGE_SIZE]
    has_more = offset + PAGE_SIZE < len(records)
    next_cursor = _encode_cursor(request, page_number + 1) if has_more else ""
    return _page(request, selected, next_cursor, False)


def _record(
    request: IndexMembersAuditRequest, row: pd.Series
) -> MigrationRecord[IndexMemberAuditData]:
    raw_projection = {
        str(key): _canonical_value(value) for key, value in row.to_dict().items()
    }
    actual_index = member_index_code(row["index_code"])
    requested_index = member_index_code(request.index_code)
    if actual_index != requested_index:
        raise TushareMigrationError("contract_error", "index_code 与请求不匹配")
    # This contract signs a complete observation. A mixed response cannot be returned as a smaller signed page.
    code = constituent_code(row)
    if code == "":
        raise TushareMigrationError("parse_error", "con_code 无法确认沪深普通 A 股身份")
    as_of_date = _date_text(row["trade_date"])
    if not request.range_start <= as_of_date <= request.range_end:
        raise TushareMigrationError("contract_error", "trade_date 超出请求范围")
    try:
        weight = Decimal(str(row["weight"]))
    except (InvalidOperation, ValueError) as exc:
        raise TushareMigrationError("parse_error", "weight 不是 Decimal") from exc
    if not weight.is_finite():
        raise TushareMigrationError("parse_error", "weight 必须为有限 Decimal")
    try:
        data = IndexMemberAuditData(
            index_code=request.index_code,
            code=code,
            as_of_date=as_of_date,
            weight=weight,
            weight_unit="percent",
        )
    except Exception as exc:
        raise TushareMigrationError("parse_error", f"weight 精度非法: {exc}") from exc
    return MigrationRecord[IndexMemberAuditData](
        source_event_id=f"{request.index_code}:{as_of_date}:{code}",
        raw_hash=canonical_json_sha256(raw_projection),
        raw_projection=raw_projection,
        data=data,
    )


def _date_text(value: object) -> str:
    text = str(value).strip().replace(".0", "")
    try:
        return datetime.strptime(text, "%Y%m%d").date().isoformat()
    except ValueError as exc:
        raise TushareMigrationError(
            "parse_error", "trade_date 必须是 YYYYMMDD"
        ) from exc


def _canonical_value(value: object) -> object:
    if value is None or value is pd.NA:
        return ""
    if isinstance(value, float):
        return "" if math.isnan(value) else str(value)
    if hasattr(value, "item"):
        value = value.item()
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def _page(
    request: IndexMembersAuditRequest,
    records: list[MigrationRecord[IndexMemberAuditData]],
    next_cursor: str,
    confirmed_empty: bool,
) -> MigrationPage[IndexMemberAuditData]:
    return MigrationPage[IndexMemberAuditData](
        capability_id=request.capability_id,
        data_version=request.data_version,
        provider=request.provider,
        source=SOURCE,
        source_version=request.source_version,
        fetched_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        confirmed_empty=confirmed_empty,
        next_cursor=next_cursor,
        records=records,
    )


def _request_identity(request: IndexMembersAuditRequest) -> str:
    payload = request.model_dump(mode="json", exclude={"cursor"})
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return sha256(text.encode("utf-8")).hexdigest()


def _encode_cursor(request: IndexMembersAuditRequest, page: int) -> str:
    payload = {"request": _request_identity(request), "page": page}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _cursor_page(request: IndexMembersAuditRequest) -> int:
    if request.cursor == "":
        return 1
    try:
        padding = "=" * (-len(request.cursor) % 4)
        payload = json.loads(
            base64.urlsafe_b64decode(request.cursor + padding).decode("utf-8")
        )
        page = payload["page"]
        identity = payload["request"]
    except Exception as exc:
        raise TushareMigrationError(
            "contract_error", "index_weight cursor 非法"
        ) from exc
    if isinstance(page, bool) or not isinstance(page, int) or page < 2:
        raise TushareMigrationError("contract_error", "index_weight cursor 页码非法")
    if identity != _request_identity(request):
        raise TushareMigrationError(
            "contract_error", "index_weight cursor 与请求不匹配"
        )
    return page

"""Read the BSE's fixed 2025 switch cohort from its published code table."""

from datetime import date
from dataclasses import dataclass, field
from html.parser import HTMLParser
import re
from time import monotonic

from platform_models import BSECodeMappingItem
from quotemux.infra.common import normalize_stock_code
from quotemux.infra.provider_runtime.core import call_provider_api

from .contracts import PROVIDER, ExchangeCaptureError, HttpRequest, canonical_sha256
from .http import get_response


_HOST = "www.bseinfo.net"
_TABLE_URL = f"https://{_HOST}/service/code_mapping.html"
_COLUMNS = ("序号", "证券简称", "上市日期", "旧代码", "新代码")
_LISTING_DATE_FOOTNOTE = "原精选层的挂牌日期"
# BSE notices 2025-13, 2025-19 and 2025-46 identify the six pilot
# securities and the dates of the two fixed cohorts. The table's date
# column records listing or selected-tier admission, not the code switch.
_PILOT = {
    ("833819", "920819"), ("830799", "920799"), ("831445", "920445"),
    ("430489", "920489"), ("839167", "920167"), ("834682", "920682"),
}
_PILOT_DATE = date(2025, 5, 6)
_REMAINING_DATE = date(2025, 10, 9)
_COHORT_SIZE = 248
_COHORT_SHA256 = "6cc76d39d8e8a8be1357a6714653bf94489bfdd621cbce0d7dcee70549076bad"


@dataclass
class _Table:
    rows: list[tuple[str, ...]] = field(default_factory=list)
    row: list[str] | None = None
    cell: list[str] | None = None
    cell_tag: str = ""
    full_width_cells: int = 0
    malformed: bool = False


class _Tables(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tables: list[_Table] = []
        self._open_tables: list[_Table] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "table":
            if self._open_tables:
                self._open_tables[-1].malformed = True
            self._open_tables.append(_Table())
            return
        if not self._open_tables:
            return
        table = self._open_tables[-1]
        if tag == "tr":
            table.malformed |= table.row is not None or table.cell is not None
            table.row = []
            table.full_width_cells = 0
        elif tag in {"td", "th"}:
            table.malformed |= table.row is None or table.cell is not None
            spans = [(name, value) for name, value in attrs if name in {"colspan", "rowspan"}]
            table.malformed |= len({name for name, _ in spans}) != len(spans)
            for name, value in spans:
                if name == "colspan" and value == str(len(_COLUMNS)):
                    table.full_width_cells += 1
                elif value != "1":
                    table.malformed = True
            table.cell = []
            table.cell_tag = tag

    def handle_data(self, data: str) -> None:
        if self._open_tables and self._open_tables[-1].cell is not None:
            self._open_tables[-1].cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        if not self._open_tables:
            return
        table = self._open_tables[-1]
        if tag in {"td", "th"}:
            if table.row is None or table.cell is None or tag != table.cell_tag:
                table.malformed = True
                return
            table.row.append("".join(table.cell).strip())
            table.cell = None
        elif tag == "tr":
            if table.row is None or table.cell is not None:
                table.malformed = True
                return
            if table.full_width_cells:
                table.malformed |= (
                    table.full_width_cells != 1 or len(table.row) != 1
                    or _LISTING_DATE_FOOTNOTE not in table.row[0]
                )
            table.rows.append(tuple(table.row))
            table.row = None
        elif tag == "table":
            table.malformed |= table.row is not None or table.cell is not None
            self.tables.append(self._open_tables.pop())


def _parse_mappings(data: bytes) -> list[BSECodeMappingItem]:
    parser = _Tables()
    try:
        parser.feed(data.decode("utf-8-sig"))
        parser.close()
    except UnicodeError as error:
        raise ExchangeCaptureError("schema_error", "BSE code mapping page is not UTF-8") from error
    matching_tables = [table for table in parser.tables if table.rows and table.rows[0] == _COLUMNS]
    if len(matching_tables) != 1 or matching_tables[0].malformed:
        raise ExchangeCaptureError("schema_error", "BSE code mapping table is missing, ambiguous or malformed")
    table = matching_tables[0]
    rows = table.rows[1:]
    if rows and len(rows[-1]) == 1 and _LISTING_DATE_FOOTNOTE in rows[-1][0]:
        rows = rows[:-1]
    pairs: list[tuple[str, str]] = []
    items: list[BSECodeMappingItem] = []
    for ordinal, row in enumerate(rows, 1):
        if len(row) != 5 or row[0] != str(ordinal) or not row[1]:
            raise ExchangeCaptureError("schema_error", "unexpected BSE code mapping row")
        _, _, listing_date, old, new = row
        if re.fullmatch(r"[0-9]{4}/[0-9]{1,2}/[0-9]{1,2}", listing_date) is None:
            raise ExchangeCaptureError("schema_error", "invalid BSE code mapping listing date")
        try:
            listed = date(*map(int, listing_date.split("/")))
        except ValueError as error:
            raise ExchangeCaptureError("schema_error", "invalid BSE code mapping listing date") from error
        effective_date = _PILOT_DATE if (old, new) in _PILOT else _REMAINING_DATE
        if (
            not re.fullmatch(r"(?:4|8)[0-9]{5}", old) or not re.fullmatch(r"920[0-9]{3}", new)
            or listed >= effective_date
        ):
            raise ExchangeCaptureError("schema_error", "invalid BSE mapping code or listing date")
        pairs.append((old, new))
        items.append(BSECodeMappingItem(
            old_code=old, new_code=new, effective_date=effective_date.isoformat(), status="active",
        ))
    if len(pairs) != _COHORT_SIZE or canonical_sha256(sorted(pairs)) != _COHORT_SHA256:
        raise ExchangeCaptureError("coverage_error", "BSE mapping table differs from the complete 2025 switch cohort")
    return items


def _fetch_mappings() -> list[BSECodeMappingItem]:
    request = HttpRequest(
        _TABLE_URL,
        (),
        (("Accept", "text/html"), ("Accept-Encoding", "identity"), ("User-Agent", "QuoteMux/exchange_official")),
    )
    response = get_response(
        request, connect_timeout=5, request_timeout=15, max_bytes=2 * 1024 * 1024,
        deadline_monotonic=monotonic() + 15, allowed_hosts=frozenset({_HOST}),
    )
    if response.status != 200:
        raise ExchangeCaptureError("transport_error", f"BSE code mapping returned HTTP {response.status}")
    return _parse_mappings(response.body)


def get_bse_code_mappings(old_code: str, new_code: str, status: str) -> list[BSECodeMappingItem]:
    if status and status != "active":
        return []
    old = normalize_stock_code(old_code) if old_code else ""
    new = normalize_stock_code(new_code) if new_code else ""
    items = call_provider_api(PROVIDER, "get_bse_code_mappings", _fetch_mappings)
    return [
        item for item in items
        if (not old or item.old_code == old) and (not new or item.new_code == new)
    ]

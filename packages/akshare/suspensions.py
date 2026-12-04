"""Read Eastmoney's dated suspension rows with their original session times."""

from datetime import date

import requests

from quotemux.infra.provider_runtime.core import call_provider_api


ENDPOINT = "https://datacenter-web.eastmoney.com/api/data/v1/get"


def _read_page(params: dict[str, str]) -> dict:
    response = requests.get(ENDPOINT, params=params, timeout=20)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or payload.get("success") is not True:
        raise RuntimeError("Eastmoney suspension report did not return success")
    result = payload.get("result")
    if not isinstance(result, dict):
        raise RuntimeError("Eastmoney suspension report is missing its pagination")
    return result


def get_stock_suspension_records(trade_date: str) -> list[dict]:
    """Return the provider's observations without dropping intraday timestamps."""
    day = date.fromisoformat(trade_date).isoformat()
    params = {
        "sortColumns": "SUSPEND_START_TIME,SECUCODE",
        "sortTypes": "-1,1",
        "pageSize": "500",
        "pageNumber": "1",
        "reportName": "RPT_CUSTOM_SUSPEND_DATA_INTERFACE",
        "columns": "ALL",
        "source": "WEB",
        "client": "WEB",
        "filter": f"""(MARKET="全部")(DATETIME='{day}')""",
    }
    result = call_provider_api("akshare", "stock_tfp_em", _read_page, params)
    pages, count = result.get("pages"), result.get("count")
    if type(count) is not int or count < 0 or type(pages) is not int:
        raise RuntimeError("Eastmoney suspension report pagination is invalid")
    if count == 0 and pages in (0, 1) and result.get("data") == []:
        return []
    if pages != (count + 499) // 500:
        raise RuntimeError("Eastmoney suspension report page count disagrees with its row count")
    rows: list[dict] = []
    identities: set[tuple[str, str]] = set()
    for page in range(1, pages + 1):
        if page > 1:
            page_params = params | {"pageNumber": str(page)}
            result = call_provider_api("akshare", "stock_tfp_em", _read_page, page_params)
        if (result.get("pages"), result.get("count")) != (pages, count):
            raise RuntimeError("Eastmoney suspension report changed during pagination")
        page_rows = result.get("data")
        expected = min(500, count - len(rows))
        if not isinstance(page_rows, list) or len(page_rows) != expected:
            raise RuntimeError(f"Eastmoney suspension report has an incomplete page: {page}")
        for row in page_rows:
            if not isinstance(row, dict):
                raise RuntimeError(f"Eastmoney suspension report contains an invalid row: {page}")
            code, start = row.get("SECUCODE"), row.get("SUSPEND_START_TIME")
            if not isinstance(code, str) or not code or not isinstance(start, str) or not start:
                raise RuntimeError(f"Eastmoney suspension report row has no session identity: {page}")
            identity = (code, start)
            if identity in identities:
                raise RuntimeError(f"Eastmoney suspension report duplicated a session identity: {code} {start}")
            identities.add(identity)
            rows.append(row)
    return rows

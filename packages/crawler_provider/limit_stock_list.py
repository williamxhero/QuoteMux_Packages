# -*- coding: utf-8 -*-
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
import os
import re
from pathlib import Path
from typing import Literal, TypedDict
from urllib.parse import parse_qsl, urlsplit

from playwright.sync_api import Browser, Page, TimeoutError as PlaywrightTimeoutError, sync_playwright

from .scope import is_in_scope_a_share


class LimitStock(TypedDict):
    code: str
    name: str


class LimitStockListResult(TypedDict):
    limit_up: list[LimitStock]
    limit_down: list[LimitStock]


LimitStockType = Literal["limit_up", "limit_down"]

LIMIT_UP_URL = "https://quote.eastmoney.com/ztb/detail"
LIMIT_DOWN_URL = "https://quote.eastmoney.com/ztb/detail#type=dtgc"
EVIDENCE_ROOT_ENV = "CRAWLER_PROVIDER_EVIDENCE_ROOT"
PARSE_RULE = {
    "initial_wait": "domcontentloaded",
    "table_ready_selector": "table tbody tr",
    "load_more_selector": "table tfoot",
    "header_selector": "table thead.originhead th",
    "code_header": "代码",
    "name_header": "名称",
    "row_fields": ["td[index(code_header)]", "td[index(name_header)]"],
    "stock_scope": "ordinary SHSE/SZSE A shares only",
    "load_more_limit": 50,
}


def crawl_limit_stock_list() -> LimitStockListResult:
    """
    爬取东方财富当天涨停股和跌停股列表。
    """
    # ------------------ 1. 预处理：准备浏览器 ------------------
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            # ------------------ 2. 核心执行：分别读取涨停池和跌停池 ------------------
            limit_up = _crawl_one_pool(browser, LIMIT_UP_URL, "limit_up")
            limit_down = _crawl_one_pool(browser, LIMIT_DOWN_URL, "limit_down")
        finally:
            browser.close()

    # ------------------ 3. 后处理：返回强类型候选列表 ------------------
    return {"limit_up": limit_up, "limit_down": limit_down}


def _route_page_resource(route) -> None:
    url = route.request.url
    blocked_keywords = (
        "websitecaptcha",
        "anonflow",
        "bdstatics.eastmoney.com",
        "huaxiang.eastmoney.com",
    )
    if any(keyword in url for keyword in blocked_keywords):
        route.abort()
        return
    route.continue_()


def _crawl_one_pool(browser: Browser, url: str, stock_type: LimitStockType) -> list[LimitStock]:
    page = browser.new_page(viewport={"width": 1365, "height": 900})
    page.route("**/*", _route_page_resource)
    response = None
    try:
        response = page.goto(url, wait_until="domcontentloaded", timeout=60000)
        if response is not None:
            raw_html = response.body().decode("utf-8", errors="replace")
            static_rows = _extract_stock_rows_from_html(raw_html)
            has_pagination_marker = "加载更多" in raw_html or "下一页" in raw_html
            if static_rows is not None and not has_pagination_marker:
                return _filter_stock_rows(static_rows)
        page.wait_for_selector("table tbody tr", timeout=30000)
        _load_all_rows(page, stock_type)
        return _extract_stock_rows(page)
    except Exception as exc:
        evidence_root = os.getenv(EVIDENCE_ROOT_ENV, "").strip()
        if evidence_root:
            try:
                _write_failure_evidence(Path(evidence_root), url, stock_type, page, response, exc)
            except Exception as evidence_exc:
                exc.add_note(f"failed to save crawler HTML evidence: {type(evidence_exc).__name__}: {evidence_exc}")
        raise
    finally:
        page.close()


def _write_failure_evidence(
    evidence_root: Path,
    requested_url: str,
    stock_type: LimitStockType,
    page: Page,
    response,
    error: Exception,
) -> Path:
    evidence_root.mkdir(parents=True, exist_ok=True)
    captured_at = datetime.now(timezone.utc)
    suffix = captured_at.strftime("%Y%m%dT%H%M%S%fZ")
    evidence_dir = evidence_root / f"{suffix}-{stock_type}"
    evidence_dir.mkdir()

    raw_response = response.body() if response is not None else b""
    rendered_html = page.content().encode("utf-8")
    static_rows = _extract_stock_rows_from_html(raw_response.decode("utf-8", errors="replace"))
    response_headers = response.headers if response is not None else {}
    content_type = str(response_headers.get("content-type", ""))
    charset_match = re.search(r"charset\s*=\s*['\"]?([^;\s'\"]+)", content_type, re.IGNORECASE)
    html_charset = re.search(rb"<meta[^>]+charset\s*=\s*['\"]?([^\s'\">]+)", raw_response[:4096], re.IGNORECASE)
    encoding = charset_match.group(1) if charset_match else (html_charset.group(1).decode("ascii", errors="replace") if html_charset else "unknown")
    requested = urlsplit(requested_url)
    final_url = str(getattr(response, "url", "") or getattr(page, "url", "") or "")
    iframe_urls = page.locator("iframe").evaluate_all("frames => frames.map(frame => frame.src)")
    error_text = str(error)
    failure_status = "login_iframe_intercepted" if any("login" in str(value).lower() for value in iframe_urls) and "intercept" in error_text.lower() else "crawl_failed"

    raw_path = evidence_dir / "response.raw.html"
    rendered_path = evidence_dir / "rendered.html"
    manifest_path = evidence_dir / "manifest.json"
    raw_path.write_bytes(raw_response)
    rendered_path.write_bytes(rendered_html)
    manifest = {
        "artifact_type": "crawler_provider_html_failure_evidence",
        "source": "eastmoney_limit_stock_list",
        "stock_type": stock_type,
        "requested_url": requested_url,
        "request_params": dict(parse_qsl(requested.query, keep_blank_values=True)),
        "url_fragment": requested.fragment,
        "http_status": getattr(response, "status", None),
        "final_url": final_url,
        "content_type": content_type,
        "encoding": encoding,
        "raw_response_file": raw_path.name,
        "raw_response_sha256": hashlib.sha256(raw_response).hexdigest(),
        "rendered_html_file": rendered_path.name,
        "rendered_html_sha256": hashlib.sha256(rendered_html).hexdigest(),
        "parse_rule": PARSE_RULE,
        "html_fallback_attempted": True,
        "html_fallback_rows": len(static_rows) if static_rows is not None else 0,
        "iframe_urls": iframe_urls,
        "failure_status": failure_status,
        "error_type": type(error).__name__,
        "error": error_text,
        "captured_at_utc": captured_at.isoformat(),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return evidence_dir


def _load_all_rows(page: Page, stock_type: LimitStockType) -> None:
    max_click_count = 50
    for _ in range(max_click_count):
        foot_text = _get_table_foot_text(page)
        if "无更多数据" in foot_text:
            return
        if "点击加载更多" not in foot_text:
            page.wait_for_timeout(500)
            foot_text = _get_table_foot_text(page)
            if "无更多数据" in foot_text:
                return
            if "点击加载更多" not in foot_text:
                raise RuntimeError(f"东方财富{_type_name(stock_type)}列表缺少加载状态文本")
        before_count = _get_row_count(page)
        page.locator("table tfoot").click(timeout=10000)
        try:
            page.wait_for_function(
                """count => {
                    const rows = document.querySelectorAll("table tbody tr").length;
                    const foot = document.querySelector("table tfoot");
                    const text = foot ? foot.innerText : "";
                    return rows > count || text.includes("无更多数据");
                }""",
                arg=before_count,
                timeout=15000,
            )
        except PlaywrightTimeoutError as exc:
            raise RuntimeError(f"东方财富{_type_name(stock_type)}列表加载更多超时") from exc
    raise RuntimeError(f"东方财富{_type_name(stock_type)}列表加载次数超过上限")


def _extract_stock_rows(page: Page) -> list[LimitStock]:
    header_cells = page.locator("table thead.originhead th").evaluate_all(
        """cells => cells.map(cell => cell.innerText.trim())"""
    )
    code_index = header_cells.index("代码")
    name_index = header_cells.index("名称")
    rows = page.locator("table tbody tr").evaluate_all(
        """(rows, indexes) => rows.map(row => {
            const cells = Array.from(row.querySelectorAll("td")).map(cell => cell.innerText.trim());
            return {code: cells[indexes.codeIndex] || "", name: cells[indexes.nameIndex] || ""};
        })""",
        {"codeIndex": code_index, "nameIndex": name_index},
    )
    return _filter_stock_rows(rows)


def _filter_stock_rows(rows: list[dict[str, object]]) -> list[LimitStock]:
    result: list[LimitStock] = []
    for row in rows:
        code = str(row["code"]).strip()
        name = str(row["name"]).strip()
        if not re.fullmatch(r"\d{6}", code):
            raise RuntimeError(f"东方财富涨跌停列表返回了无效股票代码: {code}")
        if name == "":
            raise RuntimeError(f"东方财富涨跌停列表返回了空股票名称: {code}")
        # 个股采集范围仅包含沪深普通 A 股。B 股、北交所和其他证券
        # 可能出现在同一网页表格中，直接跳过并保留后续 A 股行。
        if not is_in_scope_a_share(code):
            continue
        result.append({"code": code, "name": name})
    return result


class _SimpleTableParser(HTMLParser):
    """Extract table rows from a static HTML response without JavaScript."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._table_depth = 0
        self._row: list[str] | None = None
        self._cell: list[str] | None = None
        self.rows: list[list[str]] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        tag = tag.lower()
        if tag == "table":
            self._table_depth += 1
        elif self._table_depth and tag == "tr":
            self._row = []
        elif self._row is not None and tag in {"th", "td"}:
            self._cell = []

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in {"th", "td"} and self._cell is not None and self._row is not None:
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if self._row:
                self.rows.append(self._row)
            self._row = None
        elif tag == "table" and self._table_depth:
            self._table_depth -= 1


def _extract_stock_rows_from_html(html: str) -> list[dict[str, str]] | None:
    parser = _SimpleTableParser()
    parser.feed(html)
    for header_index, header in enumerate(parser.rows):
        if "代码" not in header or "名称" not in header:
            continue
        code_index = header.index("代码")
        name_index = header.index("名称")
        rows: list[dict[str, str]] = []
        for row in parser.rows[header_index + 1 :]:
            if len(row) <= max(code_index, name_index):
                continue
            rows.append({"code": row[code_index], "name": row[name_index]})
        return rows
    return None


def _get_table_foot_text(page: Page) -> str:
    return page.locator("table tfoot").inner_text(timeout=10000).strip()


def _get_row_count(page: Page) -> int:
    return page.locator("table tbody tr").count()


def _type_name(stock_type: LimitStockType) -> str:
    if stock_type == "limit_up":
        return "涨停股"
    return "跌停股"

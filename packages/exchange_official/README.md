# Explicit exchange lifecycle capture

`capture_stock_authority(("SHSE", "SZSE"), limits=CaptureLimits(),
output_dir=None, transport=None)` returns a native `ExchangeAuthorityCapture`.
The scope must be an already sorted, unique, nonempty tuple of those exchanges;
aliases, BJSE and global requests fail before HTTP or artifact creation. The
existing QuoteMux strict public read/provider boundary guards custom transports
as well as the default direct HTTPS transport.

This package does not register `stocks.catalog`, publish a directory or mutate
authority DB tables. No raw Tushare fields, calendar fresh-through or authority
input IDs are invented. Later v2 authority code must validate this capture and
bind the required completed trading day and its own canonical input ID.

The capture has no cache, retries, source fallback, parallel requests, provider
installation or implicit disk output. Each requested market must complete L/P/D
pagination with stable actual metadata and unique identities. All selected first
pages are read again after the partition scans. This proves a bounded paged
observation, not an atomic source snapshot. Limits bound pages (including
verification), response bytes, connection and request time, and total capture
time. `min_request_interval_seconds` defaults to 1.0 and must be finite in
[1, 10]; it cannot be disabled. Before starting any later request, including
verification, capture waits for the full interval both from the previous
response's high-resolution elapsed sample and between the original UTC receipt
starts. Waiting uses steps of at most 1 s. Clock rollback or insufficient budget
fails the attempt; no tolerance or retry is added.

The default HTTPS transport uses the capture's absolute budget from before
transport entry. DNS, TCP connect and TLS share the connection budget, capped
by the request and total deadlines. Sending and receiving use the remaining
request and total budgets; status/header/chunk/trailer reads check them inside
framing loops. OS DNS runs in a daemon with a bounded caller wait because
`getaddrinfo` does not honor socket timeouts. The worker checks its absolute
cutoff before starting resolution. An already-started lookup may finish after
the caller abandons it, but cannot initiate TCP/HTTPS. A caller-supplied
transport still receives `connect_timeout`, `request_timeout`, `max_bytes` and
`deadline_monotonic` and controls its own in-flight I/O.

A late response fails capture. The default HTTPS path requires complete framing
before handing off a response, including CRLF after each data chunk and a
terminating blank line after the trailers. A late response's receipt and original
body are retained only if framing completed and the body fits the artifact limits.
Capture checks elapsed time after the final UTC sample and, when writing a success
manifest, after serialization and before starting the write. A deadline failure
can still write a failure manifest. These checks do not forcibly interrupt
callbacks, filesystem operations (including fsync), or OS scheduling.

`result.to_payload()` is JSON serializable:

- `format_version=exchange-official-stock-authority-capture-v1`;
  `provider=exchange_official`, `contract_version=exchange-official-lifecycle-v1`.
- `scope={exchanges:[...],security_type:A_SHARE,lifecycle:[L,P,D]}` and actual
  capture observation UTC interval.
- `transport_mode` is `direct_official_https` only for the default transport;
  injected transports are `caller_supplied_transport`, bound into the capture
  hash. Offline fixtures must never be accepted as direct authority evidence.
- Each partition has raw/accepted/rejected accounting and page receipts with
  exact URL/parameters, HTTP headers/status, observation interval, actual page
  metadata, schema/selected-page hashes and original `raw_base64` plus SHA256.
  Verification pages have `purpose=verification` and are not counted twice.
- Items contain `market,code,name,list_status,listed_date,delisted_date,
  listing_board,industry,area,owned_fields,evidence_refs`. Industry/area are
  explicitly unowned/empty. Board is owned only from direct partition/bk evidence.
  Listing suspension P is not daily trading suspension or a termination date.
- Only SZSE P/D general security reports may ledger strict six-digit `20xxxx`
  B shares as `out_of_scope_szse_b_share`, under the official March2026 code rule
  pinned in `contracts.py`. Original row/page hashes and rejection policy/counts
  remain bound. Malformed rows, unknown identities and all duplicate securities
  fail the whole attempt. An L A-share tab containing B shares also fails.
- SSE L's explicit status5 membership must match the direct P set. The final item
  appears once as P with both raw references and a counted L-to-P overlap ledger.
- `capture_sha256` hashes the native payload before that hash field is added.

Only explicit `output_dir=Path(...)` creates a unique private attempt directory.
It contains fsynced original `raw/NNNN.raw` bytes and a success/failure manifest.
The disk manifest replaces inline raw_base64 with relative raw_file references;
reconstruct those bytes to verify the native capture_sha256. Its separate
manifest_sha256 binds the disk manifest before that field is added. A failed
attempt is never represented as a complete capture. `ExchangeCaptureError`
preserves its cause and all obtained page receipts; transport failures before a
response have no invented receipt. Oversized custom responses remain attached
to the failure but are not written beyond the configured artifact byte budget.

`replay_stock_authority(manifest_path, expected_capture_sha256=...)` verifies a
retained direct capture offline. Supply the native hash from the trusted capture
receipt. Replay checks serial request timing, page order and hashes, re-parses
the raw bodies with the capture's validators, and reconstructs the normalized
items and exclusion ledger. A failed or injected-transport capture is ineligible
for this replay. Replay performs no HTTP or database I/O and does not establish a
trading-day cutoff or expand the supported markets.

## 沪深普通股交易日历

专用处理器 `get_official_trading_calendar` 分开读取沪市和深市经独立批准的日历。调用者通过来源包注册表显式选择该处理器。它从工作日规则和对应交易所的年度休市通知生成完整年度的计划日历，再应用有原件支持的全市场开休市调整。个股停牌、盘中临时停市和港股通日历不作为全市场日期调整。两所 2026 年分别公布了年度安排。 [上交所通知](https://big5.sse.com.cn/site/cht/www.sse.com.cn/disclosure/announcement/general/c/c_20251222_10802507.shtml) · [深交所通知](https://www.szse.cn/disclosure/notice/general/t20251222_618087.html)

审核人需核对当年适用的交易规则、休市安排及后续全市场调整，把原文 SHA-256 与归一化日期一并固定在批准记录中。`annual_notice` 和 `trading_rule` 均为 `{"url":"…","sha256":"…"}`，使用交易所原始链接。规范交易日的规则及特殊交易停市措施以各所适用版本为准。 [上交所交易规则（2026 年修订）](https://www.sse.com.cn/lawandrules/sselawsrules2025/stocks/exchange/c/c_20260424_10816482.shtml) · [深交所交易规则（2026 年修订）](https://docs.static.szse.cn/www/lawrules/rule/trade/current/W020260424690713155663.pdf)

- 批准文件名为 `<审批摘要>.json`，`format` 使用 `quotemux-exchange-calendar-approval-v1`，`exchange` 只使用 `SHSE` 或 `SZSE`，`year` 为四位年份对应的整数。
- 每个公告原件存为 `<原件摘要>.evidence`，保留原始字节。年度休市区间写到 `holiday_closures`，每项包含 `start_date` 和 `end_date`。后续全市场调整写到 `market_overrides`，每项另有布尔 `is_open` 和 `notice` 原件信息。区间包含两端，两类列表分别拒绝内部重叠。后续调整可覆盖原计划。
- `reviewed_through` 标记审核人完成全市场调整核对的最后一天。该日北京时间 15:30 不得晚于 `reviewed_at_utc`。`reviewed_through=null` 表示仅提供计划安排。请求区间可以包含计划日期，回执单列已核验截止日，供需要完整交易日证据的消费方按其要求校验。
- 通过 `QUOTEMUX_EXCHANGE_CALENDAR_INDEX` 指定本地索引，通过 `QUOTEMUX_EXCHANGE_CALENDAR_INDEX_SHA256` 指定独立持有的索引摘要。索引使用 `{"format":"quotemux-exchange-calendar-index-v1","markets":{"SHSE":{"2026":"…"},"SZSE":{"2026":"…"}}}`。批准与原件和索引放在同一目录。未来年份可留待批准。

`get_official_trading_calendar(exchange, start_date, end_date)` 返回单一交易所、同一年度中请求区间内逐个自然日的回执。`replay_official_trading_calendar(evidence_root, approval_sha256)` 可直接复核某份批准并重建整年。`CalendarApprovalUnavailable` 表示所请求的交易所及年份尚未配置批准。文件损坏、标签不符和证据冲突均直接失败。上述入口都在本机重放；消费方仍需比对回执与其数据库事实，随后按自身规则完成发布。

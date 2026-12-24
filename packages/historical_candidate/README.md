# Historical Candidate Archive provider

这是开发和回测专用的候选 provider。它只在显式设置 `QUOTEMUX_HISTORICAL_CANDIDATE_ROOT` 后读取 `<root>/merged-candidate-v2/rows.json`，不使用默认路径，不联网，不写数据库。

读取时校验 JSON 数组、目标交易日、唯一市场代码键和沪深普通 A 股号段。返回资金流四个字段和可用的市场指标字段，原文件中的缺失值保持 `null`。当前归档的 `active_buy_amount` 仍为空，因此该 provider 的支持级别是 `partial`，`formal_admission=false`，不得加入正式回补 source order。原始文件、来源和哈希由候选归档目录维护。

`stocks.indicators.money_flow.source_native` 读取 `candidate_sources.supermind_iwencai` 中的 `active_buy_xl_l_m_amount` 和 `active_sell_xl_l_m_amount`，同时返回 `source=supermind_iwencai`。这些字段保持原始名称和来源身份，供开发、诊断和回测使用。

`stocks.indicators.dividend_source_native` 读取 `QUOTEMUX_HISTORICAL_DIVIDEND_CANDIDATE_ROOT` 指向的最新股息候选聚合，逐证券返回 Eastmoney、Sina HTML 和 Yahoo Chart 的 source-specific 候选值及状态。结果保留原始来源字段，不映射正式估值字段。

`stocks.indicators.volume_ratio_source_native` 读取 `QUOTEMUX_HISTORICAL_VOLUME_RATIO_CANDIDATE_ROOT` 下的 Sina 日线窗口候选，返回 `volume_ratio_candidate`、`lookback_days`、来源和状态。结果保留候选计算，不映射正式 `volume_ratio`。

`stocks.indicators.daily_market_value_derived_candidate` 使用同一 Eastmoney value-analysis 记录中的 `free_share`（股）与 `close`（元/股）相乘推导 `free_mv`（元）。这是显式候选计算，原始字段和公式均保留，不能当作正式市场值事实。

`stocks.indicators.daily_valuation_pytdx_derived_candidate` 仅对 `updated_on_or_before_target=true` 的 PyTDX finance-info 记录计算 `ps=total_mv/zhuyingshouru` 和 `pcf=total_mv/jingyingxianjinliu`。PyTDX 财务字段单位按原始返回保留，不做单位归一化。原始财务字段、更新时间和计算公式保留，结果只属于候选估值。

`stocks.finance.pytdx_finance_info_source_native` 和 `stocks.corporate_actions.pytdx_xdxr_source_native` 分别读取 `QUOTEMUX_HISTORICAL_PYTDX_FINANCE_INFO_ROOT` 与 `QUOTEMUX_HISTORICAL_PYTDX_XDXR_ROOT` 下的 PyTDX 原始候选。前者保留 `raw_finance_info`、更新时间和目标日前标志，后者保留截至目标日的 `tdx_*` 股本字段、事件数量和原始单位提示。两者只供开发、诊断和回测，不映射正式财务或股本事实。

`stocks.suspension_status.source_native` 使用 `QUOTEMUX_HISTORICAL_SUSPENSION_STATUS_CANDIDATE_ROOT` 显式指向带 sidecar JSON 的 status-panel CSV。调用 `get_stock_suspension_status_source_native_snapshot(trade_date, code="", codes="")` 返回所选沪深普通 A 股逐键的 Baostock 原始 `tradestatus`、候选解释及来源元数据。partial coverage 保留面板已知的 `pending`、`failed`、`empty`、`date_miss`、`unknown` 状态及空状态值；请求证券不在目标日面板时返回 `candidate_status=not_in_panel`。校验 panel SHA-256、唯一证券日和股票身份。它是离线、非合并候选，不进入正式 provider order、MarketHub coverage 或生产数据。

## 开发环境用法

将 `QUOTEMUX_HISTORICAL_CANDIDATE_ROOT` 指向包含 `merged-candidate-v2/rows.json` 和 `manifest.json` 的归档根目录，再在开发 profile 的 `stocks.indicators.money_flow.snapshot` source order 中显式加入 `historical_candidate`。不要把它加入正式 backfill profile。直接调用 handler 也可用于离线回测，调用前会校验 `rows_sha256`。

除资金流外，provider 还暴露 `daily_basic`、`daily_valuation` 和 `daily_market_value` 的 partial handler。它们只返回候选归档已有列，`pe/pb/ps/pcf/free_mv` 等缺失字段继续为 null，不能用于正式指标入库。

provider 也支持显式配置的沪深 300 指数候选归档。将
`QUOTEMUX_HISTORICAL_INDEX_CANDIDATE_ROOT` 指向 `rows.json`、指数归档目录，
或包含 `indexes/000300-akshare-2016-2026/` 的候选根目录即可读取最新指数归档。
旧版 `indexes/000300-akshare-2016-2021/` 仍兼容。该 handler 只支持 `000300` 和 `1d`，不采集成分股，manifest 中保持
`formal_admission=false` 与 `production_write=false`。

复权因子候选使用 `QUOTEMUX_HISTORICAL_ADJ_FACTOR_ROOT` 显式指定包含
`rows.json` 和 `manifest.json` 的聚合目录。handler 会校验 rows SHA-256、沪深
普通 A 股代码、日期唯一键和非正式准入标记，只返回归档中的候选因子。

TDX 日线候选使用 `QUOTEMUX_HISTORICAL_DAILY_CANDIDATE_ROOT` 显式指定包含
`rows.json` 和 `manifest.json` 的单日目录，或包含 `YYYYMMDD/rows.json`
子目录的多日批次目录。`get_stock_quotes` 支持精确 `trade_date`，也支持没有
`trade_date` 时按 `start_date`/`end_date` 读取批次中的多日 `1d` 未复权数据。
每个日期都校验 rows SHA、交易日、唯一键、OHLC 边界和沪深普通 A 股范围。缺少
批次日期时保留为空结果，由调用方报告覆盖缺口。它只服务离线开发和回测，不加入
默认 source order，也不写正式事实。

逐笔候选使用 `QUOTEMUX_HISTORICAL_TRANSACTION_ROOT` 显式指定扁平
`rows.json` 和 `manifest.json`。`get_stock_transactions` 支持按证券、交易日和
分页读取原始 `trade_time`、`sequence`、`price`、`volume_lots` 与 `buyorsell`，
并校验 SHA-256、日期、唯一序号、字段类型和沪深普通 A 股范围。`buyorsell` 保持
源值，调用者需自行决定研究口径。当前已有的 TDX 采集归档是嵌套的按证券记录，
需先转换成该 handler 的扁平 contract，不能直接当作扁平 rows 读取。

TDX 方向汇总候选使用 `QUOTEMUX_HISTORICAL_TDX_DIRECTION_SUMMARY_ROOT` 显式指定
`tdxpy-history-transactions-direction-summary/` 目录。直接调用
`get_stock_transaction_direction_summary(trade_date, code="")` 可读取逐证券汇总，保留
`buyorsell_raw_counts`、代码 0/1/2 的名义买卖/中性金额以及 5/8 等未分类金额。
金额字段继续保留原始 `*_assuming_vol_lots` 名称，未分类金额不丢弃，也不映射
`active_buy_amount`。该读取器只验证候选 manifest、SHA-256、日期和沪深普通 A 股范围，
没有正式 capability，避免把未确认方向语义加入公共 source order。

Sina 15 分钟候选使用 `QUOTEMUX_HISTORICAL_INTRADAY_CANDIDATE_ROOT` 显式指定包含 `rows.json` 和 `manifest.json` 的归档。`get_stock_quotes(..., freq="15m", ...)` 会校验来源哈希、目标日期、OHLCV、沪深普通 A 股范围和非正式准入标记。它只读取 15 分钟数据，不宣称提供 1 分钟数据，也不加入默认 source order。

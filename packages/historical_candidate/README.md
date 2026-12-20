# Historical Candidate Archive provider

这是开发和回测专用的候选 provider。它只在显式设置 `QUOTEMUX_HISTORICAL_CANDIDATE_ROOT` 后读取 `<root>/merged-candidate-v2/rows.json`，不使用默认路径，不联网，不写数据库。

读取时校验 JSON 数组、目标交易日、唯一市场代码键和沪深普通 A 股号段。返回资金流四个字段和可用的市场指标字段，原文件中的缺失值保持 `null`。当前归档的 `active_buy_amount` 仍为空，因此该 provider 的支持级别是 `partial`，`formal_admission=false`，不得加入正式回补 source order。原始文件、来源和哈希由候选归档目录维护。

## 开发环境用法

将 `QUOTEMUX_HISTORICAL_CANDIDATE_ROOT` 指向包含 `merged-candidate-v2/rows.json` 和 `manifest.json` 的归档根目录，再在开发 profile 的 `stocks.indicators.money_flow.snapshot` source order 中显式加入 `historical_candidate`。不要把它加入正式 backfill profile。直接调用 handler 也可用于离线回测，调用前会校验 `rows_sha256`。

除资金流外，provider 还暴露 `daily_basic`、`daily_valuation` 和 `daily_market_value` 的 partial handler。它们只返回候选归档已有列，`pe/pb/ps/pcf/free_mv` 等缺失字段继续为 null，不能用于正式指标入库。

provider 也支持显式配置的沪深 300 指数候选归档。将
`QUOTEMUX_HISTORICAL_INDEX_CANDIDATE_ROOT` 指向 `rows.json`、指数归档目录，
或包含 `indexes/000300-akshare-2016-2021/` 的候选根目录，即可读取指数自身的
日线。该 handler 只支持 `000300` 和 `1d`，不采集成分股，manifest 中保持
`formal_admission=false` 与 `production_write=false`。

复权因子候选使用 `QUOTEMUX_HISTORICAL_ADJ_FACTOR_ROOT` 显式指定包含
`rows.json` 和 `manifest.json` 的聚合目录。handler 会校验 rows SHA-256、沪深
普通 A 股代码、日期唯一键和非正式准入标记，只返回归档中的候选因子。

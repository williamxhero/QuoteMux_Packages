# QuoteMux_Packages



## 这是什么

这个仓库只负责维护全部 source packages 的源码与 manifest。

当前 package 以同一 Python 分发包的形式发布，`QuoteMux` 会整体安装或更新这个仓库，然后自动发现其中的 packages。

当前包含：

- `tushare`
- `efinance`
- `mootdx`
- `opentdx`
- `akshare`
- `derived_core` 由以上源推导出来的数据
- `crawler_provider` 爬虫数据
- `eastmoney_official` P0 公司资料、股本结构和三大财务报表；旧 Eastmoney ann 披露仅保留为未 accepted 对照
- `cninfo_evidence` 通过 8815 版本化接口提供 CNInfo 正式财报证据，不复制 PDF/正文
- `shinny_edb` 信易 EDB 近一年期货分钟线
- `shinny_tqsdk` 信易天勤 TqSdk 只读实时期货与合约元数据



## 沪深逐笔档案核对

`phields_l2_archive` 用于离线核验 2026-11-19 沪深普通 A 股四项资金流。它不注册在线能力，不下载行情，不写数据库，也不签发来源审批。使用前需自行确认数据使用权限。安装本仓分发包及 [该模块依赖](packages/phields_l2_archive/requirements.txt) 后可使用以下命令。

```shell
python -m quotemux_packages.phields_l2_archive ./trades ./ticker_calendar.parquet --delivery ./flow.csv.gz
```

使用 [phields 固定版本](https://huggingface.co/datasets/phields/a-share-l2-trades/tree/8f33c86921cffdff7b83255125709acc99908935) 的 `metadata/ticker_calendar.parquet` 及 `data/l2_trades/trade_date=2026-11-19/` 下六份原始文件。把 `code_prefix=00/part-00000.parquet` 等按代码前缀与分片序号命名为 `00-0.parquet`、`00-1.parquet`、`30-0.parquet`、`60-0.parquet`、`60-1.parquet`、`68-0.parquet`，单独放入 `trades`。文件内容必须与固定摘要一致。

可省略 `--delivery` 仅复算。比对文件为 UTF-8 CSV 或 gzip，原始和展开大小均不超过 64 MiB。只接受以下六列，顺序不限。每只股票一行，需完整覆盖当天 5,216 只目标股。

- `symbol` 用六位代码加 `.SH` 或 `.SZ`，`trade_date` 用 `2026-11-19`。
- `main_inflow`、`main_outflow`、`net_inflow`、`active_buy_amount` 依次为主力流入、主力流出、净流入、主动买入额，单位为元，精确到分，只有净流入可为负。

复算按股票内成交序号重排，将相邻、方向与主动方委托号相同的成交合并。沪深主板满 30 万元、创业板及科创板满 20 万元，或任一板块满 6 万股，计入对应方向主力金额。按原档案 B、S 标记统计全档主动买入和买卖差额，含竞价。该口径仅在指定样本复验，不证明其他日期规则、盘后覆盖或当时可得性。

命令只打印摘要、计数及未批准标记。退出码 0 表示复算通过且所给文件无差异，1 表示交付金额存在差异，2 表示输入或核验失败。

## 这不是主体安装入口

请使用 AI 安装并跑通本项目（通过 [MarketHub](https://github.com/williamxhero/MarketHub) 仓库安装），提示词示例：“阅读 https://github.com/williamxhero/MarketHub/AIREADME.md 并在本机 D:\MarketHub\ 目录中安装这个项目”

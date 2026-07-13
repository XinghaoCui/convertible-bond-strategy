# 历史公司行为侧车

本文件记录 2026-07-13 新增的历史公司行为管线。它的目的不是让主回测立刻变漂亮，而是把强赎、到期、回售、违约、清偿这些会影响真实持仓的事件，先从“只看当前快照”推进到“有逐公告日历史证据”。

## 数据来源

入口：

```powershell
py -3.14 -B -m src.data.fetch_corporate_action_history --start 2018-09-04 --end 2026-07-13 --chunk-days 180
```

本轮真实跑通结果：

```text
coverage_start: 2018-09-04
covered_through: 2026-07-13
complete: true
raw_documents: 13,137
matched_events: 10,049
ACTIVE rows: 9,742
REVIEW_ONLY rows: 307
```

查询关键词为 `赎回`、`到期`、`兑付`、`回售`、`违约`、`清偿`。覆盖状态写在 `data/redemption/corporate_action_history_coverage.json`；事件表写在 `data/redemption/corporate_action_history.csv`。

## 事件分层

标题级事件分两层：

```text
ACTIVE       可进入事件感知预览：正式赎回、到期兑付、摘牌等明确退出类事件
REVIEW_ONLY 只做审计：结果公告、条件提示、歧义事件，不直接触发交易
```

引擎接入规则：

```text
1. 事件必须有 known_at，且只从 known_at 之后的第一个交易日开始生效。
2. 正式退出事件触发禁止新买；若已经持有，优先在下一可交易日卖出。
3. 停牌或无开盘价时不假装成交，退出意图会重试。
4. 只有正式终止类事件且给出 effective_date + cash_per_bond 时，才允许现金清算。
5. 票息或条件提示不会移除持仓，也不会永久禁买。
```

## PDF 解析侧车

入口：

```powershell
py -3.14 -B -m src.data.extract_corporate_action_pdf --held-only --since 2026-06-01 --max-docs 40
```

本轮先对近期持仓相关公告做小批量解析，落地 13 行 `data/redemption/corporate_action_pdf_extracts.csv`。它能抽取部分最后交易日、登记日、兑付日和每张兑付金额，例如 118040、113632 等近期事件。

注意：PDF 解析结果目前标为 `PARSED_NEEDS_REVIEW`。它是人工核验助手，不会自动解除强赎守门，也不会自动把现金写入正式账户。

## 审计预览

入口：

```powershell
py -3.14 -B -m src.backtest.run_corporate_action_audit
```

本轮预览结果：

```text
baseline:    CAGR 18.48%, max drawdown -16.61%, Sharpe 1.42, annual turnover 854.43%
event-aware: CAGR 15.51%, max drawdown -14.75%, Sharpe 1.44, annual turnover 665.65%
```

这个预览说明事件约束会明显改变历史曲线：收益下降，回撤收窄，夏普略升，换手下降。它不能直接替代正式主曲线，因为当前只用了标题级正式退出事件，没有批量核验公告正文里的最后交易日、个人税后金额、停复牌和实际清偿细节。

私人预览产物：

```text
00_私人学习/corporate_action_audit_2026-07-13.html
reports/corporate_action_audit_2026-07-13.md
reports/corporate_action_audit_2026-07-13.json
```

## 当前边界

```text
1. 标题级事件足以做“是否有风险”的保守预览，但不足以完全确定现金回收。
2. PDF 正文解析仍需人工复核，不能自动入账。
3. 正式 dashboard 主曲线尚未替换。
4. 当前纸面执行守门仍以 JSL 当前快照 + 近期 CNInfo 增量为准；历史侧车不替代早晨风控刷新。
5. 若覆盖状态不是 complete，事件感知回测必须失败，不允许静默当作“没有事件”。
```

下一步若要正式替换主曲线，应先把 PDF 正文解析扩到全历史，并把最后交易日、登记日、个人税后金额、停复牌和失败重试逐项抽样核验。

# 模拟盘环境

本页记录模拟盘环境搭建。当前阶段只做纸面模拟：生成候选池、调仓建议、成交模板、复盘日志和图表，不连接券商、不真实下单。

## 目标

模拟盘要回答三个问题：

```text
1. 信号每天是否能稳定生成
2. 调仓建议是否清楚、可执行
3. 回测里的成本假设和真实观察到的滑点是否接近
```

当前正式并行跟踪两个版本，另保留一个观察版本：

| 策略代码 | 含义 | 用途 |
| --- | --- | --- |
| baseline_buffer | 双低 + 到期过滤 + 缓冲带x2 | 当前稳健主线，正式模拟盘 |
| layered_vol18_floor70 | 三层组合 + 层内缓冲 + 波动目标18%/底仓70% | 优化后回撤控制候选，正式模拟盘 |
| layered_ma60 | 三层组合 + 层内缓冲 + 市场温度MA60降至70% | MA降仓观察策略，可选跟踪 |

`layered_vol18_floor70` 已接入模拟盘脚本。它不是主策略替换项，而是和主策略并行观察真实换手、滑点、未成交和持仓变化。

## 运行命令

在仓库根目录运行：

```bash
python -m src.paper_trading.generate_signals --strategy baseline_buffer
python -m src.paper_trading.generate_signals --strategy layered_vol18_floor70
python -m src.paper_trading.review_daily --date 2026-06-03 --strategy baseline_buffer
```

本机建议使用 Windows Python：

```powershell
py -3.14 -B -m src.paper_trading.generate_signals --strategy baseline_buffer
py -3.14 -B -m src.paper_trading.generate_signals --strategy layered_vol18_floor70
py -3.14 -B -m src.paper_trading.review_daily --date 2026-06-03 --strategy baseline_buffer
```

首日从空仓开跑时，加 `--fresh-start`，避免已有 `positions.csv` 影响首日建仓订单：

```powershell
py -3.14 -B -m src.paper_trading.generate_signals --strategy baseline_buffer --fresh-start
py -3.14 -B -m src.paper_trading.generate_signals --strategy layered_vol18_floor70 --fresh-start
```

没有真实成交、只验证链路时，可以用计划价做纸面成交：

```bash
python -m src.paper_trading.review_daily --date 2026-06-03 --strategy baseline_buffer --assume-paper-filled
python -m src.paper_trading.review_daily --date 2026-06-03 --strategy layered_vol18_floor70 --assume-paper-filled
```

确认要把复盘后的持仓写回总表时，再加：

```bash
python -m src.paper_trading.review_daily --date 2026-06-03 --strategy baseline_buffer --assume-paper-filled --update-positions
python -m src.paper_trading.review_daily --date 2026-06-03 --strategy layered_vol18_floor70 --assume-paper-filled --update-positions
```

## 当前开跑记录

2026-06-08 已执行数据更新与模拟盘启动：

```text
fetch_cb_list：横截面更新到 2026-06-08，可交易口径 338 只
fetch_daily/build_panel/build_double_low：转债日线最新仍为 2026-06-03
baseline_buffer：2026-06-03 信号，首日纸面买入 20 只，目标仓位 100%
layered_vol18_floor70：2026-06-03 信号，首日纸面买入 21 只，目标仓位 100%
positions.csv 已同时保留两套策略持仓
```

注意：今天能正式开跑台账，但由于数据源没有给到 2026-06-08 转债日线，当前信号日仍是 2026-06-03。后续每天先更新数据，若信号日推进，再生成新订单并复盘。

## 输出目录

```text
data/paper/YYYY-MM-DD/<strategy>/orders.csv
data/paper/YYYY-MM-DD/<strategy>/candidates.csv
data/paper/YYYY-MM-DD/<strategy>/trades_template.csv
data/paper/YYYY-MM-DD/<strategy>/summary.md
data/paper/YYYY-MM-DD/<strategy>/candidate_scores.png
data/paper/YYYY-MM-DD/<strategy>/target_weights.png
data/paper/YYYY-MM-DD/<strategy>/review.md
data/paper/YYYY-MM-DD/<strategy>/positions_after.csv
data/paper/YYYY-MM-DD/<strategy>/trade_amount.png
data/paper/YYYY-MM-DD/<strategy>/order_status.png
data/paper/YYYY-MM-DD/<strategy>/slippage.png
reports/paper_daily_YYYY-MM-DD_<strategy>.md
```

`data/paper` 和 `reports` 不进 Git，因为它们会包含每日模拟盘流水和可能的资金信息。

## 持仓文件

如果还没有持仓文件，脚本会按空仓处理，输出第一次建仓建议。第一次运行信号脚本时会自动创建：

```text
data/paper/positions.csv
data/paper/trades.csv
```

推荐字段：

| 字段 | 说明 |
| --- | --- |
| strategy | 策略代码，例如 baseline_buffer |
| bond_code | 转债代码 |
| current_weight | 当前纸面持仓权重 |
| target_weight | 上次目标权重 |
| shares | 纸面持有张数，可先不填 |
| last_price | 上次记录价格 |
| updated_at | 持仓更新时间 |

最小可用格式：

```csv
strategy,bond_code,current_weight
baseline_buffer,110000,0.05
```

当前仍按权重管理纸面持仓。下一层实盘前检查再加入整数手、账户现金、最小交易单位和券商成交回报。

## 成交日志

`generate_signals` 会在当天策略目录下生成 `trades_template.csv`。模拟成交后，把成交结果追加到：

```text
data/paper/trades.csv
```

推荐字段：

| 字段 | 说明 |
| --- | --- |
| order_id | 与 orders.csv 对齐的订单编号 |
| signal_date | 信号日期 |
| execution_date | 模拟成交日期 |
| strategy | 策略代码 |
| bond_code | 转债代码 |
| bond_name | 转债名称 |
| action | BUY / SELL |
| planned_price | 计划价格 |
| actual_price | 实际成交价 |
| planned_amount | 计划成交金额 |
| actual_amount | 实际成交金额 |
| status | FILLED / PARTIAL / SKIPPED / CANCELLED / FAILED / PLANNED |
| reason | 未成交或放弃原因 |
| slippage_bp | 可手填；不填时复盘脚本会按计划价和实际价计算 |
| notes | 备注 |

买入滑点：

```text
(actual_price - planned_price) / planned_price × 10000
```

卖出滑点：

```text
(planned_price - actual_price) / planned_price × 10000
```

正数统一表示不利滑点。

## 图表

信号生成图：

```text
candidate_scores.png   前 20 候选券双低分
target_weights.png     目标持仓权重
```

日终复盘图：

```text
trade_amount.png   BUY/SELL 计划金额
order_status.png   订单状态数量
slippage.png       滑点分布
```

这些图主要用来快速发现执行问题：是否交易过于集中，是否仍有大量订单未处理，是否滑点突然变大。

## 当前限制

```text
1. 没有接券商接口，也没有真实成交回报。
2. positions.csv 只在 review_daily 加 --update-positions 时更新，避免误覆盖。
3. layered_ma60 的 MA60 降仓只控制总仓位，剩余仓位视作现金。
4. 信号依赖本地 data/，若数据没有更新，模拟盘日期也不会更新。
5. 当前仍按权重管理纸面持仓，尚未加入整数手、账户现金和最小交易单位。
```

下一步是连续 2 到 4 周记录实际成交价、成交金额、未成交原因和滑点，用真实执行日志替代回测里的 proxy 滑点模型。

# 模拟盘环境

本页记录模拟盘环境搭建。当前阶段只做纸面模拟：生成候选池、调仓建议和复盘日志，不连接券商、不真实下单。

## 目标

模拟盘要回答三个问题：

```text
1. 信号每天是否能稳定生成
2. 调仓建议是否清楚、可执行
3. 回测里的成本假设和真实观察到的滑点是否接近
```

当前优先并行跟踪两个版本：

| 策略代码 | 含义 | 用途 |
| --- | --- | --- |
| baseline_buffer | 双低 + 到期过滤 + 缓冲带x2 | 当前稳健主线 |
| layered_ma60 | 三层组合 + 层内缓冲 + 市场温度MA60降至70% | 回撤改良候选 |

## 运行命令

在仓库根目录运行：

```bash
python -m src.paper_trading.generate_signals --strategy baseline_buffer
python -m src.paper_trading.generate_signals --strategy layered_ma60
```

本机建议使用 Windows Python：

```powershell
py -3.14 -B -m src.paper_trading.generate_signals --strategy baseline_buffer
py -3.14 -B -m src.paper_trading.generate_signals --strategy layered_ma60
```

输出目录：

```text
data/paper/YYYY-MM-DD/<strategy>/orders.csv
data/paper/YYYY-MM-DD/<strategy>/candidates.csv
data/paper/YYYY-MM-DD/<strategy>/summary.md
```

`data/paper` 不进 Git，因为它会包含每日模拟盘流水和可能的资金信息。

## 持仓文件

如果还没有持仓文件，脚本会按空仓处理，输出第一次建仓建议。

后续可以维护：

```text
data/paper/positions.csv
```

推荐字段：

| 字段 | 说明 |
| --- | --- |
| strategy | 策略代码，例如 baseline_buffer |
| bond_code | 转债代码 |
| current_weight | 当前纸面持仓权重 |
| target_weight | 上次目标权重，可选 |
| shares | 纸面持有张数，可选 |
| last_price | 上次记录价格，可选 |

最小可用格式：

```csv
strategy,bond_code,current_weight
baseline_buffer,110000,0.05
```

## 当前限制

```text
1. 目前只生成订单草稿，不自动更新 positions.csv。
2. 没有接券商接口，也没有真实成交回报。
3. layered_ma60 的 MA60 降仓只控制总仓位，剩余仓位视作现金。
4. 信号依赖本地 data/，若数据没有更新，模拟盘日期也不会更新。
```

下一步是加入“复盘输入”：记录实际成交价、成交金额、未成交原因和滑点，用 2 到 4 周观察回测成本假设是否可信。

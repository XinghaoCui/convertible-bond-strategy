# 图表索引

生成日期：2026-06-08

这些图片保存在 `docs/assets/`，会进入 Git，用于增强 README 和研究文档可读性。
图中的 S1/S2/... 对应各专题文档表格中的策略顺序。

- priority_scatter: `assets/priority_risk_return_2026-06-08.png`
- drawdown_scatter: `assets/drawdown_risk_return_2026-06-08.png`
- drawdown_years: `assets/drawdown_year_returns_2026-06-08.png`
- execution_cost: `assets/execution_cost_impact_2026-06-08.png`
- robustness_scatter: `assets/robustness_risk_return_2026-06-08.png`
- robustness_ma: `assets/robustness_ma_heatmap_2026-06-08.png`
- robustness_vol: `assets/robustness_vol_heatmap_2026-06-08.png`
- practical_scatter: `assets/practical_risk_return_2026-06-08.png`

## 第三层回撤优化图 S 编号
- S1: 主策略：双低+到期+缓冲x2
- S2: 三层组合+层内缓冲
- S3: 三层缓冲+市场温度MA60降至70%
- S4: 三层缓冲+市场温度MA60降至50%
- S5: 三层缓冲+波动目标14%
- S6: 三层缓冲+波动目标16%
- S7: 三层缓冲+分散N约34
- S8: 双策略组合：主50%+三层50%

## 执行成本图 E 编号
- E1: 基线
- E2: 到期过滤
- E3: 到期过滤+缓冲带x2

## 稳健性图 R 编号
- R1: 主策略：双低+到期+缓冲x2
- R2: 三层组合+层内缓冲
- R3-R6: 动态滑点下夏普最高的 MA 降仓版本
- R7-R10: 动态滑点下夏普最高的波动目标版本

## 实盘前执行可行性图 P 编号
- P1-P21: 对应 `docs/practical_optimizations.md` 的动态滑点核心结果表

## 模拟盘本地图

这些图保存在 `data/paper/`，默认不进 Git，用于每日复盘和周报。

- daily_turnover_by_strategy.png: 当天两套纸面跟踪策略的计划换手
- daily_trade_amount_by_strategy.png: 当天两套纸面跟踪策略的计划买卖金额
- weekly_turnover.png: 周度计划换手
- weekly_trade_amount.png: 周度计划买卖金额
- weekly_order_status.png: 周度订单状态
- weekly_slippage.png: 周度平均滑点，有真实成交日志时生成

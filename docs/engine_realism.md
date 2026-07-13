# 回测引擎真实性边界（已建模 vs 未建模）

本文件诚实记录统一可转债回测引擎当前能真实模拟什么、不能模拟什么。原则是：
能用现有日线数据真实建模的，做实；数据不支撑的，统一入口显式报错或在报告里标注限制，
**绝不静默用简化假设冒充真实回测**。

统一入口：`src/backtest/runner.py::run_cb_backtest`，内部调用唯一引擎
`src/backtest/engine.py::run_backtest`。交易规则集中在 `src/backtest/trading_rules.py::CBTradingRules`。

## 一、已真实建模

| 维度 | 实现 | 位置 |
| --- | --- | --- |
| 无未来函数 | t 日收盘按双低分排序，t+1 开盘成交，每日收盘盯市 | engine `_rebalance` |
| 份额法盯市 | 维护现金 + 每券份额，调仓间份额不变，权重自然漂移 | engine 主循环 |
| 可转债 T+0 | 调仓日开盘一次性卖旧买新，不受 T+1 约束 | rules.t_plus_zero |
| 交易费用分项 | 佣金 + 经手费 + 监管费，**可转债免印花税**（单列且默认 0） | trading_rules.fee_on |
| 滑点 | 买入抬价、卖出压价 slippage_bps，作为真实现金漏损 | engine 滑点段 |
| 成交量约束 | 单券单日成交 ≤ volume_cap_pct × 当日成交量，超出部分部分成交并记原因 | engine `_apply_volume_cap` |
| 最小交易单位 | 按 min_lot=10 张/手取整（需 initial_capital 把份额换算成张数） | engine `_round_to_lot` |
| 停牌不可成交 | 执行日无开盘价（NaN）则持有不动，不成交 | engine + `_pre_trade_prices` |
| 涨跌停不可成交 | 开盘触及涨/跌停封板则该方向不成交，记 price_limit | engine `_blocked_by_limit` |
| 停牌持仓不融资 | 停牌持仓市值不计入可调仓基数，避免用停牌券给新买融资 | engine alloc_base |
| 退市清算 | 持仓长期无价（STALE_DAYS）按最后收盘价清算并记 risk_log | engine 退市段 |
| 已摘牌券进样本 | 2026-07-05 起为真全历史面板：935 只含全部已知爆雷券与强赎退市赢家，逐年横截面 162~530 只（此前只回溯当前可交易券，2019 年中仅 1 只，早年数字系统性偏低） | fetch_history + build_double_low --include-historical |
| 临近最后交易日告警 | 提供 last_trade_date 时，持仓临近最后交易日记 risk_log | engine `_flag_last_trade_risk` |
| 公司行为事件侧车 | 可选传入逐公告日公司行为表：正式赎回/到期/摘牌等事件从 known_at 后首个交易日开始禁止新买并尝试退出；显式净现金事件可清算持仓；标题级 `RESULT` 只做审计，不触发交易 | data.corporate_actions + engine corporate_actions |
| 降换手缓冲带 | 持仓仍在 top(buffer_mult×N) 内则保留 | engine 缓冲段 |
| 多腿组合 | 合成逐日目标权重后走同一引擎执行一次，不做净值事后混合 | portfolio.combine_weights |
| 目标权重行语义 | 权重模式下调仓日整行 NaN 视为无指令、保持持仓；显式全 0 行视为清仓指令、卖到现金；绝不回退到按分数选券（2026-07-03 修复的回退漏洞）。权重只受"次日可交易"约束，不受当日分数/eligible 门槛：权重表构造时已完成选券过滤，引擎再按当日分数筛会把分数恰好缺失的持仓券静默卖出、击穿塌缩护栏（2026-07-05 修复） | engine `_rebalance` |
| 跨进程可复现 | 成交循环按券代码排序遍历（set 顺序随 PYTHONHASHSEED 变）+ 清仓浮点尘埃归零（±1e-18 残渣曾被当持仓、致同数据不同进程结果漂移 0.65% 净值，2026-07-03 修复） | engine 成交段 + tests/test_engine_determinism.py |
| 择时降仓 | 曝险转目标权重经引擎执行，降仓/回补计成本 | timing.exposure_to_target_weight |
| 绩效指标 | 收益/年化/回撤/夏普/Calmar/波动/月胜率/换手/分年份/盈亏比/平均持仓天数/手续费/滑点/成交率/未成交分类/beta/alpha | metrics.py |

## 二、当前数据不支撑、已显式报错（runner.assert_supported）

| 模式 | 缺什么数据 | 处理 |
| --- | --- | --- |
| `intraday_minute` | 缺分钟/tick 行情 | NotImplementedError |
| `orderbook` | 缺 bid/ask 盘口与逐笔，无法做队列成交 | NotImplementedError |
| `t0_intraday` | 缺日内行情，无法模拟 T+0 日内多次回转（引擎按 t+1 开盘） | NotImplementedError |
| `conversion_arbitrage` | 缺转股申请日/到账日/正股 T+1 撮合链路 | NotImplementedError |
| `redemption_timeline` | 已有 2018-09-04 至 2026-07-13 的巨潮标题级公司行为历史侧车，但公告正文中的最后交易日、登记日、净兑付金额仍需复核；正式主曲线未替换 | 预览脚本可跑，正式 runner 仍不默认启用 |
| `rating_timeline` | 缺评级调整历史时间线，仅有最新快照 | NotImplementedError |

## 三、已建模但为保守近似（报告需标注）

- **滑点/冲击成本**：用 slippage_bps + 流动性分档 proxy（前 20 日成交量分位），
  不是真实盘口冲击。真实冲击需逐笔或盘口数据。
- **成交量约束**：用日线 volume（张）做 proxy，不是真实可成交盘口深度。
- **涨跌停**：需外部提供 limit_up/down_wide；当前数据层未生成该表，默认不约束。
  上市首日临停、沪市盘中临停机制未单独建模。注意 `CBTradingRules.price_limit_pct`
  是预留字段、引擎并未接线，设置它当前无任何效果（2026-07-05 已在字段注释标明）。
- **换手率口径**：引擎与全部报告里的换手是"买+卖合计"（全换仓一次 ≈200%），
  不是单边口径。历史文档沿用同一算法，数字之间可比；对外表述已统一改为
  "换手（买+卖合计）"（2026-07-05 修正措辞，数值不变）。
- **退市清算价**：默认研究口径仍用最后有效收盘价；若事件侧车提供正式现金回收额，则在预览回测中按显式现金事件清算。没有现金额时不自动猜违约或猜清偿价。
- **强赎/下修对持仓的影响**：下修只有事件研究（描述性，不进回测）；强赎/到期已有标题级历史事件侧车，可用于审计和预览，但正式主曲线尚未替换。

## 四、数据依赖

回测真实性受限于当前主要是**日线 + 下修事件 + 最新快照 + 标题级公司行为历史侧车**：
- 转债日线：open/high/low/close/volume（无 amount）。
- 正股日线：OHLCV + amount（不复权）。
- 下修记录：adj_logs，带生效日/股东大会日（仅此一类事件有时间线）。
- 强赎状态/评级/剩余规模/到期日/最后交易日：当前执行层有最新快照；公司行为历史侧车来自巨潮公告标题，覆盖完整但正文结构化字段仍需复核。

要把第二、三节的限制变成真实建模，需要补：分钟/盘口数据、评级历史、逐日剩余规模、
正文净兑付金额、最后交易日、停复牌细节和涨跌停价序列。补齐前不要用简化假设替代。

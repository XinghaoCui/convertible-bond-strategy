# Convertible Bond Strategy

本项目研究 A 股可转债小资金轮动策略。当前主线是双低可转债轮动，并逐步加入数据校验、无泄漏回测、风控过滤、执行成本压力测试、纸面模拟和外部模拟盘验证。

策略不承诺稳定盈利。项目目标是把策略做成一套可复现、可监控、可复盘的研究和执行流程。

## 研究目标

```text
数据获取
信号计算
风险过滤
组合构建
回测评估
成本/滑点压力测试
纸面模拟跟踪
实盘前检查
```

重点不是追一个最高回测收益，而是验证双低信号是否仍有超额，并控制信用风险、强赎风险、流动性风险和执行误差。

## 基线策略

双低分：

```text
double_low_score = bond_price + 100 * conversion_premium
```

基础规则：

```text
按双低分从低到高排序
剔除高风险标的
选择前 N 只可转债
等权持有
按周度或月度调仓
```

当前纸面模拟主策略不是裸基线，而是：

```text
baseline_buffer = 双低 + 到期过滤 + 缓冲带x2
N=20
周度调仓
```

优化候选：

```text
layered_vol18_floor70 = 三层组合 + 层内缓冲 + 波动目标18%/底仓70%
```

## 目录结构

```text
src/        代码
docs/       策略说明和研究记录
data/       本地数据，默认不提交到 Git
reports/    回测图表和阶段报告，默认不提交到 Git
notebooks/  临时研究 notebook
platforms/  外部平台策略，如聚宽模拟盘脚本
tests/      回测引擎单元测试
```

## 运行命令

本机建议使用 Windows Python：

```powershell
py -3.14 -B -m src.data.fetch_cb_list
py -3.14 -B -m src.data.fetch_daily
py -3.14 -B -m src.data.build_panel
py -3.14 -B -m src.data.build_double_low
py -3.14 -B -m src.data.coverage_audit
py -3.14 -B -m src.backtest.run_backtest
py -3.14 -B -m src.backtest.run_filters
py -3.14 -B -m src.backtest.run_enhance
py -3.14 -B -m src.backtest.run_downward
py -3.14 -B -m src.backtest.run_weighting
py -3.14 -B -m src.backtest.run_execution
py -3.14 -B -m src.backtest.run_optimizations
py -3.14 -B -m src.backtest.run_priority_optimizations
py -3.14 -B -m src.backtest.run_drawdown_optimizations
py -3.14 -B -m src.backtest.run_robustness
py -3.14 -B -m src.backtest.run_practical_optimizations
py -3.14 -B -m src.backtest.run_diagnosis              # 组合分散前提诊断（两腿相关性/分年归因）
py -3.14 -B -m src.backtest.run_signal_lab             # 信号腿实验室（单腿表现+相关性矩阵）
py -3.14 -B -m src.backtest.run_portfolio_combo        # 多腿组合验证（风险平价）
py -3.14 -B -m src.backtest.run_rp_robustness          # RP_three 稳健性检验
py -3.14 -B -m src.reports.build_charts
py -3.14 -B -m src.paper_trading.run_daily --assume-paper-filled --update-positions
py -3.14 -B -m src.paper_trading.weekly_report
py -3.14 -B -m unittest discover -s tests
```

## 统一回测引擎

所有涉及历史绩效评估的场景（策略评估、参数优化、批量/组合回测、报告生成）都通过同一个
真实回测引擎产生结果，禁止任何模块用 close-to-close 收益率累乘替代真实回测。

```text
统一入口    src/backtest/runner.py::run_cb_backtest（门面）
唯一引擎    src/backtest/engine.py::run_backtest
交易规则    src/backtest/trading_rules.py::CBTradingRules（佣金/经手费/监管费/可转债免印花税/滑点/最小交易单位/涨跌幅/成交量约束/T+0，全部可配置）
组合权重    src/backtest/portfolio.py（多腿/多 sleeve 合成逐日目标权重后走引擎执行一次）
绩效汇总    src/backtest/metrics.py + runner.summarize
真实性边界  docs/engine_realism.md（已建模 vs 未建模；数据不支撑的模式显式报错，不静默简化）
```

## 当前状态

最近更新：2026-06-24。

已完成：

```text
阶段 1 数据层
阶段 2 基线回测
阶段 3 风控过滤
阶段 4 信号增强、下修事件、双低配比扫描
阶段 5 前置成本/滑点压力测试
多方向优化、第二层重点优化、第三层收益/回撤优化
参数稳健性检查
实盘前执行可行性统一实验
高优先级执行/数据/组合优化补测
纸面模拟日报、周报
聚宽外部模拟盘脚本
回测引擎修复和单元测试
```

本轮（2026-06-24）修掉数据探测偏差 bug + 数据推进到 06-24 + 新增可视化仪表盘：

```text
揪出 fetch_daily 探测样本偏差 bug：原按双低分最低的券探测数据源最新日，这类券集中在
  退市/停牌区，把新鲜度下限错误钉在 06-09，导致 06-10~24 真实数据没抓。改为按成交额最高的活跃券探测。
全量重抓 + 重建面板链：数据真正推进到 2026-06-24（转债/正股/双低面板最新日全部 06-24）。
推进纸面盘到 06-24：baseline_buffer 7买/7卖/13持有，换手70%；layered_vol18_floor70 7买/12卖，换手137%。
新增 Plotly 交互式可视化仪表盘：一条命令生成 reports/dashboard_<日期>.html，离线自包含、全中文。
```

## 可视化仪表盘

```text
入口    py -3.14 -B -m src.reports.dashboard
产物    reports/dashboard_<日期>.html（Plotly 交互式单页，双击浏览器打开，离线自包含）
内容    净值曲线（双低主策略 + RP_three 组合候选 + 中证转债指数）/ 回撤水位（双低 vs RP_three 叠加）/ 分年收益 / 策略风险收益散点 / 两套策略持仓权重 / 纸面盘 P&L，全中文标签（P&L 图用英文）
交互    悬停看数值、框选缩放、图例点击开关曲线
数据流  回测实时调 runner.run_cb_backtest，优化读 reports JSON 缓存，模拟盘读 data/paper csv
降级    任一数据缺失显示"暂无数据"占位，不让整页崩
自包含  embed_plotlyjs() 用官方 plotly.offline.get_plotlyjs() 把完整库本体整段内嵌 <head>，
        断网也能打开（不依赖 CDN）；TestEmbedPlotlyjs 锁住库本体完整嵌入，防止退回脆弱字符串切片
字体    src/reports/fonts.py 注册系统中文字体，build_charts 的 matplotlib 图也已中文化
```

### 纸面盘盈亏（P&L）

```text
模块    src/paper_trading/pnl.py（盈亏逻辑独立于展示，纯函数可测）
口径A   holding_period_pnl：相邻信号日区间的组合收益 + 每只券贡献排名（买入持有口径）
口径B   paper_nav：纸面目标权重喂 runner.run_cb_backtest 连续逐日盯市，出净值曲线（走引擎，不自己累乘）
展示    仪表盘新增 Paper NAV 曲线 + Holding-Period P&L 柱状；run_daily 日报新增 P&L 摘要行
诚实边界 纸面盘无真实成交（按计划价成交、滑点恒0），P&L 为盯市估算，全部标注 paper mark-to-market, not real fills
```

## 数据口径

2026-06-24 数据状态：

```text
最新全域快照：1019 只
当前可交易口径：337 只
历史双低面板：323 只 / 263299 行，2018-09-04 至 2026-06-24
转债日线：334 只 / 274001 行，最新转债日线日期 2026-06-24
正股日线：336 只 / 580206 行，最新正股日线日期 2026-06-24
面板覆盖当前可交易口径：95.85%
```

重要：转债日线/双低面板"最新日期"显示 2026-06-24，是新券（123270 盛德、123271 通合）领先入库的零散尾日，每个交易日只有 1 只券。数据源全市场完整横截面仍停在 2026-06-09，解读信号前先看覆盖审计的横截面券数，不要被个别新券的"最新日期"误导。

覆盖审计（`docs/data_coverage_audit.md`）显示：

```text
当前可交易转债有转债日线：329 / 337，覆盖率 97.63%
当前可交易转债对应正股有日线：334 / 337，覆盖率 99.11%
当前可交易转债进入历史双低面板：323 / 337，覆盖率 95.85%
最近一次日线抓取失败：8 只转债、3 只正股
```

限制：历史双低面板来自当前可获取历史数据的转债集合，不等同于完整历史上市和退市全域。幸存者偏差仍然存在，结论必须保守解释。

## 回测结果

裸基线（N=20，周频，10bp，2018-09-04 至 2026-06-03）：

```text
累计收益 128.48%
CAGR 11.26%
最大回撤 -19.84%
夏普 0.82
年化换手 1223.75%
中证转债指数同期年化 7.76%，年化超额 3.50%
```

阶段 3 过滤和缓冲：

```text
20bp 裸基线：CAGR 9.91%，回撤 -20.55%，夏普 0.73
到期≥1年过滤：CAGR 10.58%，回撤 -20.55%，夏普 0.77
推荐过滤组合+缓冲x2：CAGR 9.30%，回撤 -21.13%，夏普 0.72，年换手 743.23%
```

执行成本压力测试：

```text
说明：这里的 10/20/30/50bp 不是单指法定手续费，而是“佣金+交易所规费+买卖价差+冲击成本+拿不到理论成交价”的全口径执行摩擦。
按现行规则，可转债二级市场通常没有印花税；沪深交易所可转债经手费都是成交金额 0.04‰ 双边，真正吃收益的通常是滑点而不是税费。
主策略 baseline_buffer，20bp：CAGR 9.26%，回撤 -20.94%，夏普 0.70，年换手 348.51%
主策略 baseline_buffer，50bp：CAGR 8.12%，回撤 -22.35%，夏普 0.62
主策略 baseline_buffer，动态30/50/80bp：CAGR 8.41%，回撤 -22.33%，夏普 0.64
```

优化候选：

```text
三层组合+层内缓冲，动态30/50/80bp：CAGR 9.92%，回撤 -23.77%，夏普 0.71
layered_vol18_floor70，动态30/50/80bp：CAGR 9.73%，回撤 -21.97%，夏普 0.74
layered_vol18_floor70 OOS：CAGR 11.88%，回撤 -17.90%，夏普 0.85
极防守版 vol12/floor50，动态30/50/80bp：CAGR 8.38%，回撤 -20.00%，夏普 0.74
```

高优先级补测（2026-06-09）：

```text
执行容量约束：50万资金、单券买入/加仓≤前20日均成交额5%，动态滑点 CAGR 5.73%，回撤 -22.88%，夏普 0.52
执行最保守叠加：流动性跳过+最多新增5只+容量上限，动态滑点 CAGR 5.82%，回撤 -23.16%，夏普 0.56
组合集中度：三层单券≤6%，动态滑点 CAGR 8.20%，回撤 -21.91%，夏普 0.70
组合集中度：同正股≤8%，动态滑点 CAGR 7.88%，回撤 -22.79%，夏普 0.67
```

结论：执行容量约束更像压力测试，会显著牺牲收益；同正股集中度约束没有明显改善收益/回撤。当前仍不替换主策略和纸面候选。

## 策略判断

当前不直接上实盘。更准确的判断是：

```text
可以进入纸面模拟和外部模拟盘验证
暂不适合真实资金自动实盘
小资金试运行也需要先完成 2 到 4 周执行日志
```

原因：

```text
1. 回测引擎主要时序问题已修复，但历史数据仍有幸存者偏差。
2. 主策略低换手、规则简单，适合做模拟盘主线。
3. layered_vol18_floor70 风险收益更好，但规则更复杂，需要观察真实换手和滑点。
4. 动态滑点只是成交额 proxy，不能替代真实成交记录。
5. 聚宽外部模拟盘候选池已跑通（final_candidates=310/target_count=20），当前卡在下单环节：
   聚宽对可转债报"开仓数量必须是100的整数倍"、疑似按股票撮合，正用 SECINFO 诊断标的识别情况。
```

### 多腿组合策略 RP_three（2026-06-29 新增候选）

针对"双低夏普已近天花板"的瓶颈，转向组合层研究，跑出一个经 OOS 与稳健性验证、全面优于双低的候选：

```text
RP_three = 风险平价(low_premium 进攻腿 + cb_lowvol 防守腿 + debt_floor 价值腿)
  2026-07-05 真全历史面板口径（935 只券、含全部爆雷券，此前数字作废）：
  全样本 12.1%/-13.7%/夏普 1.41（双低 16.4%/-21.1%/1.21）
  IS 夏普 1.79，OOS 0.96（双低 0.68）；OOS 回撤 -13.7%（双低 -16.0%）
  50bp 成本下 OOS 仍有 0.72（双低 0.47），成本与回撤韧性是它的核心价值
  参数网格无孤峰（OOS [0.84, 1.12]），配比不敏感（等权 1.02 相当）
  配比 (0.145, 0.458, 0.397)：进攻腿真实波动远高于幸存者面板时代的认知
```

诚实边界（2026-07-05 重写）：它的黄金期在 2019~2021（滚动夏普最高 2.34），近年优势
收敛到 1.0~1.3；OOS 领先双低靠的是回撤和成本韧性而非收益。旧的"IS 弱、吃 2023+ regime"
叙事是幸存者面板的假象，已作废。作为与双低【并行】的候选进纸面盘，不无条件替换主策略。
完整研究路径与重校准记录见 `docs/multi_leg_research.md`，策略代码 `src/strategy/multi_leg.py`。

## 图表

![第二层重点优化收益回撤散点](docs/assets/priority_risk_return_2026-06-09.png)

![第三层收益回撤散点](docs/assets/drawdown_risk_return_2026-06-09.png)

![执行成本冲击](docs/assets/execution_cost_impact_2026-06-09.png)

![稳健性收益回撤散点](docs/assets/robustness_risk_return_2026-06-09.png)

![实盘前执行可行性散点](docs/assets/practical_risk_return_2026-06-09.png)

## 模拟盘

本地纸面模拟已跑通两套策略：

```text
baseline_buffer
layered_vol18_floor70
```

当前信号日为 2026-06-09。2026-06-24 例行更新数据后，信号层覆盖度护栏跳过 06-12 ~ 06-24 的新券稀疏尾日，信号日稳定回退到 2026-06-09，本周无新可交易信号日，故未重跑日报和周报：

```text
data/paper/2026-06-24/daily_run.md
data/paper/weekly/2026-05-28_2026-06-03/weekly_report.md
```

外部模拟盘：

```text
platforms/joinquant/baseline_buffer.py       当前唯一推荐复制的主脚本
platforms/joinquant/baseline_buffer_v3.py    历史调试版
platforms/joinquant/baseline_buffer_v4.py    历史调试版
platforms/joinquant/baseline_buffer_v5.py    历史调试版
platforms/joinquant/README.md                聚宽接入说明
```

聚宽当前只用于验证云端定时、可转债候选池、订单和持仓观察，不替代本地研究结果。现在只维护 `platforms/joinquant/baseline_buffer.py` 一个主脚本；v3/v4/v5 只作为历史调试记录。候选池已跑通（`CONVERT_TABLE`、`CANDIDATE_BUILD final_candidates=310`、`TARGET_READY target_count=20`、`ORDER_BUY` 都已出现）；当前卡在下单：聚宽对可转债报“开仓数量必须是100的整数倍”、疑似按股票撮合，已在 `prepare_targets` 加 `SECINFO`（`get_security_info`）诊断标的 type 和交易单位，待用户聚宽端实测后对症修下单取整。详细排错链见 `platforms/joinquant/README.md`。

## 文档索引

```text
docs/data_sources.md              数据源、字段和覆盖率
docs/data_coverage_audit.md       数据覆盖审计
docs/backtest.md                  回测方法和基线结果
docs/enhancements.md              信号增强、下修事件、配比扫描
docs/optimizations.md             多方向优化实验
docs/priority_optimizations.md    第二层重点优化
docs/drawdown_optimizations.md    收益/回撤优化
docs/robustness.md                参数稳健性
docs/practical_optimizations.md   实盘前执行可行性
docs/multi_leg_research.md        多腿组合研究（RP_three：从双低瓶颈到风险平价组合）
docs/charts.md                    图表索引
docs/paper_trading.md             模拟盘环境
docs/superpowers/specs/2026-06-24-strategy-dashboard-design.md  可视化仪表盘设计
platforms/joinquant/README.md     聚宽外部模拟盘
```

## 可视化入口

```text
py -3.14 -B -m src.reports.dashboard   生成 reports/dashboard_<日期>.html（Plotly 交互式单页，离线自包含，全中文）
py -3.14 -B -m src.reports.build_charts  生成 docs/assets 下可提交的 matplotlib 静态图（已中文化）
```

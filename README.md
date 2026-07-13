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

当前纸面盘已接入强赎执行守门：集思录快照与巨潮全市场公告是两条独立发现线路，任一先命中都可禁止新买、让现有持仓进入持续卖出队列；仪表盘展示官方证据。晚间在非交易日也刷新，早晨执行前再次刷新；任一路失败时禁用买单，但保留卖单。当前状态不会倒灌历史回测，详见 `docs/redemption_guard.md`。

2026-07-13 起另有完整公司行为历史侧车：巨潮按关键词覆盖 2018-09-04 至 2026-07-13，落地 10,049 条匹配事件，并可做事件感知回测预览。但正式仪表盘历史主曲线尚未替换，原因是公告正文中的最后交易日、登记日、净兑付金额仍需复核；实时守门只改善当前纸面执行，不能表述成历史回测已经完全覆盖强赎。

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

当前主策略不是裸基线。历史研究信号与现实执行口径分别是：

```text
历史研究/主曲线 = 双低 + 到期过滤 + 正股质量筛(正股<2元剔除) + 缓冲带x2
当前纸面执行 = 上述信号 + 实时强赎守门（风险券禁买、持仓持续退出）
N=20
周度调仓
```

AA- 以下评级、ST 标签和固定流动性阈值不是当前 `baseline_buffer` 的硬过滤。流动性风险在执行层通过成交量容量、停牌、涨跌停和盘口新鲜度约束处理。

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
py -3.14 -B -m src.data.fetch_redemption_announcements # 巨潮全市场公告增量扫描
py -3.14 -B -m src.data.fetch_corporate_action_history --start 2018-09-04 --end 2026-07-13 --chunk-days 180
py -3.14 -B -m src.data.extract_corporate_action_pdf --held-only --since 2026-06-01 --max-docs 40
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
py -3.14 -B -m src.data.fetch_earnings_warning         # 抓业绩预告（供困境筛，无前视困境掩码用）
py -3.14 -B -m src.backtest.run_earnings_distress      # 业绩预告困境筛违约事件研究闸门（诚实证否）
py -3.14 -B -m src.backtest.run_stoploss              # 主策略单券止损实验
py -3.14 -B -m src.backtest.run_corporate_action_audit # 公司行为事件感知预览，不替换正式主曲线
py -3.14 -B -m src.reports.realistic_dashboard        # 10万元现实执行私人预览
py -3.14 -B -m src.reports.build_charts
py -3.14 -B -m src.paper_trading.run_daily --assume-paper-filled --update-positions
py -3.14 -B -m src.paper_trading.evening_loop          # 晚间闭环一条龙（数据/面板/信号/日报/仪表盘）
py -3.14 -B -m src.paper_trading.auto_fills            # 交易日自动记录真实成交价（配计划任务）
py -3.14 -B -m src.paper_trading.auto_fills --repair-last-fallback # 旧 last@ 回退价改 REVIEW_ONLY
py -3.14 -B -m src.paper_trading.realistic_account --enforce-redemption-as-of 2026-07-12 # 只同步风险订单，不成交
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

最近更新：2026-07-12。

已完成：

```text
阶段 1 数据层（2026-07-05 起为真全历史面板：935 只券含全部退市与爆雷券，零遗漏对账）
阶段 2 基线回测
阶段 3 风控过滤（到期过滤已经真全域消融重估：仅在缓冲带配置下有效，主策略配置维持）
阶段 4 信号增强、下修事件、双低配比扫描
阶段 4C 多腿组合研究（RP_three 风险平价组合，与双低并行候选）
阶段 5 前置成本/滑点压力测试
多方向优化、第二层重点优化、第三层收益/回撤优化、参数稳健性检查
实盘前执行可行性统一实验、高优先级执行/数据/组合优化补测
纸面模拟日报、周报、可视化仪表盘、聚宽外部模拟盘脚本
四次代码审查（2026-07-03、2026-07-05、2026-07-10、2026-07-12）；最新一轮修复强赎发现、数据完整性和报告口径，全仓 259 项测试通过
```

近期里程碑：

```text
2026-07-05 真全历史面板：旧面板只回溯当前可交易券，2019 年中横截面仅剩 1 只券，且活到今天的
  老券恰是输家、强赎退市的赢家全缺席，早年数字被系统性压低。回补 696 只退市券后
  逐只对账零遗漏，全部回测结论按新面板重校准，旧幸存者面板数字作废。
2026-07-05 第二次全仓库逐行审查：确认并修复 33 处缺陷，最重要的三个是基准指数缓存永久冻结
  （超额对比失真）、引擎权重模式按当日分数误卖护栏持仓、下修次数信号前视。
  修复经对照实验验证对已发布数字零漂移；受影响研究脚本全部重跑。
2026-07-08 执行证据期第一份周报：CB_AutoFills 与 CB_EveningLoop 已注册并实际跑通，纸面盘推进到
  2026-07-07，成交台账已有 81 笔 FILLED。修复旧持仓在信号日缺面板行时 planned_price 为空的问题，
  用信号日前最近有效面板价补计划价，并让 auto_fills 跳过缺计划价的待成交行。第一份周报已生成：
  data/paper/weekly/2026-07-01_2026-07-07/weekly_report.md。
2026-07-10 增量审查：修复现实历史回测余单重调全组合、开盘偷看当日完整成交量、纸面账户先出
  信号后处理公司行为、缺价持仓卖单消失、止损实验未真正接涨跌停表等问题，并加固网络重试、
  现实订单侧车恢复、公司行为去重和超额权重归一化。详见 docs/audit_2026-07-10.md。
2026-07-11 强赎执行守门首版：集思录发现、巨潮核验、现实账户生成版本化退出单，仪表盘展示证据。
  首版当时全量测试 228 项通过；这是时点记录，不代表后续安全修复的测试结果。
2026-07-12 全仓审计收尾：CNInfo 改为独立全市场增量发现并记录连续覆盖；JSL/东财/双低面板加入
  塌缩保护；失败关闭、非交易日刷新、持续退出和移除自动 OPEN 倒填全部落地。真实 bootstrap 后发现
  三只 RP_three 到期持仓，已按官方个人税后金额入账并移除。新版仪表盘已生成，全仓 259 项测试通过。
  完整问题—修复—验证对照见 docs/audit_2026-07-12.md。
2026-07-13 公司行为和执行真实性补齐：巨潮公司行为历史覆盖 2018-09-04 至 2026-07-13，13,137 条原始公告中匹配
  10,049 条事件；引擎可选接入正式赎回/到期等事件，信号后下一交易日退出，并可按官方现金事件清算。
  自动成交进一步收紧为只认买一/卖一：盘口缺失、交叉、陈旧或全源陈旧都不成交；旧 4 笔 `AUTO_SPOT(last@...)`
  已改为 `REVIEW_ONLY`，周报和滑点校准排除这类审计行。详见 docs/audit_2026-07-13.md 和 docs/corporate_action_history.md。
```

## 可视化仪表盘

```text
入口    py -3.14 -B -m src.reports.dashboard
产物    reports/dashboard_<日期>.html（Plotly 交互式单页，双击浏览器打开，离线自包含）
内容    历史净值/回撤/分年收益/风险收益散点 + 四套可执行纸面账户卡片、实际张数持仓、迁移后净值 + 旧权重 P&L 审计参照
交互    悬停看数值、框选缩放、图例点击开关曲线
数据流  回测实时调 runner.run_cb_backtest；模拟盘优先读 *_realistic.csv 实际账户账本，旧 orders/positions/paper_nav 只作历史参照
口径    上方历史回测曲线只展示已接入实时回测采集的策略；下方持仓区展示四套纸面跟踪策略，所以 layered_vol18_floor70 和 dl_dv_blend 可能只在持仓/Paper NAV 区出现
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
展示    仪表盘优先显示 Executable Paper Account NAV 和实际张数持仓；旧 Paper NAV 与区间 P&L 保留为审计参照
诚实边界 口径A/B仍是旧权重盯市估算；2026-07-09 起另有整手、现金、费用、成交量和余单约束的可执行账户，但仍不是券商真实回报
```


### 可执行纸面账户（2026-07-09 起）

`src/paper_trading/realistic_account.py` 从迁移日开始旁路维护真实张数和现金，不改写旧历史：

```text
初始资金  每个策略 100,000 元
最小单位  10 张整手，目标张数向下取整
执行纪律  每日更新数据和盯市，但只在每周最后交易日冻结调仓信号，下一交易日执行；同策略卖出优先，买入不得透支现金
成交价格  09:35 实时窗口买取卖一/卖取买一；盘口缺失、交叉或陈旧不成交；错过窗口不再用今开价倒填历史成交
流动性    常规 ±20% 涨跌停检查；最多吃实时累计成交量 1%；无量不成交
未成交    普通余单次一交易日重试一次，第二次仍失败留 FAILED；强赎/到期退出持续保留到成交、持仓归零或风险解除
风险守门  非交易日晚间也刷新；早晨执行前再刷新，刷新失败时全部 BUY 禁用，SELL 仍可继续
盯市      晚间先应用公司行为、再按最新面板收盘价盯市，随后才让周度信号读取账户状态
公司行为  只按 corporate_actions_realistic.csv 的显式净回收事件入账；event_id 防重复，不从缺价自动猜违约
费用      成交金额万分之 2.6
```

迁移快照显示，整手约束下 `baseline_buffer` 实际投入约 83,686 元、现金约 16,314 元；`rp_three` 因许多小权重不足一手，实际投入约 64,413 元、现金约 35,587 元。复杂分散策略在 10 万元资金量下的现金拖累现在会真实留在账户里，不再归一化成满仓。
## 数据口径

2026-07-03 数据状态（真全历史口径）：

```text
最新全域快照：1030 只（零遗漏对账：935 只入面板 + 77 只窗口外归档 + 18 只无公开行情）
当前可交易口径：334 只
历史双低面板：935 只，2018-09-04 至 2026-07-03，主口径溢价率覆盖逐年 100%
最新日横截面：306 只券，premium/bond_floor 306/306 满格
覆盖率：转债日线 318/334（95.21%），正股 331/334（99.1%），双低面板 314/334（94.01%）
```

限制：残余盲区只剩定向私募券（无公开行情，非可投资域）与当周新发待上市券
（日常抓取自动补齐）。2026-07-05 前的旧面板存在严重幸存者偏差（2019 年中横截面
仅 1 只券），基于旧面板的历史报告数字均已声明作废，以真全历史口径为准。

## 回测结果

以下全部为 2026-07-05 真全历史面板口径（2018-09-04 至 2026-07-03，含全部退市与
爆雷券）。此前 README 里基于幸存者面板的数字（如裸基线 11.26%/0.82）作废，
仅在 Git 历史中留档。换手率口径统一为买+卖合计（全换仓一次约 200%）。

历史主曲线中的 baseline_buffer（双低 + 到期过滤 + **正股质量筛(正股<2元)** + 缓冲带x2，
N=20 周度，10bp 主口径。正股质量筛 2026-07-05 起纳入，见下"防爆雷实验"；该曲线尚无强赎公告事件时间线）：

```text
CAGR 19.11%，最大回撤 -16.61%，夏普 1.47
年化换手 852%（买+卖合计），对中证转债超额年化 11.41%
2023 修正到 +0.4%（原 -5.6%，正股质量筛把搜特爆雷排除）；2025 仍 +11.9% 对指数 +18.7%
  （股性大年，双低偏债的结构性取舍，非 bug）
```

（纳入正股质量筛前的口径为 CAGR 18.51%/夏普 1.37/回撤 -18.62%，Git 历史留档。）

20bp 研究口径与候选对比：

```text
基线（到期过滤+缓冲x2）：CAGR 17.52%，回撤 -19.84%，夏普 1.30
三层组合+层内缓冲：CAGR 17.71%，回撤 -20.20%，夏普 1.20（相对优势基本消失，候选地位待重估）
```

执行成本压力测试（动态 30/50/80bp 流动性分档滑点，全口径执行摩擦）：

```text
说明：这里的 bp 不是单指法定手续费，而是"佣金+交易所规费+买卖价差+冲击成本"的
全口径执行摩擦。可转债二级市场免印花税，真正吃收益的通常是滑点。
主策略 baseline_buffer 动态滑点：CAGR 15.23%，回撤 -22.17%，夏普 1.15
实盘前统一实验（24 个执行/监控/组合约束变体）中没有变体在动态滑点下超过主策略，
详见 docs/practical_optimizations.md。
```

阶段 3 过滤结论在真全域上的重估（2026-07-05 消融实验，已完成）：

```text
单独口径（无缓冲）：到期过滤无边际甚至微负（15.37/1.11 对无过滤 15.65/1.13，20bp）
组合口径（主策略配置 缓冲x2）：到期过滤四档成本一致为正，OOS 夏普边际 +0.13~+0.14
机制：无缓冲时年化换手约 2250%，过滤价值被换手噪音淹没；缓冲带压低换手后
"不让临期弱券赖在组合里"的价值才显现。主策略配置维持不变，且在 8 个消融变体中
主口径与动态滑点下夏普均为最高。详见 docs/maturity_buffer_ablation.md。
```

跑输年归因（2026-07-05，真全域）：双低策略只有两个跑输年，且都是可解释的：

```text
2023（-5.59% 对指数 -0.5%）：几乎全来自 128100 搜特一只券爆雷。引擎反事实剔除它，
  2023 从 -5.59% 变 +1.31%、全样本 CAGR 升到 19.37%。是单点信用事件，非策略性缺陷。
2025（+10.33% 对 +18.7%）：股性大年，策略持仓偏债性/低估，够不到高转股价值强股性券的
  beta。这是双低"换回撤保护"的结构性取舍，非 bug。
```

防爆雷实验（docs/tail_credit_guard.md，一个真信号）：为防单券爆雷做了完全消融，
并把全部 935 只券的正股日线补齐到 100% 覆盖（真实抓取，含退市正股）：

```text
证伪：价格类前置信号全废（conv_value 速度/债价速度/因果下修计数），搜特崩塌太快，
  任何速度信号只截尾+误杀反弹券+牛年大让利+OOS 夏普降，与已否决的债底破位同病。
真信号：正股质量筛（正股 close<2 元剔除），不预测崩塌时点，而是永久回避低价正股对应
  的信用尾部券（搜特型爆雷都走"正股先仙股化→面值退市→转债归零"，搜于特正股 2020 年
  就<2 元，早三年即排除）。全窗口只剔约 18 只、日均 4 只，几乎不误伤主流券。
  10bp 主口径实测：CAGR 18.51→19.11、夏普 1.37→1.47、回撤 -18.62→-16.61、
  OOS 夏普 0.77→1.06，2023/2024/2025 三年收益全升。**2026-07-05 已正式纳入主策略**
  baseline_buffer（filters.main_strategy_eligible），纸面盘选券与仪表盘回测同步更新。
  边界：只防仙股化型爆雷，不覆盖高价强赎踩踏/流动性挤兑/突发违约。
```

因子扫描（docs/factor_scan_2026-07.md）：

```text
amplitude 低振幅腿：单腿 OOS 夏普 1.14（防御画像好），但与 cb_lowvol 周收益相关 0.89
  （同属低波家族），作独立腿增量有限；作 cb_lowvol 防御 sleeve 搭档抬样本外夏普 +0.15。
  已入 signal_lab 腿库，未改在用组合默认配置。
stk_mom 正股动量第四腿（RP_four）：reject。OOS 夏普不升反降（-0.11），收益全集中在
  2025/2026 股性年、其余年负贡献，单一 regime 依赖。归档为负面结论。
```

## 前沿外推的诚实结论（2026-07-06）

一个更贪心的问题：能不能同时把年化和夏普都往上推，也就是把整条效率前沿往外顶，而不只是在收益和安全之间滑动。三路真实回测加一个完整数据工程给出的诚实结论是：现有数据里没有能同时干净抬高年化和夏普的策略变更，唯一不牺牲夏普就能抬净年化的杠杆是压低真实执行成本。详见 `docs/factor_scan_2026-07.md` 第五到七节。

```text
① 事件 alpha 与深度价值：改进下修腿、强赎博弈腿均 reject；发现深度价值篮子是比 RP_three
  更优的防御 blend，但仍是"抬夏普不抬全样本年化"的滑块，不是两个都涨。
② 信用尾部扩展 8 变体全 reject：正股质量筛已吃尽廉价的"移除亏损"alpha。
③ 执行成本是唯一真杠杆：每 10bp 单边约等于 1pp 净年化，真实滑点压到 10 到 20bp 值 +1 到 3pp、
  零策略风险。所以执行证据期最该盯真实滑点，而不是新增策略。
```

业绩预告困境筛：一个做到闸门、诚实证否的大工程。为检验"用正股基本面识别非仙股型信用尾部"这个唯一还没试过的方向，做了完整数据工程，最后在违约事件研究这道闸门上诚实证否，省下了完整回测：

```text
数据：akshare 抓 2017 到 2026 全部 38 个报告期的业绩预告（22292 条困境事件、2928 只正股，
  零失败），带公告日期，可 lag 到披露日做到逐时点无前视（filters.earnings_distress_mask，
  与正股质量筛同构、不需事件驱动引擎）。
闸门：run_earnings_distress.py 先做违约事件研究，验证困境券之后是否真的显著跑输。
结论：困境券跌破 80 的尾部率是干净券的 3 到 5 倍（信号抓到了真实尾部风险），但均值前瞻
  收益在 60/120/250 交易日全都更高。剔除困境券是削尾同时让利，又一个防御滑块，够不到
  "同时抬年化和夏普"，做到闸门就诚实收手，没有为正面交代硬跑完整回测。
对抗核实：修掉前瞻收益里"退市券被静默丢弃"的幸存者偏差后结论没翻反而更硬，另做均值 vs
  中位、新鲜 vs 陈旧困境两重检查。基础设施留档不删。
```

这个负面结论正是本项目的立身之处：卖点是研究纪律和可复现，不是漂亮曲线。数据能无前视拿到、信号也真实，但它推不动前沿，就如实说推不动，而不是包装成增量。

## 策略判断

止损实验（2026-07-08，2026-07-10 修正执行口径重跑）：主策略单券追踪止损已真正接入日线涨跌停近似并跑完 8%/10%/15% 三档。8% 和 10% 显著变差；15% 只小幅降低全样本回撤，但 CAGR、夏普和 OOS 夏普都低于无止损。结论仍是不把价格止损并入 baseline_buffer，详见 `docs/stoploss.md`。

现实执行实验（2026-07-09，2026-07-10 审查重跑）：在独立私人预览中加入10万元整手、信号日冻结、先卖后买、现金约束、12bp滑点、上一交易日成交量1%容量、仅未解决券重试和困境终值压力情景。研究口径与现实口径分别为 CAGR 18.48%→14.21%、回撤 -16.61%→-18.93%、夏普 1.42→1.10；成交率93.99%。暂不替换正式仪表盘，详见 `docs/realistic_backtest.md`。

当前不直接上实盘。更准确的判断是：

```text
可以进入纸面模拟和外部模拟盘验证
暂不适合真实资金自动实盘
小资金试运行也需要先完成 2 到 4 周执行日志
```

原因：

```text
1. 回测引擎已做到跨进程逐位可复现，数据为真全历史口径，但主策略年化换手 852% 意味着
   执行成本敏感度高，必须先积累真实成交与滑点证据。
2. 主策略规则简单、成本韧性最好，适合做模拟盘主线。
3. layered_vol18_floor70 在真全域口径下相对优势基本消失，候选地位待重估。
4. 动态滑点只是成交额 proxy，不能替代真实成交记录。
5. 聚宽外部模拟盘：候选池链路稳定（final_candidates=310/target_count=20），但 2026-07-06
   两轮实测（分钟级 + 天级复测）证实聚宽回测引擎无可转债行情数据，一切可转债订单被判
   "今日停牌"拒单，属平台能力边界。聚宽已降级为云端候选池对照（脚本 diagnostic_only
   默认开、不发单），执行证据全部走本地手工记录（prepare_fills）。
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

以下图表为 2026-07-05 真全历史面板口径（S/E/P 编号映射见 `docs/charts.md`）：

![第二层重点优化收益回撤散点](docs/assets/priority_risk_return_2026-07-05.png)

![第三层收益回撤散点](docs/assets/drawdown_risk_return_2026-07-05.png)

![执行成本冲击](docs/assets/execution_cost_impact_2026-07-05.png)

![稳健性收益回撤散点](docs/assets/robustness_risk_return_2026-07-05.png)

![实盘前执行可行性散点](docs/assets/practical_risk_return_2026-07-05.png)

## 模拟盘

本地纸面模拟并行跟踪四套策略：

```text
baseline_buffer          主策略：双低 + 到期过滤 + 正股质量筛(<2元) + 缓冲带x2；当前执行再加实时强赎守门
layered_vol18_floor70    优化候选（真全域口径下候选地位待重估）
rp_three                 组合候选：风险平价三腿组合（配比 0.145/0.458/0.397）
dl_dv_blend              防御 blend 候选：双低50% + 深度价值篮子50%（2026-07-05，见下）
```

防御 blend 候选（docs/factor_scan_2026-07.md 第四、五节，run_main_combo）：组合层实测发现
加防御腿能全面改善风险指标但一律以降收益为代价，是"用收益换安全"的滑块、无免费午餐。
最优防御档是**双低50% + 深度价值篮子50%**（低转股价值+价贴债底，signals.deep_value_signal），
真全域 20bp 全 14.5/夏普1.40、样本外夏普 1.01、50bp 样本外 0.80，全面优于早先的 RP_three 版。
已做成 dl_dv_blend 候选并行跟踪，**不替换主策略**，主偏进攻、blend 偏防御，由真实表现决定。

当前最新有效周度信号目录为 2026-07-10；四套策略的新信号、日报、整手订单和仪表盘由 run_daily/auto_fills 闭环产出。晚间任务每日更新数据和盯市，但只在每周最后交易日冻结新订单：

```text
data/paper/2026-07-10/daily_run.md
data/paper/weekly/2026-07-01_2026-07-07/weekly_report.md
```

日报含 Regime 信号灯小节（仅记录 regime 轨迹，其历史结论已在真全历史面板重校准中
作废并降级，不用于任何调仓判断）。

执行证据期的真实成交价记录已自动化（2026-07-06 起）：`auto_fills` 在交易日 09:35 由
Windows 计划任务触发，自动抓实时盘口（买单取卖一、卖单取买一）写进 `data/paper/trades.csv`。
自动延迟 OPEN 倒填已移除：错过实时窗口就如实保留未成交，不拿已经发生的今开价补造一笔事后成交。
实时表短暂断流会自动重试；SPOT 的 ticktime 缺失、早于 09:25、晚于运行时刻或距离运行时刻超过 5 分钟时按陈旧快照拒绝，
盘口缺失、买卖盘交叉或只能拿到最新成交价时也不成交，避免把昨收残留同时写进旧证据台账和现实账户。早晨成交前刷新强赎守门，刷新失败时买单全部停用、卖单仍可继续；晚间即使是非交易日也先刷新强赎证据，交易日才继续公司行为、盯市和信号链路。
`weekly_report` 与不带 `--assume-paper-filled` 的 `review_daily` 直接出真实滑点分布。
截至 2026-07-08，成交台账已有 81 笔 FILLED。第一份周报覆盖 2026-07-01 至 2026-07-07，
四套策略累计计划换手分别为 baseline 20.00%、layered 58.50%、rp_three 66.37%、dl_dv_blend 60.00%。
历史台账里 113644 艾迪转债的 4 笔 planned_price 空洞已按最近有效面板价 147.219 修补，
并加回归测试防止再次入账不可计算滑点的成交行。手工例外（长期停牌标 SKIPPED、补正）用
`prepare_fills`（详见 `docs/paper_trading.md` 的“如何看到真实滑点”一节）。

外部模拟盘：

```text
platforms/joinquant/baseline_buffer.py       当前唯一推荐复制的主脚本
platforms/joinquant/baseline_buffer_v3.py    历史调试版
platforms/joinquant/baseline_buffer_v4.py    历史调试版
platforms/joinquant/baseline_buffer_v5.py    历史调试版
platforms/joinquant/README.md                聚宽接入说明
```

聚宽的角色在 2026-07-06 收缩为云端候选池对照：候选池链路一直稳定（`CONVERT_TABLE`、`CANDIDATE_BUILD final_candidates=310`、`TARGET_READY target_count=20`），但两轮实测（分钟级 SECINFO 诊断 + 天级 1000 万资金复测）证实聚宽回测引擎无可转债行情数据，一切可转债订单被判"今日停牌"拒单，属平台能力边界、非本方代码问题。脚本 `baseline_buffer.py` 现默认 `diagnostic_only=True`，只产出候选池与目标日志用于和本地信号交叉核对，不再发单；v3/v4/v5 只作为历史调试记录。执行证据全部走本地手工记录（`prepare_fills`）。完整两轮排错链与实测日志结论见 `platforms/joinquant/README.md`。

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
docs/maturity_buffer_ablation.md  到期过滤×缓冲带真全域消融（阶段 3 结论重估）
docs/tail_credit_guard.md         信用尾部/防爆雷：正股质量筛（唯一通过判据的手段）
docs/factor_scan_2026-07.md       因子扫描 + 前沿外推诚实结论（含业绩预告困境筛大工程到闸门证否）
docs/stoploss.md                  主策略单券止损实验（2026-07-08，结论为不纳入主策略）
docs/audit_2026-07-10.md          上次大审查后增量代码审查、问题清单与修复边界
docs/audit_2026-07-13.md          公司行为历史侧车与盘口成交真实性补齐
docs/realistic_backtest.md        10万元现实执行实验与私人预览仪表盘口径
docs/corporate_action_history.md  巨潮历史公司行为侧车、PDF 解析和事件感知预览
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

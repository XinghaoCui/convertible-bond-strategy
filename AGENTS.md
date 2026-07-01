# AGENTS.md

本文件是这个仓库的工作交接基准。无论是人还是 AI agent，开工前先读它，收工后更新它。读完你应该清楚四件事：这个项目在做什么、已经做到哪一步、下一步做什么、改完之后该把状态写回哪里。

> 阅读顺序：先读本文件第 1 到第 6 节建立全局，再看第 7 节"当前状态"确认接力点，最后按第 9 节的协议干活和回写。

---

## 1. 项目是什么

研究并验证一套面向小资金的 A 股可转债轮动策略。第一版基线用双低轮动，后续在数据、回测、风控、模拟盘逐层验证通过后，再决定是否上增强规则。

目标不是承诺稳定盈利，真实市场没有这种保证。要交付的是一套正期望、低回撤、可监控、可复盘的策略，并让小资金发挥自己的结构性优势：容量要求低、调仓冲击小、能进大资金进不去的小盘转债。

衡量成败的标准是流程的可信度，不是某一次回测曲线好不好看。

---

## 2. 策略核心

可转债同时有债性和股性。价格越接近面值越像债，下行保护越强；转股溢价率越低越像股，向上弹性越大。双低策略找的是这两个特征同时偏低的标的。

双低分：

```text
double_low_score = bond_price + 100 * conversion_premium_rate
```

分数越低越靠前。基础规则：

```text
每周或每月最后一个交易日重新打分
剔除高风险标的（见下方过滤）
取双低分最低的 N 只，等权持有
下一个调仓日重排、换仓
```

第一轮参数扫描：`N = 10, 20, 30, 50`，周度和月度都测。

风险过滤（基线就要有的硬过滤）：

```text
已公告强赎，或距强赎触发条件不足约 10% 的转债
评级 AA- 以下
距到期不足 1 年
正股 ST，或正股价过低（面值退市风险）
日均成交额过低，流动性不足
```

收益来源（要能说清，这是策略立足点）：

```text
行为偏差：散户偏好高弹性高溢价的有故事转债，便宜平淡的双低券长期被低估
结构性限制：公募有规模和投资范围约束，进不了小盘双低券，给小资金留出空间
票息：持有期每年 0.5%~3% 的票息叠加权益收益
强赎博弈：上市公司有促转股动机，部分低估券在强赎前已吃到一段上涨
```

策略的完整推演、面试级问答和概念详解，不放本仓库（见第 11 节）。

---

## 3. 仓库结构与约定

```text
02_strategy_repo/
  AGENTS.md          本文件，工作交接基准
  README.md          项目对外说明
  docs/              策略说明与研究记录
    strategy_brief.md
    git_setup.md
  src/               代码，按数据 / 信号 / 回测 / 风控 / 报告分模块
  platforms/         外部平台策略脚本（如聚宽模拟盘）
  data/              本地数据，默认不提交（见 .gitignore）
  reports/           回测图表与阶段报告，默认不提交
  notebooks/         临时研究 notebook
```

约定：

```text
数据和大文件不进 Git，只进 data/ 和 reports/，由 .gitignore 兜底
代码放 src/，notebook 只用来探索，结论要沉淀回 src/ 或 docs/
模块命名用英文小写下划线，文档用中文，技术名词保留英文
每个回测脚本都要能从仓库根一行命令复现，不依赖手工状态
不把 API key、账户、私人路径写进仓库
```

---

## 4. 环境

```text
Python 3.14
已确认安装：akshare 1.18.63, pandas 3.0.3, numpy 2.4.6, matplotlib 3.10.9
回测全套依赖已就绪，可以直接开始拉数据和写回测
```

数据源优先级：

```text
akshare      免费，先跑通全流程
集思录        补双低、强赎、溢价率等字段
巨潮资讯      补公告事件
宁稳网        交叉校验
```

新增依赖前先确认本机已装，避免回测脚本在别人机器上跑不起来。

---

## 5. 路线图

```text
阶段 0  建项目骨架            已完成
阶段 1  数据打通              已完成（全市场列表 + 日线面板 + 历史双低面板 + 三份质量报告）
阶段 2  基线回测              已完成（无泄漏引擎 + 基线 + 参数扫描 + 基准对比）
阶段 3  风险过滤器            已完成（逐个评估，发现多数过滤无效，仅到期+缓冲带有用）
阶段 4  增强策略              已完成（小盘/zscore/择时均未通过样本外验证，基线稳健难超越）
阶段 4C 多腿组合（2026-06-29）已完成（诊断→信号腿实验室→组合验证→稳健性，跑出 RP_three
        风险平价组合：OOS 夏普 1.21 vs 双低 0.71、回撤 -12.6% vs -15.3%、50bp 韧性更好，
        参数/配比均不敏感；作为与双低并行候选，因 IS 偏弱/regime 依赖不无条件替换）
阶段 5  模拟盘与实盘准备      进行中（已完成执行成本压力测试、纸面信号、复盘闭环、每日入口、周报入口和聚宽外部模拟盘脚本；下一步在聚宽创建模拟交易并记录执行表现）
```

各阶段要点：

```text
阶段 1  拉转债列表、转债日线、正股日线，整理转股价/评级/到期/余额/强赎状态，
        存本地 parquet 或 CSV，出一份数据质量检查（缺失、重复、异常价格）
阶段 2  最简版本无复杂风控，扫 N 和调仓频率，交易成本测 5/10/20bp 三档，
        基准用中证转债指数，必须防未来函数、防幸存者偏差，回撤换手都要报
阶段 3  过滤器逐个加，每加一个单独对比对收益/回撤/换手/持仓数的影响
阶段 4  双低分 zscore 化、YTM、正股质量、市场温度、趋势保护，每次只改一个变量
阶段 5  每日候选池、强赎监控、调仓订单、滑点记录，模拟盘跑 2~4 周再谈实盘
```

阶段 2 的回测纪律是底线，下面单列。

---

## 6. 工作纪律

回测最容易骗自己，以下是硬规矩：

```text
无未来函数      第 t 天的双低分只能用 ≤ t 收盘的数据，调仓在 t+1 开盘后执行
防幸存者偏差    免费接口默认只给现存转债，退市券缺失会让回测虚高，结论要保守
强赎要处理      停牌、退市、强赎、缺失行情都要在回测里有明确处理，不能装作没有
报全口径        不能只报年化，必须连回撤、夏普、Calmar、换手、分年份一起报
一次一变量      调参数时每次只动一个，先看样本外，别追漂亮的样本内曲线
先记录后修改    每次改规则或参数，先写清原因、验证方法、可能的副作用，再动手
```

---

## 7. 当前状态

> 这一节是活的。每次开工读它确认接力点，收工按第 9 节回写。最近更新：2026-07-01。

## 2026-07-01 layered 单券超配 bug 修复 + 持仓调整增强研究接力点（最新）

```text
本轮做了三件事：修一个真 bug、把 RP_three 接进纸面持仓、系统证伪"调整持仓能增强"。

1. 修 layered 单券超配 bug（引擎层+信号层双重护栏）：
   根因（源头数据核验，非推测）：premium_em_pct/conv_value_em/bond_floor 三字段来自东财
   价值序列、更新滞后价格面板约两周。06-04 覆盖 317/317，06-12 起塌缩到仅剩 1 只新券
   123271。layered 的 def 层(依赖 premium/floor)、aggr 层(依赖 premium/conv_value)
   dropna 后候选池坍缩到 123271，两层权重全砸它 → 单券 37%（实测 positions.csv 已中招）。
   同类病 06-17/06-24/06-29 犯过三次，rp_three 06-29 已加 _rp_three_signal_date 护栏，
   但 layered 系列漏了。修法（defense-in-depth，走 TDD 先写失败测试）：
     - src/backtest/portfolio.py::topn_weights 加 coverage_floor 护栏（护 rp_three 回测路径）
     - run_drawdown_optimizations.py::_layered_weights_buffered 每层加同构护栏（护 layered）
   护栏逻辑：某腿/层当日有效券数骤降到近 20 日常态×0.6 以下 → 判定字段塌缩，维持上期持仓
   不重选，且不用塌缩日稀疏计数污染常态基线。新增 2 个 guard 测试。全套 56→58 全过。
   端到端：修复后 layered 06-12~24 从"13 只/单券 40%"恢复为"20 只/最大 8.1%"。

2. 纸面盘重建 + RP_three 接入：用修好引擎跑 run_daily --fresh-start --update-positions，
   positions.csv 重建三套（原文件已备份 positions_backup_before_fix.csv）：
     baseline_buffer 20 只/最大 5.0%；layered_vol18_floor70 20 只/最大 8.1%（原 37% 已修）；
     rp_three 48 只/最大 3.6%（新接入，因 premium/floor 护栏信号日回退到字段完整的 06-04）。
   仪表盘已重建(dashboard_2026-07-01.html)并用 Edge headless 真渲染验证（非白屏，非白像素 45%）。

3. 持仓调整型增强研究（回应"能否通过调整持仓增强"）——两方向均负面，有数据支撑：
   方向1 baseline 券间配权（src/backtest/run_holding_weight_study.py，同一批选券只改配权）：
     等权(OOS夏普0.71) > 反波动0.63 > 双低分梯度0.61；梯度全样本CAGR高但OOS回撤爆到-22%、
     50bp崩到0.35（过拟合）；单券封顶8%对20只等权无触发。等权即最优。
   方向2 rp_three 动态腿间配比（src/backtest/run_rp_dynamic_tilt.py，regime灯调进攻/防守腿）：
     静态风险平价OOS夏普1.25；顺势(绿灯加进攻)1.03明显做反（印证信号灯当开关会做反）；
     逆势1.27仅超0.02（噪音级，在±30%扰动带宽内）且回撤反恶化到-14.3%、50bp更差。静态即最优。
   合流结论：两套策略在"配权/配比"层都到顶。增量若还在，只在选券信号或组合结构层，不在配权层。
   沉淀：docs/holding_weight_study.md + 2 个研究脚本 + 8 个新单测。全套 58→66 全过。
   小白讲解：00_私人学习/17_三层组合和为什么调仓花样都没用.md（已过零破折号自查）。

下一步优先级：
  1. 日常闭环照常：fetch_daily → run_daily（信号+日报+仪表盘自动刷新），积累纸面成交/滑点。
  2. 若继续找增量，只在选券信号或组合结构层探索，配权层已证伪封板。
  3. 聚宽外部模拟盘下单仍卡 SECINFO 诊断（只能用户操作，见下方历史接力点）。
```

## 2026-06-29 多腿组合策略 RP_three 研究接力点

```text
背景：用户指出双低策略表现不好（夏普低、回撤高），要求"所有方向都试、最严谨贴近实战"。
转向组合层研究，四步走（脚本均可一行复现，全走真实引擎、IS≤2022/OOS≥2023、20/50bp）：

  1. run_diagnosis 诊断：验证"组合分散"前提。
     - 双低 vs 债底相关性 0.91（偏高）→ 两腿吃同一 beta，分散增量有限，原 A 方向降级。
     - 意外：债底防御腿(低 bond_price/bond_floor)单因子 OOS 夏普 0.92 > 双低 0.69。
  2. run_signal_lab 信号腿实验室：8 条腿单测 + 相关性矩阵。
     - low_premium 纯低溢价 OOS 夏普 1.13 最强但回撤 -31.5%（进攻腿）。
     - cb_lowvol 转债低波 OOS 回撤仅 -6.8%、夏普 0.99（防守腿）。
     - 关键：low_premium 与 cb_lowvol 相关性 0.71，进攻+防守互补，才是真分散机会。
  3. run_portfolio_combo 组合验证：topn_weights+combine_weights 合成逐日目标权重走引擎一次
     （守铁律不做净值事后混合）；风险平价配比用 IS 段波动倒数估、固定全程，OOS 真样本外。
     - RP_three = 风险平价(low_premium+cb_lowvol+debt_floor)：全样本 0.82/OOS 1.21/回撤-12.6%，
       50bp OOS 1.06，全面优于双低(0.66/0.71/-15.3%/0.59)。加动量腿反而变差，剔除。
  4. run_rp_robustness 稳健性：16 个 N×buffer 组合 OOS 夏普全 [1.0,1.23]；±30% 配比扰动
     OOS 夏普 std 仅 0.011；分年几乎每年不输双低；滚动 3 年窗口近年走强(2024-26: 1.43)。

成果沉淀（不只研究脚本）：
  - src/strategy/multi_leg.py：RP_three 正式策略模块（leg_signals/risk_parity_coeffs/
    build_rp_three_weights），含完整研究注释和诚实边界。
  - tests/test_multi_leg.py：5 个单测（风险平价配比/IS无前视/权重合法）。全套 40→45 全过。
  - docs/multi_leg_research.md：完整研究记录（对外）。
  - 4 个研究脚本 run_diagnosis/run_signal_lab/run_portfolio_combo/run_rp_robustness。

诚实边界（必须随策略一起讲，不许藏）：
  - IS 段夏普仅 0.58、2018-2022 滚动窗口偏弱(0.2~0.6)，OOS 高夏普部分吃 2023+ 低溢价/低波 regime。
  - 作为与双低【并行】的候选进纸面盘，不无条件替换主策略。
  - low_premium 单腿回撤 -31%，组合靠 cb_lowvol 防守压回撤；若低波因子失效，回撤控制会退化。

下一步优先级：
  1. 把 RP_three 接进纸面盘（generate_signals 增加该策略），与 baseline_buffer/
     layered_vol18_floor70 并行跟踪真实信号与执行。【已完成 2026-06-29：rp_three 已接入
     generate_signals/run_daily，并修掉 premium/floor 字段滞后导致的单券超配假信号】
  2. 仪表盘加 RP_three 净值/回撤对比（dashboard collect_optimizations 可纳入）。
     【已完成 2026-06-29：dashboard collect_backtest 现叠加 RP_three 净值，净值曲线+回撤水位
     图均双策略对比，浏览器实测渲染通过】
  3. 聚宽侧 SECINFO 诊断（见下一条接力点，只能用户操作）。
  4. 若继续研究：cb_lowvol 防守腿的稳健性（不同波动窗口）、low_premium 回撤的尾部风险刻画。
     【cb_lowvol 窗口稳健性已完成 2026-06-30：新增 src/backtest/run_lowvol_robustness.py，
       把低波窗口在 {20,40,60,90,120} 天扫一遍（其余两腿不动、每窗各自重估风险平价配比）。
       主证据=单腿 cb_lowvol OOS 回撤跨 5 个窗口始终 [-7.45%,-5.64%]，远小于 low_premium 单腿 -31%，
       证明"低波抗跌"是因子本身性质、不靠 60 这个数字；且 60 非最优窗口（120 天组合 OOS 1.25 更好、
       60 居中），过拟合嫌疑低。组合层带宽仅 0.04 但因低波腿仅占 ~35%、另两腿全程不变被主导，
       列为辅证不当主证。结论：防守力不依赖窗口选择，"换窗口就失效"这个窄担忧可排除；
       "低波因子层面失效则回撤退化"的 regime 风险仍成立。报告 reports/lowvol_robustness.md/.json。
       45 个单测仍全过（研究脚本按惯例不配单测，靠一行可复现）。
       low_premium 尾部风险刻画尚未做。
       配套讲解：00_私人学习/15_RP_three组合策略是怎么来的.md（给老板汇报口径，已过 humanizer）。】
     【low_premium 尾部风险刻画已完成 2026-06-30：新增 src/backtest/run_tail_risk.py，
       对 low_premium/cb_lowvol/RP_three 各算最大回撤、最长回撤持续期、历次≥10%回撤事件清单、
       周 VaR/CVaR(5%尾部)、最差月、下行波动，全样本与 OOS 各一份。关键发现（修了一处自相矛盾的
       初版结论）：进攻腿 OOS 最差月 -12.4%/CVaR -4.66%，组合摁到最差月 -4.93%/CVaR -2.59%；
       但压尾部分两套机制——全样本靠三腿分散（cb_lowvol 自己 2020-2021 也吃过 -24.25% 回撤、
       并不一直防守），OOS 才靠 cb_lowvol 托底（OOS 回撤仅 -7.32%、无≥10%回撤段）。
       即防守腿的托底能力本身有 regime 性，印证边界第 1/3 条。报告 reports/tail_risk.md/.json，
       45 单测仍全过。讲解已补进 15 号文档"再补一关：进攻腿的尾部到底有多凶"一节并更新边界第 3 条。】
     【RP_three regime 监控已完成 2026-06-30：新增 src/backtest/run_regime_monitor.py，
       做"低溢价/低波行情信号灯"（绿灯=中位溢价率<近1年滚动中位 且 low_premium 对双低60日因子动量>0）。
       systematic-debugging 抓出并修了两个真实缺陷：(1) 初版用 IS 段冻结绝对阈值，但全市场溢价率中枢
       逐年上漂(2018中位~10→2024~54)，OOS 绿灯占比 0% 是 degenerate bug 非 regime 无效——改用滚动1年
       中位自适应基线后绿灯恢复正常(全样本15.6%/OOS33.1%/2025年69%)；(2) 脚本预设"绿灯超额>红灯=有效"
       的二元判据把有价值结论误判成"证据不足"，重写为两层结论。干净数据两层真相：
       (a) 作为市场温度计有效(OOS绿灯周市场+33.7%/红灯-1.8%)；
       (b) 作为 RP_three/双低 切换开关方向相反且是好消息——OOS 红灯逆境 RP_three 对双低超额 3.88 个点
       反而>绿灯 1.3 个点，证明其优势不只来自顺风 regime，防守腿在跌市更管用。
       正确用法=市场温度+regime记录仪(红灯持续走低提示整体减仓)，不是绿/红灯切换策略(会做反)。
       另修一处 GBK 控制台打印 ↔ 字符报错(改 ASCII)。报告 reports/regime_monitor.md/.json，45 单测全过。
       讲解补进 15 号文档"再进一步：给行情风格做一盏信号灯"一节。
       RP_three 三条诚实边界至此全部有量化支撑（窗口稳健性/尾部风险/regime 监控）。】
     【regime 信号灯接进纸面盘日报已完成 2026-06-30（TDD）：从 run_regime_monitor 抽出纯函数
       current_regime_snapshot()（带"基线不足1年优雅回退"，比原 inline 更稳健，研究脚本 main 改调它）；
       run_daily 新增 _render_regime_section() + _regime_snapshot_safe()（任何异常退化为 None 不阻断日报），
       日报"策略汇总"表前现有"## Regime 信号灯"小节：当前灯色+三指标+顺/逆风解读。
       新增 tests/test_regime_monitor.py(5) + test_daily_regime_section.py(3)，全套单测 45→53 全过。
       端到端实跑 run_daily 确认小节真实出现（2026-06-24 红灯/逆风）。
       仪表盘侧 regime 面板未做（用户选了只接日报）。】
     【仪表盘自动跟新已完成 2026-07-01（TDD）：run_daily 末尾自动调 dashboard.run() 重建仪表盘，
       让它跟上最新数据（此前 dashboard 只能手动单独跑、易忘或读到旧数据，是 06-29 踩过的坑）。
       新增 _maybe_build_dashboard(enabled)：失败不向上传播（日报已写好，仪表盘是附加产物，只降级警告）；
       run() 加 build_dashboard 参数、main 加 --no-dashboard 开关；顺手修了 main argparse 的
       --strategies choices 漏 rp_three/layered_vol18_floor70 的既有 bug。新增 3 单测，全套 53→56 全过；
       端到端实跑 run_daily 确认收尾生成 dashboard_2026-07-01.html。
       以后日常：fetch_daily 抓数据 → run_daily（出信号+日报+仪表盘自动刷新），不必再单独跑 dashboard。
       公开发布/Netlify 那套用户评估后放弃，仪表盘仍是本地 HTML、跟着数据更新即可。】
```

## 2026-06-29 仪表盘白屏 bug 修复 + 优化对比刷新到最新数据接力点

```text
本轮处理 06-24 收尾留下的两个待办（见下方 06-24 接力点的"下一步优先级 0"），均已修复并验证。

待办 a（仪表盘白屏 bug）已修：
  根因：dashboard.py 的 run() 用字符串切片 js.find("<script") 抽 plotly.js 内嵌库，
    to_html(include_plotlyjs=True) 产出多段 script，切片只截到第一段（约 170KB），
    截不全约 3.5MB 的库本体 → 浏览器里 Plotly 未定义 → 白屏。
  修法：抽出纯函数 embed_plotlyjs(body)，改用官方 plotly.offline.get_plotlyjs() 取完整库源码
    整段嵌入 <head>，不再做脆弱字符串切片。本机 plotly 6.8.0，pio 无 get_plotlyjs，
    用 plotly.offline.get_plotlyjs() 替代。
  验证（这次按教训真渲染，不只 grep 字符串）：
    - 重新生成的 HTML 从 306KB 涨到约 5.15MB（库本体真嵌进去了）。
    - 库本体特征齐全：plotly.js v / Plotly.register / mapbox（这些只有完整库才有，调用文本里没有）。
    - 用 Edge headless（--headless=new --screenshot）真渲染并读图实测：净值/回撤/分年/散点/
      Paper NAV/Holding-Period P&L/持仓权重全部画出，不再白屏。
      注意 file:// URL 要用 Windows 路径 C:/... 且空格编码成 %20，否则 Edge 报"未找到文件"白屏。
    - 新增回归测试 tests/test_dashboard.py::TestEmbedPlotlyjs：锁"库本体 >1MB + 含 Plotly.register
      + 注入在 </head> 前"，防止再退回脆弱切片。

待办 b（仪表盘策略不是最新版）已修：
  原因：散点图读 reports/drawdown_optimizations_*.json，最新只到 06-10。
  修法：重跑 py -3.14 -B -m src.backtest.run_drawdown_optimizations，
    产出 drawdown_optimizations_2026-06-29.json（数据截至 06-24，运行于 06-29，20 个变体）。
    collect_optimizations 走 sorted(glob)[-1] 自动读到这份最新 JSON，散点图已是最新。
  注：JSON 文件名用的是运行日期（06-29），不是数据日期（06-24），目前靠"最新文件即最新数据"约定，
    暂未在文件名或图里显式标数据日期；若以后跨日重跑易混淆，可让 collect_optimizations 标注数据日期。

本轮已完成：
  - src/reports/dashboard.py：新增 embed_plotlyjs() 纯函数，run() 改调它；删除字符串切片逻辑。
  - tests/test_dashboard.py：8→9，新增 TestEmbedPlotlyjs 回归测试。全套单测 39→40 全过。
  - 重跑 run_drawdown_optimizations 出 06-29 JSON；重新生成 reports/dashboard_2026-06-29.html。

下一步优先级（接 06-24，待办 a/b 已清，剩下的仍有效）：
  0'. 【策略本身待改进（用户反馈）】夏普偏低、回撤偏高，仍未动。
     - 战略判断不变：单一双低信号夏普近天花板，下次研究方向是组合层正交分散
       （双低 + 低相关腿如偏债 carry/YTM、下修 sleeve）或更强回撤控制，而非继续抠单信号。
     - 纪律：一次只动一个变量，先看样本外。
  1. 聚宽侧（最高优先、只能用户操作）：复制 platforms/joinquant/baseline_buffer.py 短回测，贴回日志。
     【2026-06-29 进展】候选池已跑通（final_candidates=310/target_count=20，TOP10/TARGET 正确），
       但 09:35 下单时 20 只目标券全被 SKIP_PAUSED 假停牌拦截、仍全现金。
       根因：is_paused 用聚宽回测的 get_current_data().paused，可转债该字段不可靠、系统性误报停牌
       （akshare 核验 2026-05-06 这些券成交量数百万至千万张、根本没停牌）。
       已修：rebalance 移除 is_paused 硬跳过、降级为仅记 PAUSED_FLAG 日志，真停牌由下游
       SKIP_NO_PRICE/SKIP_TINY 兜底。
     【2026-06-29 续】去掉假停牌后 ORDER_BUY 发出来了，但每只券撞"开仓数量必须是100的整数倍→0"
       + StockOrder"今日停牌"，仍全现金。疑似聚宽把可转债识别成股票（要 100 整数倍，可转债实为 10 张一手）。
       走过一个弯路：曾改用 set_subportfolios 配 type='bond' 子账户——但 'bond' 不是聚宽合法 type
       （合法只有 stock/stock_margin/index_futures/futures/open_fund/bond_fund/mmf），set_subportfolios
       抛空异常回退单账户、白改。已核实：可转债在聚宽就用默认 'stock' 账户（pindex=0），无需配子账户，
       SubPortfolioConfig 已回退。
       当前策略：先诊断不猜。prepare_targets 加 SECINFO 日志，对前 3 只目标券打印 get_security_info
       （type/最小交易单位），看聚宽这个环境到底把可转债识别成什么、单位是 10 张还是 100 股。
       下次让用户重测 2026-05-01~06-05，把 SECINFO 行贴回来，据此判断是代码格式/type 识别/下单取整问题。
       诚实边界：聚宽脚本本地只过语法检查，必须用户在聚宽端实测。
  2. 数据侧：例行 py -3.14 -B -m src.data.fetch_daily，再 build_panel / build_double_low /
     coverage_audit / run_daily（探测偏差已修，增量自动跟到真实最新日）。
  3. 可视化：积累 2~4 周真实纸面成交后，给仪表盘补换手/滑点趋势图（spec ⑥⑦）。
  4. 各 run_* 脚本可逐步改调 runner.run_cb_backtest 统一门面。
```

## 2026-06-24 探测偏差 bug 修复 + 数据推进到 06-24 + 可视化仪表盘接力点

```text
本轮两件大事：(1) 揪出并修掉 fetch_daily 探测样本偏差 bug，把数据真正推进到 06-24；
(2) 新增 Plotly 交互式可视化仪表盘。

【重要纠错】本轮先得出一个错误结论，后被用户质疑推翻，记录全过程以儆效尤：
  错误结论：曾判断"数据源最新交易日仍停在 06-09，06-12 后全是新券领先尾日，护栏拦截属正常"，
    并据此写了 4 份文档（已全部修正）。
  推翻经过：用户质疑"探测只基于 8 只券，若那 8 只恰是落后券，结论就错"。直接联网核查证实：
    数据源真实最新交易日是 2026-06-24，主流活跃券（128136/113627/123151/111017）全有 06-24 数据。
  根因（与 06-10 同类、但姿势不同）：fetch_daily._source_freshness_floor 探测的是
    "双低分最低的前 8 只券"。双低分最低 = 低价低溢价，高度集中在退市/强赎/停牌/低流动性区
    （128044 停 2024-08、113575 停 2026-04、127033 停 2025-09、404xxx 无法映射），
    这些券数据源给的"最新日期"本就偏旧，把 floor 钉死在 06-09 → 所有活跃券被误判"已够新"
    → 06-10~06-24 真实数据根本没去抓 → 本地横截面每天看似只有 1 只新券，实为"我们没抓"。
  教训升级：06-17 写"先看横截面券数"还不够，因为横截面稀疏本身就是 fetch bug 的产物（循环论证）。
    真正的护栏是"探测新鲜度必须用成交额最高的活跃券，绝不能用双低分排序的券"。

本轮已完成：
  - 修 src/data/fetch_daily.py：_source_freshness_floor 改为按 amount（成交额）降序挑探测券，
    probe_n 8→12，并注释记录 06-24 教训。修复后 fetch 探测到真实最新日 2026-06-24。
  - 全量重抓：转债成功 328 / 跳过 1 / 失败 8，正股成功 331 / 失败 3（失败均为已知退市券/无历史新券）。
  - 重建 build_panel / build_double_low / coverage_audit，数据全部推进到 2026-06-24。
  - 推进纸面盘到 06-24（run_daily --assume-paper-filled --update-positions）：
    baseline_buffer 7买/7卖/13持有，计划换手 70%，目标仓位 100%（缓冲带生效，真实信号非假信号）；
    layered_vol18_floor70 7买/12卖，计划换手 137%，目标仓位 93%。
  - 新增可视化仪表盘（设计/计划见 docs/superpowers/specs|plans/2026-06-24-*）：
    * src/reports/dashboard.py：一条命令 py -3.14 -B -m src.reports.dashboard
      生成 reports/dashboard_<日期>.html（Plotly 交互式单页，离线自包含，可悬停/缩放/开关曲线）。
    * src/reports/fonts.py：系统中文字体探测注册，供 build_charts 等旧脚本复用。
    * 8 张图：净值曲线、回撤水位、分年收益、策略风险收益散点、两套策略持仓权重，
      以及纸面盘 P&L 两图（Paper NAV 盯市净值 + Holding-Period P&L 分区间盈亏，英文标签）。
    * 数据流：回测实时调 runner.run_cb_backtest 拿净值，优化读 JSON 缓存，模拟盘读 data/paper csv。
    * 任一数据缺失显示"暂无数据"占位不崩。
    * build_charts.py 已调 fonts.setup_chinese_font() 并把关键英文标题改中文。
  - 新增纸面盘盈亏（P&L）：src/paper_trading/pnl.py，盈亏逻辑独立于展示、纯函数可测。
    * 口径A holding_period_pnl：相邻信号日区间组合收益 + 每只券贡献排名（买入持有）。
    * 口径B paper_nav：纸面权重喂 runner.run_cb_backtest 连续盯市出净值（走引擎，不自己累乘）。
    * 展示：仪表盘 Paper NAV + Holding-Period P&L 两图；run_daily 日报新增 P&L 摘要行。
    * 诚实边界：纸面盘无真实成交（计划价成交/滑点恒0），P&L 为盯市估算，标注 paper mark-to-market, not real fills。
    * 当前数字（06-09→06-24 区间，盯市）：baseline_buffer -3.03%，layered_vol18_floor70 -0.60%，累计盯市净值 -0.34%。
  - tests/test_dashboard.py 8 个 + tests/test_pnl.py 5 个；全套单测 26→39 全过。

数据口径（2026-06-24 审计，真实）：
  - 全域快照 1019 只，当前可交易 337 只。
  - 转债日线 334 只 / 274001 行，最新 2026-06-24（距今 0 自然日），信号日当天 307 只券有数据。
  - 正股日线 336 只 / 580206 行，最新 2026-06-24。
  - 历史双低面板 323 只 / 263299 行，2018-09-04 ~ 2026-06-24，主口径溢价率/债底 98.46%、双低分 100%。
  - 覆盖率：转债日线 329/337（97.63%），正股 334/337（99.11%），双低面板 323/337（95.85%）。
  - 06-09~06-24 每个交易日横截面 307~317 只券，已恢复正常（不再是稀疏 1 只）。

下一步优先级：
  0. 【本轮新发现的两个待办，下次开工先处理】→ 均已于 2026-06-29 修复，见本节顶部最新接力点。
     a. 仪表盘显示 bug（用户实测打开 HTML 白屏无图）：【已修 2026-06-29】
        - 根因已查实：run() 里用字符串切片 js.find("<script") 抽取 plotly.js 内嵌库，
          没把完整库本体截进 HTML（最大单个 script 仅 170KB，而 plotly.js 库本体约 3.5MB）。
          浏览器调用 Plotly.newPlot 时 Plotly 对象不存在 → 白屏。
        - 我之前的校验 'Plotly' in html 是假阳性（匹配到 Plotly.newPlot 文本，非库本体），
          没真正验证图能渲染——验证不到位，教训。
        - 修法方向：改用 pio.to_html(..., include_plotlyjs="cdn") 或 "inline" 的官方机制，
          或把 plotly.js 完整文件读出来整段嵌入，别用脆弱的字符串切片。修完必须在浏览器实测看到图，
          不能只 grep 字符串。
        b. 仪表盘策略不是最新版：优化对比散点读的是 reports/drawdown_optimizations_2026-06-10.json
          （06-10 旧 JSON，该优化实验这轮没重跑）。修法：重跑 run_drawdown_optimizations 出 06-24 新 JSON，
          或让 collect_optimizations 明确标注数据日期、避免误读为最新。【已修 2026-06-29：重跑出 06-29 JSON】
  0'. 【策略本身待改进（用户反馈）】当前策略夏普偏低、回撤偏高。
     - 现状基线（裸双低 N=20 周 10bp）夏普约 0.82、回撤约 -20%；主策略 baseline_buffer 动态滑点夏普约 0.64。
     - 战略判断（见本文件末"战略判断"节）：单一双低信号夏普已近天花板，靠信号微调难再提升。
       下次研究方向应是组合层正交分散（双低 + 低相关腿）或更强的回撤控制，而非继续抠单信号。
     - 注意纪律：一次只动一个变量，先看样本外，别追样本内漂亮曲线。
  1. 聚宽侧（最高优先、只能用户操作）：复制 platforms/joinquant/baseline_buffer.py 短回测，贴回日志。
  2. 数据侧：以后每日 py -3.14 -B -m src.data.fetch_daily（探测偏差已修，增量会自动跟到真实最新日），
     再 build_panel / build_double_low / coverage_audit / run_daily。
  3. 可视化：积累 2~4 周真实纸面成交后，给仪表盘补换手/滑点趋势图（spec ⑥⑦，本轮先留占位）。
  4. 各 run_* 脚本可逐步改调 runner.run_cb_backtest 统一门面。
```

## 2026-06-17 信号日覆盖度护栏 + 新券稀疏日假信号修复接力点

```text
本轮起因：例行增量更新数据后，纸面盘信号日从 06-09 跳到 06-16，两套策略都
  清掉 20 只持仓只买 1 只盛德转债（123270，价 203/溢价率 155%，根本不是双低券），
  计划换手 200%。明显是假信号，停下来查根因。

根因（已查实，分两层）：
  1. 数据层真相：全市场完整日线只到 2026-06-09。123270 是 2026-06-12 才上市的
     新券，数据源里它总共只有 06-12/15/16 三行。它不是"领先的滞后券"，是合法新券。
  2. 信号层缺陷：src/paper_trading/generate_signals.py 的 _choose_date 只要某交易日
     有 1 只券有数据就选它当信号日。于是 06-16 被新券独占面板时被选中，整组持仓被
     清掉换成这一只券——纯属横截面覆盖不足触发的假信号。

本轮已完成：
  - 在 _choose_date 加横截面覆盖度护栏：信号日的有效券数须 ≥ 近期 20 日中位数的 60%，
    否则回退到最近一个覆盖完整的交易日，并打印被跳过的日期和原因。
    现在信号日正确回退到 06-09，并打印"跳过 06-12/15/16（券数远低于近期常态）"。
  - src/data/fetch_daily.py：_source_freshness_floor 改为返回 (floor, probed)，
    探测成功/回退窗口可区分（为将来需要时留出裁剪依据，本轮未在 fetch 层裁剪——
    fetch 层裁剪会误伤新券、让新券反复进失败名单，护栏放信号层更稳健）。
  - 新增 tests/test_signal_date_guard.py：3 个用例锁定"稀疏新券日被跳过""显式指定
    日期绕过护栏""全覆盖时选最新日"。全部 26 个单测通过（原 23 + 新 3）。
  - 修复被污染的纸面状态：本轮 save_daily 覆盖式写入曾把 123270.csv 历史冲成 3 行，
    已重新抓回；data/paper/positions.csv 曾被压成只剩 123270，已用 --fresh-start 在
    06-09 重建为 baseline_buffer 20 只 / layered_vol18_floor70 12 只；删掉假信号目录
    data/paper/2026-06-16。

验证：
  - 26 个单测全过。
  - 纸面盘信号日稳定在 06-09，两套策略持仓恢复正常等权口径。
  - coverage_audit：转债日线/双低面板"最新日期"列因新券 123270 仍显示 2026-06-16，
    属真实数据（新券确有 06-16 行），但全市场完整横截面仍是 06-09，护栏已隔离其影响。

数据口径（2026-06-17 审计）：
  - 全域快照 1019 只，当前可交易 337 只。
  - 转债日线 333 只 / 270901 行，正股日线 336 只 / 576934 行（正股仍停在 06-09）。
  - 历史双低面板 322 只 / 260199 行，2018-09-04 ~ 2026-06-16（含新券稀疏尾日）。
  - 覆盖率：转债日线 328/337（97.33%），正股 334/337（99.11%），双低面板 322/337（95.55%）。
  - 重要限制：免费数据源各券更新进度不一致，全市场完整日线常滞后到今天前几日；
    解读信号前先看 coverage_audit 的横截面券数，别被个别新券/领先券的"最新日期"误导。

下一步优先级（接 06-10 接力点，仍有效）：
  1. 聚宽侧（最高优先、只能用户操作）：复制 platforms/joinquant/baseline_buffer.py 短回测，贴回日志。
  2. 数据侧：等数据源全市场推进到 06-12 之后，再例行 fetch_daily 增量；届时护栏会自动放行新信号日。
  3. 各 run_* 脚本可逐步改调 runner.run_cb_backtest 统一门面。
```

## 2026-06-10 回测引擎真实性加固接力点

```text
本轮目标：把回测引擎做成专门适配沪深可转债的统一真实引擎，所有绩效评估场景都走它，
禁止任何模块绕过引擎自行算收益/净值。优先修真实性，不为好看放宽成交/费用/滑点/停牌约束。

本轮已完成：
  - 新增 src/backtest/trading_rules.py：CBTradingRules 可配置交易规则，分项费用
    （佣金/经手费/监管费），可转债免印花税单列且默认 0，滑点、最小交易单位(10张/手)、
    报价精度、涨跌幅、成交量约束、T+0 全部可配置并注明监管来源。
  - 加固 src/backtest/engine.py（增量加参数，全部默认 None → 默认口径与历史完全一致）：
    传 rules 时启用真实成交模型——滑点买高卖低、分项费用、min_lot 取整、成交量部分成交、
    停牌/涨跌停不可成交并记原因；BacktestResult 新增 trades/cash_ledger/exec_log/risk_log/fees。
  - 新增统一入口 src/backtest/runner.py：run_cb_backtest 门面 + summarize；
    assert_supported 对分钟/盘口/T+0日内/转股套利/强赎回售时间线/评级时间线等
    数据不支撑的模式显式 raise NotImplementedError，绝不静默用简化假设。
  - 新增 src/backtest/portfolio.py：topn_weights/combine_weights，把多腿组合合成
    逐日目标权重后走引擎执行一次。
  - 修复 3 处绕过引擎的净值事后混合：
    1) strategy/timing.py：新增 exposure_to_target_weight 走引擎；apply_overlay 标注废弃仅演示。
    2) run_downward.py：双 sleeve 改为合并目标权重走 run_backtest（等权混合 CAGR 8.4/夏普0.72）。
    3) run_drawdown_optimizations.py：双策略组合改为合并权重走引擎，删除 _blend_nav/_blend_turnover。
    4) run_enhance.py：择时降仓改为 exposure_to_target_weight + 引擎执行。
  - 扩展 src/backtest/metrics.py：新增盈亏比/平均持仓天数/交易次数/单笔均收益/最大单笔亏损/
    手续费总额/滑点成本/成交率/未成交分类计数/beta/alpha（有 trades 数据才算，否则标 None 不伪造）。
  - 测试 tests/test_backtest_engine.py：从 4 个扩到 23 个，覆盖 t+1 成交/T+0/分项费用免印花税/
    滑点/容量部分成交/停牌/涨跌停/min_lot取整/可复现/双低公式/退市券进样本/统一入口/未支持模式报错。
  - 新增 docs/engine_realism.md：诚实列清已建模 vs 未建模 vs 保守近似 vs 数据依赖。
  - 更新 README 新增"统一回测引擎"章节。

验证：
  - 23 个单元测试全过。
  - 主回测基线 N=20 周 10bp 默认口径 CAGR 11.29%/夏普0.82，与 06-10 数据口径一致，无回归。
  - run_downward / run_enhance / run_drawdown_optimizations 三处改造端到端跑通。

重要说明（诚实边界）：
  - 项目无 AI/ML 模块（全仓库无 sklearn/torch/train/walk-forward），提示词第六节无对象，未凭空造。
  - 数据只有日线+下修事件+最新快照；分钟/盘口/T+0日内/转股套利/强赎回售按公告日时间线
    均无数据支撑，已改为显式报错+文档标注限制，不静默简化。
  - 涨跌停约束需外部提供 limit_up/down_wide，数据层暂未生成该表，默认不约束（已在 engine_realism.md 标注）。

下一步优先级（接 06-10 原接力点，仍有效）：
  1. 聚宽侧（最高优先、只能用户操作）：复制 platforms/joinquant/baseline_buffer.py 短回测，贴回日志。
  2. 数据侧若要让上面的限制变真实：补涨跌停价序列、按公告日的强赎/回售/评级事件时间线、逐日剩余规模。
  3. 各 run_* 脚本可逐步改调 runner.run_cb_backtest 统一门面（当前已都走同一 run_backtest 引擎，门面是收敛对外口径）。
```

## 2026-06-10 数据更新接力点（供追溯）

```text
本轮已完成：
  - 修复 src/data/fetch_daily.py 的增量新鲜度 bug：原来用固定"今天-7天"做新鲜度下限，
    数据源滞后几天时本地最后日期会一直落在窗口内被判定为"够新"而跳过，新数据补不进来，
    信号日因此从 2026-06-03 冻住一周。改为探测数据源真实最新交易日（取前 8 只活跃券日线的
    最大日期）当下限，本地未达此日期的才重抓；探测全失败再回退旧的 7 天窗口。
  - 用 fetch_daily --refresh 全量重抓日线，把数据推进到 2026-06-09。
  - 重建 build_panel、build_double_low，重跑 coverage_audit。
  - 重跑纸面盘 run_daily --assume-paper-filled --update-positions 和 weekly_report，
    信号日从 2026-06-03 推进到 2026-06-09，这是首次出现 06-03 之后的换仓动作。
  - 单元测试 4 项仍全过。

最新数据口径（2026-06-10 审计）：
  - 最新全域快照 1019 只，当前可交易 337 只。
  - 转债日线 332 只 / 270898 行，最新 2026-06-09（距今 1 自然日）。
  - 正股日线 336 只 / 576934 行，最新 2026-06-09。
  - 历史双低面板 321 只 / 260196 行，2018-09-04 ~ 2026-06-09。
  - 覆盖率：可交易转债有转债日线 327/337（97.03%），对应正股有日线 334/337（99.11%），
    进入历史双低面板 321/337（95.25%）。
  - 最近一次抓取失败 10 只转债（搜特退/汇车退/普利退等退市券，及春风/中汽/通合等无历史新券）、
    3 只正股（退市正股 400198/400245/400266）。均为已知正常缺失。
  - 重要限制：面板仍来自当前可获取历史数据的转债集合，不等于完整上市/退市全域，幸存者偏差仍需保守说明。

本轮纸面盘结果（信号日 2026-06-09）：
  - baseline_buffer：22 单（买 2 / 卖 2 / 持有 18），计划换手 20%，目标仓位 100%。
    缓冲带生效，从 06-03 到 06-09 只换边缘 2 只，符合低换手设计。
  - layered_vol18_floor70：23 单（买 12 / 卖 11），计划换手 75%，目标仓位 100%。三层组合换手偏高符合预期。

下一步优先级：
  1. 聚宽侧（仍是最高优先、且只能用户操作）：把 platforms/joinquant/baseline_buffer.py 复制到聚宽，
     短回测 2026-05-01 ~ 2026-06-05，把 CONVERT_TABLE、CANDIDATE_BUILD、TARGET_READY、ORDER_BUY、OBSERVE
     和所有 warn/error 日志贴回来。merged_candidates 仍为 0 时按 14_聚宽模拟盘下一步.md 的清单定位。
  2. 本地执行侧：以后每日更新数据可直接 py -3.14 -B -m src.data.fetch_daily（不必再 --refresh，
     增量 bug 已修），再 build_panel、build_double_low、coverage_audit、run_daily、weekly_report。
     若有真实模拟成交，把成交价/未成交原因/滑点写进 data/paper/trades.csv。
  3. 研究侧：仍暂停密集扫参数，除非真实滑点明显高于动态 proxy。
```

## 2026-06-09 接力点（已被上方 2026-06-10 覆盖，供追溯）

```text
本轮已完成：
  - 修复回测引擎执行日前估值、信号日过滤、停牌持仓资金占用和目标权重现金仓位口径。
  - 新增 tests/test_backtest_engine.py，4 个单元测试覆盖执行开盘价、信号日过滤、停牌持仓不融资、低仓位留现金。
  - 重新拉取 2026-06-09 横截面和日线增量，重建 panel/double_low，重跑全部回测、图表、纸面日报、周报和单元测试。
  - 按高优先级继续补测执行层、数据层、组合构建：
    1) 执行层新增 50万资金规模、单券买入/加仓≤前20日均成交额5%的容量约束；
    2) 数据层新增 src/data/coverage_audit.py 和 docs/data_coverage_audit.md；
    3) 组合层新增同正股≤8%、单券6%+同正股8%集中度约束。
  - 更新 README、docs/backtest.md、docs/data_sources.md、docs/enhancements.md、docs/optimizations.md、
    docs/priority_optimizations.md、docs/drawdown_optimizations.md、docs/robustness.md、docs/paper_trading.md、
    docs/practical_optimizations.md、docs/data_coverage_audit.md、docs/charts.md。
  - 在私人学习区新增 12_回测逻辑与排错清单.md 和 13_给老板汇报的工作报告_回测修正版.md。

最新数据口径：
  - 最新全域快照 1019 只，当前可交易 337 只。
  - 历史双低面板 323 只 / 260357 行，2018-09-04 至 2026-06-03。
  - 转债日线 332 只 / 269628 行，最新转债日期仍为 2026-06-03。
  - 正股日线 336 只 / 575630 行，最新正股日期 2026-06-08。
  - 历史双低面板覆盖当前可交易口径 95.85%。
  - 数据覆盖审计：当前可交易转债有转债日线 327/337（97.03%），对应正股有日线 334/337（99.11%），进入历史双低面板 323/337（95.85%）。
  - 最近一次日线抓取仍失败 10 只转债、3 只正股；转债日线和历史双低面板最新日期仍停在 2026-06-03。
  - 重要限制：该面板来自当前可获取历史数据的转债集合，不等同于完整历史上市/退市全域，幸存者偏差仍需保守说明。

修正版关键结果：
  - 裸基线 N=20 周频 10bp：CAGR 11.26%，最大回撤 -19.84%，夏普 0.82，年化换手 1223.75%。
  - 主策略 baseline_buffer，动态 30/50/80bp：CAGR 8.41%，最大回撤 -22.33%，夏普 0.64，年化换手 348.60%。
  - 收益候选三层组合+层内缓冲，动态滑点：CAGR 9.92%，最大回撤 -23.77%，夏普 0.71。
  - 当前并行纸面候选 layered_vol18_floor70，动态滑点：CAGR 9.73%，最大回撤 -21.97%，夏普 0.74；OOS 夏普 0.85。
  - 防守展示版三层波动12%/底仓50%，动态滑点：CAGR 8.38%，最大回撤 -20.00%，夏普 0.74。
  - 新增执行容量约束（50万资金、单券买入/加仓≤前20日均成交额5%）：动态滑点 CAGR 5.73%，最大回撤 -22.88%，夏普 0.52，平均仓位 83.48%。
  - 新增最保守执行叠加（流动性跳过+最多新增5只+容量）：动态滑点 CAGR 5.82%，最大回撤 -23.16%，夏普 0.56，平均仓位 75.61%。
  - 新增组合集中度：三层单券≤6% 为 8.20%/-21.91%/夏普0.70；同正股≤8% 为 7.88%/-22.79%/夏普0.67。

当前策略分层：
  - 稳健主线：baseline_buffer = 双低 + 到期过滤 + 缓冲带x2。
  - 优化候选：layered_vol18_floor70 = 三层组合 + 层内缓冲 + 波动目标18%/底仓70%。
  - 防守展示：三层组合 + 层内缓冲 + 波动目标12%/底仓50%。
  - 暂不进入纸面跟踪：下修 sleeve、偏债腿、强赎分层、低评级回测优化、简单低流动性跳过、容量约束版、同正股集中度版。

实盘判断：
  - 可以进入纸面模拟和外部模拟盘验证。
  - 还不适合真实资金自动实盘。
  - 若要小资金试运行，也必须先完成 2 到 4 周模拟成交日志，重点记录真实成交价、未成交原因、滑点和持仓偏离。

当前模拟盘：
  - 本地纸面信号日仍是 2026-06-03。
  - 2026-06-09 已重跑 run_daily --assume-paper-filled --update-positions。
  - 已重跑 weekly_report，周报区间为 2026-05-28 至 2026-06-03。
  - 聚宽外部模拟仍处平台字段兼容排错。2026-06-09 已收敛为只维护 platforms/joinquant/baseline_buffer.py 一个主脚本；v3/v4/v5 只保留为历史调试记录。

下一步优先级：
  1. 聚宽侧：让用户复制 platforms/joinquant/baseline_buffer.py 到聚宽短回测 2026-05-01 至 2026-06-05，确认 CONVERT_TABLE、CANDIDATE_BUILD final_candidates > 20、TARGET_READY target_count=20 和 09:35 ORDER_BUY 日志。
  2. 本地执行侧：如果转债日线信号日推进，继续 run_daily，手工或外部模拟把成交写进 trades.csv，再用 weekly_report 汇总。
  3. 数据侧：每次更新数据后先跑 py -3.14 -B -m src.data.coverage_audit，看转债日线和双低面板是否推进。
  4. 研究侧：暂停密集扫参数，除非真实滑点明显高于动态 proxy，再回头做更低换手版本。
```

历史记录（2026-06-08 以前，供追溯；最新接力以上方 2026-06-09 为准）：

```text
读取并消化原始策略（笔试题 2 双低轮动）与项目既有规划
确认项目结构：外层私人区 + 02_strategy_repo 对外仓库 + 私人学习区分离
确认本机环境，回测全套依赖已就绪
建立 AGENTS.md，作为人和 agent 的统一工作交接基准
GitHub 仓库已设为 Private
阶段 1 数据层：建成可插拔多源采集框架（src/data），三源实测可用并合并成全域表
  - 东财 bond_zh_cov 1016 只（含历史券，缓解幸存者偏差）
  - 集思录 bond_cb_redeem_jsl 补到期/剩余规模/强赎字段
  - 新浪 bond_zh_hs_cov_spot 补实时价与成交额
  - 宁稳网留好适配器接口，标记待接入
端到端跑通：合并 → 存本地快照（CSV+parquet）→ 数据质量检查 → 出报告
首份质量报告：当前可交易 339 只，双低分可算 98.82%，主键无重复
  质检发现原始双低池混入退市/违约券（搜特、鸿达、正邦等价格为 0），已在报告列出待核对
docs/data_sources.md：完整数据源说明与字段字典
```

日线已完成（2026-06-04 批次）：

```text
转债日线 332 只 / 269,628 行，正股日线 333 只 / 571,294 行
交易日历 2018-09 ~ 2026-06 共 1875 个交易日；正股取不复权价（供历史溢价率重算）
失败 10 个均有据可查：404 私募券、刚上市无历史的新券、400 老三板正股
拼出转债收盘价面板 data/daily/cb_close_panel；出日线质量报告（停牌缺口已检出并标注）
```

历史双低面板已完成（2026-06-04）：

```text
266,224 行 / 328 只 / 2018-09 ~ 2026-06，主口径溢价率/债底/双低分覆盖 100%
双口径互验：主用东财官方价值序列 bond_zh_cov_value_analysis（含债底），
  自建转股价阶梯（集思录下修记录 bond_cb_adj_logs_jsl + 不复权正股价）做交叉校验
  近年两口径几乎逐日精确吻合，早期偏差大（分红微调，已知局限，故以官方序列为主）
103 只券有下修历史；7 只新券/私募缺数据无法重算
面板字段含：现价、转股价、转股价值、债底、溢价率、双低分、下修次数
```

阶段 2 基线回测已完成（2026-06-04）：

```text
无泄漏引擎 src/backtest/engine：t 日收盘打分、t+1 开盘成交、份额法盯市、
  停牌持有不调仓、退市按最后价清算、双边 bp 成本
基线（N=20 周度 10bp，2018-09~2026-06）：累计 139.5%，年化 11.94%，
  最大回撤 -20.6%，夏普 0.86，月胜率 69.9%；中证转债指数同期 7.76%，超额 +4.18%/年
分年份对得上真实行情：2021 +42%、2022 小回撤、2024-2025 强、2026 初回调
参数扫描稳健：N 越小收益越高(10>20>50)，说明双低信号有区分度；成本单调；周度换手过高
基准源用腾讯 stock_zh_index_daily_tx(sh000832)（新浪源数据只到 2018，已弃用）
方法与结果见 docs/backtest.md
```

阶段 3 风险过滤器已完成（2026-06-04，关键是发现了「负面结论」）：

```text
做了可组合无泄漏过滤模块 src/strategy/filters + 引擎降换手缓冲带 buffer_mult
逐个评估（成本 20bp）发现：
  价格上限/强赎过滤「砍赢家」，单独加入收益夏普双降，不能照搬面试版规则
  只有「到期≥1 年」真正改善风险调整后收益（夏普 0.78→0.83）
  信用/流动性小幅压回撤但也压收益，性价比一般；评级是快照有前视，仅参考
  缓冲带最有用：buffer×2.0 把年换手从约 1260% 砍到约 380%（降七成），夏普基本不掉
结论：过滤器不是收益主引擎，真正的杠杆在信号增强与择时
报告 reports/filters_*.md
```

阶段 4 增强策略已完成（2026-06-04，又一个有价值的「负面结论」）：

```text
做了信号模块 src/strategy/signals（zscore 双低 + 发行规模小盘 tilt）与
  src/strategy/timing（中证转债趋势择时降仓），run_enhance 做严格样本内外验证
样本内 2018-2022、样本外 2023-2026 分段评估，结论：没有一个增强在样本外稳健跑赢基线
  小盘 tilt 轻权重(0.2)全样本收益略升，但样本外风险调整不更好；加重则样本外恶化（过拟合）
  zscore 双低整体不如裸双低
  择时降仓压回撤、抬全样本夏普，但回撤红利主要来自样本内 2022，样本外收益夏普反而降
基线「双低 + 到期过滤」稳健、难被简单技巧超越，OOS 验证把过拟合增强挡在门外
小盘 tilt 用发行规模（静态无泄漏），真小盘 alpha 需逐时点剩余规模，免费数据历史拿不到
报告 reports/enhance_*.md，说明 docs/enhancements.md
```

阶段 4B 下修博弈 + 配比扫描（2026-06-04）：

```text
下修事件研究（154 事件）：异常收益几乎全在公告前（生效日前 30 日 +4.2%、胜率 84%），
  公告后无 drift。机制真实但只能预判。src/strategy/downward + run_downward
下修预判篮子（低转股价值 + 债底健康）：样本内夏普 0.40、样本外 1.22，regime 依赖不稳健；
  与双低等权混合全样本夏普 0.80 略低于基线 0.83。事件 alpha 真实但简单篮子难稳健兑现
双低配比扫描 score=价格+k×溢价率（run_weighting）：k=1 标准等权在样本内外都接近峰值，
  重新调配比榨不出额外夏普——标准公式本身已接近最优
```

阶段 5 前置：成本/滑点压力测试已完成（2026-06-07）：

```text
改动：
  - 扩展 src/backtest/engine.py：BacktestResult 新增 cost 序列；run_backtest 支持 cost_bps_wide，
    可以按日期×转债给不同交易成本，同时保留原有固定 cost_bps 接口。
  - 新增 src/backtest/run_execution.py：固定 10/20/30/50bp 压力测试 + 流动性分档滑点模型。
  - 输出 reports/execution_2026-06-07.md/json、execution_decay_2026-06-07.png、execution_nav_2026-06-07.png。

固定成本结果（N=20 周度）：
  - 基线：10bp 年化 11.94%/夏普0.86；50bp 降到 6.42%/夏普0.51，年化成本约 6.33%。
  - 到期过滤：20bp 年化 11.59%/夏普0.83；50bp 降到 7.45%/夏普0.57。
  - 到期过滤+缓冲带x2：20bp 年化 10.86%/夏普0.80；50bp 仍有 9.60%/夏普0.72，
    年换手约 383%，年化成本约 1.92%。

流动性分档滑点（前20日成交额proxy分档：低80bp/中50bp/高30bp）：
  - 基线：年化 7.21%/夏普0.56，年化成本约 5.59%。
  - 到期过滤：年化 8.27%/夏普0.62，年化成本约 5.53%。
  - 到期过滤+缓冲带x2：年化 9.93%/夏普0.74，年化成本约 1.61%。

结论：
  - 高换手版本的超额收益会被 50bp 级别实盘成本明显吃掉，执行成本是实盘前验证的关键分水岭。
  - 到期过滤改善风险调整后收益，但不解决换手；真正提高实盘前可执行性的是 buffer_mult=2.0 降换手。
  - 当前推荐模拟盘版本：双低 + 到期过滤 + 缓冲带x2，N=20，周度调仓。
  - 动态滑点用的是日线 volume 的成交额 proxy，不是真实盘口冲击；下一步模拟盘必须记录真实计划价/成交价/成交额。
```

多方向优化实验已完成（2026-06-07，按用户要求把 6 个方向都试了一遍）：

```text
改动：
  - 扩展 src/backtest/engine.py：新增 target_weight_wide，可按信号日给每只券自定义目标权重；
    不传该参数时仍保持原有等权 top N 行为。
  - 新增 src/backtest/run_optimizations.py：
    反波动加权、信号平滑、三层组合、强赎风险分层、双低+下修 sleeve、流动性执行约束。
  - 新增 docs/optimizations.md，记录可提交的核心结果；
    本地完整报告在 reports/optimizations_2026-06-07.md/json/png。

对照组：双低 + 到期过滤 + 缓冲带x2，20bp，N=20，周度；
  全样本 CAGR 10.86%，回撤 -23.96%，夏普 0.80，年换手 383.11%。

结果：
  - 反波动加权：回撤降到 -21.38%，但 CAGR 9.28%、夏普0.74、换手1368%，暂不采用。
  - 信号平滑：5/10/20日都降换手（最低 305.78%），但全样本收益和夏普弱于基线。
  - 三层组合：CAGR 11.88%、回撤 -22.35%、夏普0.82，略好于基线；但年换手1495.95%，
    暂未叠缓冲带，是下一轮最值得继续的方向。
  - 强赎分层惩罚：CAGR 9.11%、夏普0.70，效果弱；强赎更适合做监控/执行规则。
  - 双低70%+下修30% sleeve：全样本 9.88%/0.78 弱于基线，但 OOS 夏普0.93；
    有分散潜力，但需要更细下修概率模型。
  - 流动性过滤：回撤降到 -21.03%，但 CAGR 10.09%、夏普0.74；
    更适合放模拟盘执行层，而不是硬选券过滤。

结论：
  当前主策略仍不替换：双低 + 到期过滤 + 缓冲带x2。
  下一轮优化优先级：
    1. 三层组合 + 降换手机制（看能否保留 11.88%/0.82 的收益质量，同时把换手降到 400% 附近）
    2. 下修 sleeve 精细化（接近回售/公司现金压力/下修历史等概率模型）
  不建议继续投入：强赎分层惩罚、单纯反波动 top20。
```

第二层重点优化已完成（2026-06-07，按优先级继续深入三层组合/下修/平滑）：

```text
新增：
  - src/backtest/run_priority_optimizations.py
  - docs/priority_optimizations.md
  - 本地报告 reports/priority_optimizations_2026-06-07.md/json/png

测试口径：
  - 全样本 2018-09-04 ~ 2026-06-03
  - IS 2018-09-04 ~ 2022-12-30
  - OOS 2023-01-03 ~ 2026-06-03
  - 每个版本同时跑 20bp 与 50bp

关键结果：
  - 推荐基线（双低+到期+缓冲x2）：
    20bp 全样本 10.86%/夏普0.80/换手383%，OOS 11.83%/夏普0.87；
    50bp 全样本 9.60%/夏普0.72。
  - 三层组合原版：
    20bp 全样本 11.88%/夏普0.82，但换手1496%；
    50bp 全样本降到 6.97%/夏普0.52，说明原版被成本打穿。
  - 三层组合+层内缓冲：
    20bp 全样本 12.19%/夏普0.84/换手648%，OOS 17.34%/夏普1.11；
    50bp 全样本 10.03%/夏普0.71，OOS 14.24%/夏普0.94。
  - 三层组合+月度调仓：
    结果接近层内缓冲，20bp 全样本 12.07%/夏普0.82，OOS 16.66%/夏普1.07。
  - 精细下修 sleeve：
    20% 和 30% 版本都不如预期；50bp 下明显被高换手拖累。
  - 20日平滑：
    换手最低（约306%），但收益和夏普弱，只作为高滑点环境下的防守备选。

重要现象：
  1. 三层组合加层内缓冲后，不只是降换手，OOS 收益/夏普也明显增强。
     说明三层组合原版可能被过度交易拖累，低频/缓冲有真实价值。
  2. 三层缓冲 IS 明显弱于 OOS，存在 2023-2026 regime 偏差风险；不能直接替换主策略。
  3. 精细下修 sleeve 变差，说明下修 alpha 不能靠简单静态过滤器堆出来，
     后续要回到回售压力、公司促转股动机、董事会历史行为等事件逻辑。

当前建议：
  - 不直接替换主策略。
  - 把「三层组合+层内缓冲」升级为新候选策略，与原主策略并行进入模拟盘候选。
  - 下一步若继续研究，做三层缓冲稳健性：不同层权重、持仓数、周/月频、动态滑点、分年份归因。
```

第三层收益/回撤优化已完成（2026-06-07，回应老板“主策略回撤偏大”的反馈）：

```text
新增：
  - src/backtest/run_drawdown_optimizations.py
  - docs/drawdown_optimizations.md
  - 本地报告 reports/drawdown_optimizations_2026-06-07.md/json/png

目标：
  不是单纯追收益，而是在收益不过度牺牲的前提下降低最大回撤。

核心结果（20bp）：
  - 主策略：10.86% / 回撤 -23.96% / 夏普0.80
  - 三层缓冲：12.19% / 回撤 -24.55% / 夏普0.84
  - 三层缓冲 + 市场温度MA60降至70%：11.50% / 回撤 -21.87% / 夏普0.88，
    OOS 14.52% / 回撤 -14.80% / 夏普1.05
  - 三层缓冲 + 市场温度MA60降至50%：10.99% / 回撤 -20.09% / 夏普0.89，
    OOS 回撤 -13.40%
  - 三层缓冲 + 波动目标14%：10.89% / 回撤 -18.44% / 夏普0.90，
    是回撤最低版本，但 50bp 下收益较弱
  - 三层缓冲 + 波动目标16%：11.34% / 回撤 -19.73% / 夏普0.89

负面/非主线结果：
  - 提高防守层权重没有明显压回撤，说明“偏债防守层”不能替代系统性降仓。
  - 提高分散度有帮助但不是主线，N约34 OOS不错，全样本回撤改善有限。
  - 主策略+三层缓冲双策略组合没有明显降低全样本回撤，说明两者路径相关性仍高。
  - 价格软约束会砍赢家，收益/夏普下降。
  - 回撤预算止损 OOS 好看但 IS 很弱，容易震荡中伤复利。

当晚候选分层（后续已被 2026-06-08 的现金仓位入引擎口径重跑修正）：
  - 稳健主线：双低 + 到期过滤 + 缓冲带x2
  - 收益候选：三层组合 + 层内缓冲
  - 回撤改良候选：三层组合 + 层内缓冲 + 市场温度MA60降至70%
  - 防守展示版：三层组合 + 层内缓冲 + 波动目标14%

下一步若继续优化：
  1. MA60 降仓版参数稳健性：MA40/60/80/100，降至60/70/80%，20/50bp + 动态滑点。
  2. 波动目标参数稳健性：目标波动12/14/16/18%，最低仓位50/60/70%。
  3. 分年份归因：看降仓到底在哪些年份降低回撤，是否依赖单一年份。

备注：第 1、2 项已在 2026-06-08 完成；当前研究侧回撤控制候选改为波动目标18%/底仓70%。
```

图表化与模拟盘环境第一版已完成（2026-06-07）：

```text
新增：
  - src/reports/build_charts.py
  - src/paper_trading/generate_signals.py
  - docs/charts.md
  - docs/paper_trading.md
  - docs/assets/priority_risk_return_2026-06-07.png
  - docs/assets/drawdown_risk_return_2026-06-07.png
  - docs/assets/drawdown_year_returns_2026-06-07.png
  - docs/assets/execution_cost_impact_2026-06-07.png

图表化：
  - reports/ 默认不进 Git，所以新增 build_charts，把关键 JSON 报告转成 docs/assets 下的可提交图片。
  - README、docs/drawdown_optimizations.md、docs/priority_optimizations.md 已嵌入图片。
  - 图内使用 S1/S2/E1 这类英文编号，避免 matplotlib 中文字体缺失；映射写在 docs/charts.md。

模拟盘：
  - 当前只做纸面信号，不接券商，不真实下单。
  - 已跑通 baseline_buffer：双低 + 到期过滤 + 缓冲带x2。
  - 已跑通 layered_ma60：三层组合 + 层内缓冲 + 市场温度MA60降至70%。
  - 当前本地数据最新信号日是 2026-06-03。
  - 输出在 data/paper/2026-06-03/<strategy>/orders.csv、candidates.csv、summary.md。
  - data/paper 不进 Git，避免提交每日流水、资金和持仓信息。

当前模拟盘结果提示：
  - baseline_buffer 在空仓状态下输出 20 条等权建仓建议。
  - layered_ma60 当前市场温度触发 70% 仓位，留 30% 现金。
```

2026-06-08 补充：现金仓位口径、参数稳健性、模拟盘闭环和学习文档已完成：

```text
回测引擎修正：
  - src/backtest/engine.py 的 target_weight_wide 现在支持单日权重和 < 1，剩余保留现金；
    权重和 > 1 时才归一化，避免误传参数造成杠杆。
  - 这让 MA 降仓和波动目标的降仓/回补/交易成本进入引擎，而不是只在净值上事后叠加。

重跑第二层重点优化：
  - 三层组合+层内缓冲：20bp 全样本 12.39%/回撤-24.36%/夏普0.86，OOS 17.63%/夏普1.13；
    50bp 全样本 10.25%/夏普0.73，OOS 14.58%/夏普0.96。
  - 主策略仍成本韧性最好；三层缓冲继续作为收益候选，不直接替换主策略。

重跑第三层收益/回撤优化：
  - 第三层脚本改为目标权重降仓口径后重跑：
    MA60降至70%：20bp 11.04%/回撤-22.49%/夏普0.84；50bp 8.51%/回撤-24.27%/夏普0.67。
    波动目标14%：20bp 11.18%/回撤-20.72%/夏普0.90；50bp 8.85%/回撤-22.82%/夏普0.73。
    波动目标18%：20bp 11.98%/回撤-21.36%/夏普0.89；50bp 9.71%/回撤-23.38%/夏普0.75。

新增参数稳健性脚本：
  - src/backtest/run_robustness.py
  - docs/robustness.md
  - 扫 MA40/60/80/100 × 降至60/70/80%，以及波动目标12/14/16/18 × 底仓50/60/70%。
  - 同时跑 20bp、50bp、30/50/80bp 动态滑点。
  - 动态滑点下波动目标18%/底仓70%最均衡：10.74%/回撤-23.24%/夏普0.81，OOS 14.20%/夏普1.00。

模拟盘闭环：
  - generate_signals 现在输出 orders/candidates/trades_template/summary，以及 candidate_scores.png、target_weights.png。
  - 新增 src/paper_trading/review_daily.py，读取 trades.csv 或 --assume-paper-filled，输出 review.md、
    positions_after.csv、reports/paper_daily_*.md，以及 trade_amount/order_status/slippage 三张图。
  - 新增 src/paper_trading/run_daily.py，批量跑 baseline_buffer 与 layered_vol18_floor70 的每日纸面流程，
    输出 daily_run.md、daily_turnover_by_strategy.png、daily_trade_amount_by_strategy.png。
  - 新增 src/paper_trading/weekly_report.py，汇总 7 天纸面模拟周报和执行图表，
    输出 weekly_report.md、weekly_turnover.png、weekly_trade_amount.png、weekly_order_status.png。
  - 已跑通 baseline_buffer、layered_ma60、layered_vol18_floor70 的信号和纸面复盘。

外部模拟盘：
  - 在不能开券商模拟柜台的前提下，选择聚宽 JoinQuant 作为外部云端模拟盘。
  - 新增 platforms/joinquant/baseline_buffer.py：可复制到聚宽策略编辑器的独立脚本。
  - 新增 platforms/joinquant/README.md：记录聚宽模拟盘设置、运行口径、观察清单和已知差异。
  - 聚宽第一版只迁移 baseline_buffer 的核心：双低 + 缓冲带x2，09:05 生成目标、09:35 下模拟单、14:55 观察持仓。
  - 已知差异：本地主线包含到期≥1年过滤；聚宽第一版暂未完全复刻该过滤，聚宽结果只用于外部执行观察，不替代本地研究结论。
  - 2026-06-08 聚宽回测暴露全现金问题：旧版在 2026-05-06 对 2026-04-30 生成候选为空，随后因非周度调仓日继续保持现金。
    已修复：直接用 bond.CONBOND_DAILY_CONVERT 作为可转债候选来源，不再依赖 get_all_securities(types="conbond")；
    若账户仍空仓，即使不是每周第一个交易日也继续尝试首次建仓；并增加 candidate build 调试日志。
  - 同日继续排查聚宽全现金：v4 已改为按 6 位 bond_code 合并转股溢价率表与价格表，并新增 baseline_buffer_v4.py 供用户显式复制。
    用户回测日志显示 convert_rows=310、price_rows=310，但 merged_candidates=0；merge sample 中 conv 与 price 的 bond_code 已一致。
    当前判断：问题大概率不是证券池或价格缺失，而是 close / convert_premium_rate 在聚宽返回格式下被 pd.to_numeric 转成 NaN 后全部 dropna。
    已完成 v5：新增 baseline_buffer_v5.py；增加 raw_merge_rows、close_notna、premium_notna、positive_close_rows、原始样例日志，并实现去 `%`、中文百分号、逗号和空白的数值清洗。

私人学习区：
  - 新增 08_回测引擎如何搭建.md
  - 新增 09_模拟盘环境如何搭建.md
  - 新增 10_极简策略回测逐行解释.md
  - 新增 11_小白阅读仓库指南.md
```

2026-06-08 历史接力点（已被上方 2026-06-09 最新接力点覆盖）：

```text
已完成阶段 5 模拟盘环境第一版。
研究侧当前主策略暂不替换：
  - 稳健主线：双低 + 到期过滤 + 缓冲带x2
  - 收益候选：三层组合 + 层内缓冲
  - 已实现模拟盘 MA降仓观察策略：三层组合 + 层内缓冲 + 市场温度MA60降至70%
  - 已实现并进入纸面并行跟踪的回撤控制候选：三层组合 + 层内缓冲 + 波动目标18%/底仓70%

执行验证侧已经能生成纸面候选池、调仓建议、成交模板、日终复盘和图表。
每日批量入口和周报入口已经跑通：
  - py -3.14 -B -m src.paper_trading.run_daily --assume-paper-filled --update-positions
  - py -3.14 -B -m src.paper_trading.weekly_report
  - 当前同一信号日再次运行时，因为两套策略已在目标权重上，计划换手为 0%。
外部云端模拟盘已选聚宽，脚本在 platforms/joinquant/baseline_buffer.py；当前还在聚宽平台兼容排错，尚未确认建仓跑通。最新显式版本为 platforms/joinquant/baseline_buffer_v5.py，下一步让用户复制 v5 后短回测 2026-05-01 ~ 2026-06-05，检查 raw_merge_rows、close_notna、premium_notna、positive_close_rows、merged_candidates 和 ORDER 日志。
2026-06-08 已更新数据并启动两套模拟盘：baseline_buffer 与 layered_vol18_floor70。
当前数据源转债日线最新仍为 2026-06-03，所以首日信号日为 2026-06-03。
已用 --fresh-start 从空仓生成首日建仓订单，并用 --assume-paper-filled --update-positions 初始化纸面持仓：
  - baseline_buffer：20 只，权重和 100%
  - layered_vol18_floor70：21 只，权重和 100%
2026-06-08 已按用户要求把执行层、强赎/信用监控、组合约束、下修 sleeve、低相关子策略和仓位层全部统一试了一轮：
  - 新增 src/backtest/run_practical_optimizations.py
  - 新增 docs/practical_optimizations.md
  - 新增 docs/assets/practical_risk_return_2026-06-08.png
  - 动态滑点下，主策略为 10.00%/回撤-25.03%/夏普0.74；
    layered_vol18_floor70 为 10.53%/回撤-23.06%/夏普0.79，仍是最均衡优化候选。
  - 执行层跳过低流动性/最多新增5只会明显降回撤，但平均仓位约76%，收益降到约7%，不替换主策略。
  - 强赎硬过滤和分层惩罚削弱收益，保留为监控/禁止新买规则，不作为 alpha 规则。
  - 低评级规则使用当前评级快照，有前视偏差，只能作为实盘监控参考。
  - 下修 sleeve、偏债腿、低相关组合没有足够稳定增量，暂不进入当前纸面跟踪组合。
下一步不再是搭框架，而是先把聚宽候选池生成跑通，同时连续记录本地纸面成交、未成交原因和滑点，并每周用 weekly_report 检查执行质量。
```

2026-06-08 历史下一步（仅供追溯，不作为当前优先级）：

```text
优先选项 A（外部模拟侧）：验证聚宽 baseline_buffer v5。
   已有：platforms/joinquant/baseline_buffer.py 和 platforms/joinquant/README.md。
   下一步：
     - 让用户复制 platforms/joinquant/baseline_buffer_v5.py 后先短回测 2026-05-01 ~ 2026-06-05。
     - 检查 candidate build 日志里的 raw_merge_rows、close_notna、premium_notna、positive_close_rows、merged_candidates。
     - 只有 merged_candidates > 20 后，再检查 09:35 是否发可转债订单、14:55 是否输出持仓。
     - 若 merged_candidates 仍为 0，把 raw numeric sample 日志发回来继续定位。
     - 如果聚宽无法识别可转债表字段或无法下单，先记录错误日志，再按平台字段做最小兼容修正。

优先选项 B（本地执行验证侧）：开始纸面模拟成交记录。
   已有：generate_signals、review_daily、run_daily、weekly_report 已跑通，
   能生成信号、订单、成交模板、日终复盘、每日汇总、周报和图表。
   下一步：
     - 每天先更新数据；若信号日推进，运行 run_daily 处理 baseline_buffer 和 layered_vol18_floor70。
     - 根据 trades_template.csv 把模拟成交结果追加到 data/paper/trades.csv。
     - 每日检查 daily_run.md、review.md 和图表，确认滑点、未成交、持仓变化。
     - 每周运行 weekly_report，连续 2~4 周比较真实滑点、换手、未成交情况。

优先选项 C（研究侧）：暂缓密集参数扫描。
   2026-06-08 已把此前列出的实盘前执行可行性方向统一试完。
   后续只有在真实滑点显著高于 30/50/80bp proxy 时，再回头做更低换手版本；
   当前不再新增纸面跟踪策略，避免记录质量被过多版本稀释。

真实执行口径必须写清：
   - 信号仍然 t 日收盘产生，t+1 执行；
   - 遇到停牌或成交额太低，不强行成交，日志中记录 skipped；
   - 每次模拟盘先按推荐版本跑 2~4 周，再决定是否谈实盘。

回写要求：
   做完后立刻更新本 AGENTS.md、README.md；
   若写了小白解释，放 00_私人学习；
   若是内部判断/担忧/失败尝试，放 01_项目交流。
```

战略判断（与用户共识）：单一双低信号的夏普已接近天花板（回测约 0.83，实盘估 0.5~0.6），
靠信号微调难再显著提升。若验证夏普确实提不动，应换优化目标，而不是继续硬抠信号：

```text
方向1（先快验，提夏普未测项）：风险加权（反波动/风险平价）替代等权 + 信号平滑（双低分滚动均值）
  —— 机制最硬、最不易过拟合，一次性测完看是否值得，预计增量有限
方向2（更可能有价值）：转向「实盘前验证」——进阶段 5 模拟盘 + 实盘前检查 + 上面的成本压力测试。
  老板要的是能被验证的执行证据；一个诚实标注实盘打折、低换手、有纸面交易记录的策略，比抠高 0.1 夏普更有价值
方向3（组合层提夏普，唯一真分散收益）：把双低 + 一条低相关腿（如偏债 carry/YTM、下修 sleeve）
  做成小型多策略组合，靠正交分散抬组合夏普，而不是perfect单一策略
```

运行方式（仓库根，按顺序）：

```text
python -m src.data.fetch_cb_list      # 横截面快照 + 质量报告
python -m src.data.fetch_daily        # 转债与正股日线（增量，--limit N 取样）
python -m src.data.build_panel        # 转债收盘价面板 + 日线质量报告
python -m src.data.build_double_low   # 历史双低面板（双口径互验）+ 报告
python -m src.data.coverage_audit     # 本地数据覆盖率、新鲜度和失败清单审计
python -m src.backtest.run_backtest   # 基线回测 + 参数扫描 + 净值图
python -m src.backtest.run_filters    # 风控过滤逐个评估 + 缓冲带对比
python -m src.backtest.run_enhance    # 信号增强 + 择时，样本内外验证
python -m src.backtest.run_downward   # 下修事件研究 + 预判策略
python -m src.backtest.run_weighting  # 双低分配比(价格vs溢价率)扫描
python -m src.backtest.run_execution  # 成本/滑点压力测试 + 缓冲带执行可行性评估
python -m src.backtest.run_optimizations # 多方向优化实验
python -m src.backtest.run_priority_optimizations # 第二层重点优化实验
python -m src.backtest.run_drawdown_optimizations # 第三层收益/回撤优化实验
python -m src.backtest.run_robustness # MA降仓/波动目标参数稳健性检查
python -m src.backtest.run_practical_optimizations # 实盘前执行可行性统一实验
python -m src.backtest.run_diagnosis # 组合分散前提诊断（两腿相关性/分年归因）
python -m src.backtest.run_signal_lab # 信号腿实验室（8 条腿单测 + 相关性矩阵）
python -m src.backtest.run_portfolio_combo # 多腿组合验证（风险平价 RP_three）
python -m src.backtest.run_rp_robustness # RP_three 稳健性检验（参数/配比/分年/滚动）
python -m src.reports.build_charts # 生成 docs/assets 下的可提交图表
python -m src.paper_trading.generate_signals --strategy baseline_buffer # 模拟盘主策略信号
python -m src.paper_trading.generate_signals --strategy layered_vol18_floor70 # 模拟盘回撤控制候选信号
python -m src.paper_trading.generate_signals --strategy layered_ma60 # 模拟盘 MA降仓观察信号（可选）
python -m src.paper_trading.review_daily --date 2026-06-03 --strategy baseline_buffer # 模拟盘日终复盘
python -m src.paper_trading.run_daily # 每日批量跑两套纸面跟踪策略
python -m src.paper_trading.weekly_report # 生成纸面模拟周报和执行图表
产物：data/ 下各类面板，reports/ 下各阶段报告与净值图（均不进 Git）
```

---

## 8. 关键未决问题

```text
1. 能否拿到足够可靠的历史数据，尤其退市转债和强赎事件
2. 纯双低在 2023~2026 是否还有稳定超额
3. 加信用和强赎过滤后，收益是否仍能覆盖交易成本（已部分回答：强赎/信用不进推荐组合，到期过滤有效）
4. 小资金实盘的滑点和手工执行成本会吃掉多少收益（已用 proxy 压测；还需要模拟盘真实成交日志验证）
5. 什么情况下策略必须降仓或暂停
```

这些问题不靠拍脑袋回答，靠阶段 1 到阶段 3 的数据和回测逐个证伪或证实。

---

## 9. 更新协议

每次收工，按这个顺序回写，保证下一个接力的人或 agent 能无缝接上：

```text
1. 更新第 7 节"当前状态"：把这次做完的挪到"已完成"，更新"进行中"和"下一步"
2. 如果路线图阶段状态变了，同步第 5 节
3. 如果做了影响方向的决策，写进外层私人 charter 的决策记录（见第 11 节），不写这里
4. 顶部"最近更新"日期改成今天
5. commit，信息写清这次做了什么；确认仓库 Private 后再 push
```

提交信息用陈述句写清改动，不堆形容词。一次提交只做一件相对完整的事。

---

## 10. 边界：哪些东西不进本仓库

这个仓库对外，措辞和内容都要专业自信。以下三类东西有各自的去处，不要混进来：

```text
小白概念讲解、入门数学、学习路线   放外层 00_私人学习/，只给项目负责人本人看
内部顾虑、失败尝试、粗糙想法、参数讨论   放外层 01_项目交流/
影响方向的高层决策与决策理由        放外层 项目状态与下一步.md 的决策记录
```

本仓库只留：能复现的代码、对外能讲清的文档、回测报告，以及本工作交接文件。

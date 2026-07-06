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

> 这一节是活的。每次开工读它确认接力点，收工按第 9 节回写。最近更新：2026-07-06（新窗口续）。

## 2026-07-05 到 06 新窗口：dl_dv_blend 重建 + 真实滑点工具 + 前沿探查 + 业绩预告困境大工程到闸门（最新）

```text
三件事：收尾 dl_dv_blend 纸面重建、把真实滑点管道做顺手、诚实探前沿外推的数据可得性。

一、dl_dv_blend 纸面重建完成（上窗口 ★未完成★ 已闭合）：
  跑 run_daily --assume-paper-filled --update-positions。dl_dv_blend 首日全建仓 39 只
  （原无持仓，故 39 单全 BUY、换手 100%、仓位 100%，属预期）；positions.csv 现四套齐
  （baseline 20 / layered 20 / rp_three 51 / dl_dv_blend 39）；其余三套 0 换手
  （rp_three 0.40% 微漂移）。仪表盘 dashboard_2026-07-05.html 自动重建，Edge headless
  真渲染验证通过：Paper NAV 四条线（dl_dv_blend 首日平在 1.0 的紫线）、主策略卡片仍
  19.11/1.47、健康行四套信号日全 2026-07-03。dl_dv_blend 代码上窗口已 commit+push
  （abef5e3），本窗口是重建加验证，data/paper 与 reports 属 gitignore 产物、无新提交。

二、真实滑点管道读通 + prepare_fills 工具（commit 9aea3cc，单测 130 到 139）：
  管道本就完整：generate_signals 出 trades_template（含 planned_price），用户把真实
  actual_price/actual_amount 填进 data/paper/trades.csv，review_daily(_slippage_bp) 与
  weekly_report(_calc_slippage_bp) 算 slippage_bp=(actual-planned)/planned×10000
  出滑点图与周报。缺的只是真实成交价来源。近期现实来源是手工模拟记录（聚宽仍卡 SECINFO、
  产不出成交）。新增 src/paper_trading/prepare_fills.py 降门槛：gather_pending 把四套
  跟踪策略最新模板的待成交行汇成 data/paper/fills_todo.csv（剔已记录 order_id、默认只认
  run_daily 规范策略集、不翻退休或观察版）；commit_fills 把填了成交价的行按 order_id
  去重替换、原子写并入 trades.csv。TDD 9 用例；端到端实测填 30bp 滑点、commit、review_daily
  出平均滑点 29.96bp，链路真通（实测后已把 trades.csv 还原空表头，不留假成交）。
  docs/paper_trading.md 加“如何看到真实滑点”一节 + 策略表补 dl_dv_blend（三套变四套）；
  README 同步。

三、前沿外推数据可行性探查（docs/factor_scan_2026-07.md 第六节，诚实探查不硬做）：
  用 akshare MCP 逐项探正股信用类基本面 + 可转债事件类数据能否【逐时点无前视】拿到。
  结论：绝大多数被快照或滞后卡住，唯一一条真线索是业绩预告困境筛。
    可拿（无前视）：业绩预告 stock_yjyg_em，带公告日期列、深史回 2008、东财数据中心可达，
      可 lag 到披露日做随时间变化的 eligible 掩码（与 stock_quality_mask 同构、不需事件引擎）。
    拿不到或前视：股权质押（历史日返空、只给近期快照）、ST 退市（只当前名单）、审计非标
      （无结构化历史序列）、商誉减值（报告期给、随年报滞后约 4 月）、强赎与回售时间线
      （只当前快照，无“何时触发”的历史事件线；事件 alpha 还需事件驱动引擎，属 runner
      UNSUPPORTED_MODES）。东财 push2his 本机仍不可达；新浪对退市正股返空不影响业绩预告（走东财）。
  正交性核查（FY2022 报告期真恶化首亏/续亏/增亏）：落在 935 只 CB 正股上 96 只（10.3%），
    其中 0 只 <2 元、87 只 ≥2 元，与仙股筛重叠率 0%，是价格维度看不到的正交困境信号，
    正是设想的“非仙股型信用尾部”人群。但三条硬约束：盈利亏损离可转债违约很远（首亏不等于
    违约、债底托底）、一年剔约 10% 剔除面太大（误伤与牛年让利风险，与已证伪价格信号同失败
    模式）、本节只做覆盖核查没跑回测。是数据线索、不是可用因子，能否同时抬年化和夏普完全未验证。

四、业绩预告困境筛大工程执行到闸门（用户拍板“直接上完整大工程”后，2026-07-06，factor_scan 第七节）：
  按科学顺序先做违约事件研究闸门，闸门失败、当场证否、没烧完整回测。建成可复现基础设施
  （结论为负也留用）：fetch_earnings_warning.py（抓 2017 到 2026 共 38 期、22292 条困境事件、
  2928 只正股、零失败）+ filters.earnings_distress_mask（无前视困境掩码，与 stock_quality_mask
  同构、不需事件引擎）+ run_earnings_distress.py（闸门）。TDD 新增 11 测，单测 139 到 150。
  闸门结论：困境券尾部率是干净券的 3 到 5 倍（真实尾部风险），但均值与中位前瞻收益在
  60/120/250 交易日全都更高（均值差 +0.45/+1.23/+2.04pp，退市券按停牌前最后价计入崩塌后仍成立）。
  剔困境券是削尾同时让利、又一个用收益换安全的防御滑块，够不到“同时抬年化和夏普”。对抗核实三管齐下
  （幸存者偏差修了结论没翻、看均值不只看中位、新鲜困境 90 天窗口唯 60 日短暂略跑输 -0.33pp 但很快反转）。
  收手：不往下跑完整回测；基础设施保留，若要当纯削回撤防御 sleeve 试再说（已有 cb_lowvol、
  深度价值 blend 更便宜更正交）。

待用户拍板（策略方向，不擅自决定）：
  1. 业绩预告困境大工程已执行到闸门并诚实证否（见上四）。【2026-07-06 用户已定：不把它当防御
     sleeve 试】，因为已有 cb_lowvol、深度价值 blend 更便宜更正交。基础设施保留、不再推进。
  2. dl_dv_blend 攒够 2 到 4 周执行证据后的去留（与 baseline 比真实回撤/换手/滑点）。这是当前
     唯一悬着的策略方向决定，需先积累真实执行数据才能定。

下一步优先级：
  1. 日常闭环照常（fetch_daily 到 run_daily），四套纸面策略。执行证据期已自动化
     （2026-07-06，单测 150 到 161）：新增 src/paper_trading/auto_fills.py，交易日自动抓
     新浪实时盘口记成交价进 trades.csv（SPOT 窗口内买单吃卖一/卖单砸买一；窗口外降级今开
     AUTO_OPEN 与引擎 t+1 开盘同口径；t+1 纪律；幂等；停牌券跳过不硬造价）。首日实测：
     dl_dv_blend 39 单里 38 单自动入账（AUTO_OPEN 平均滑点 14.15bp、最大 117.65bp，
     周五收盘到周一开盘跳空），113644 当日停牌正确跳过、复牌自动补。
     计划任务：用户已注册过第一版，但实测发现 PowerShell 建任务的隐藏默认值
     DisallowStartIfOnBatteries=True 会让笔记本用电池时 09:35 静默不启动（任务卡 Queued）；
     另外内联 cmd 长命令行引号太脆、ps1 无 BOM 中文乱码、bat 需 GBK+CRLF。已全部修复：
     改走 run_auto_fills.bat 包装（GBK+CRLF、路径自算、已端到端验证日志正常落盘）、
     ps1 加 AllowStartIfOnBatteries + BOM + 覆盖注册前先停旧实例。
     ★待用户重跑一次★（覆盖旧任务，一条命令注册两个任务）：
       powershell -NoProfile -ExecutionPolicy Bypass -File "C:\Users\21696\Desktop\convertible bond\02_strategy_repo\platforms\windows\register_auto_fills.ps1"
     之后每交易日 09:35 记成交、20:00 跑闭环全自动，日志 data/paper/*.log。手工例外用 prepare_fills。

  1b. 晚间闭环也已自动化（2026-07-06，单测 161 到 171）：新增 src/paper_trading/evening_loop.py，
     完整五步链 fetch_cb_list → fetch_daily → build_panel → build_double_low --include-historical →
     run_daily --assume-paper-filled --update-positions；交易日守门、失败停链；配 CB_EveningLoop
     计划任务每天 20:00（注册脚本同上）。端到端实测通过（RC=0、四套信号、日报、仪表盘全出）。
     实测抓出并修复两个真雷（都写进 12 号排错清单一类的教训）：
     ① build_double_low 不带 --include-historical 会把 935 只真全历史面板塌回 315 只
       （2019 年剩 1 只，幸存者灾难复发，仪表盘假数字 9.24/0.71），是 07-05 面板迁移漏改
       日常调用点的同类病，被真渲染验证纪律当场抓住。已修 STEPS 加 flag + 面板重建回
       935/702297 行 + 仪表盘重建验证 19.11/1.47 回归。
     ② 同一信号日重跑会因价值字段日内刷新重新排序、生成第二版订单，订单号与已记账成交
       撞车（滑点记录静默缺口）。已修 generate_signals 守门：一个 (信号日, 策略) 只生成
       一次订单（--regenerate 强制重出），与引擎"一个信号日只调仓一次"纪律对齐。
     遗留说明：2026-07-06 晚曾在残缺面板上重生成过一版 07-03 订单并按纸面口径入了持仓
     （rp_three 换 8、dl_dv_blend 换 5、layered 换 2），保持现状不回滚（缓冲带纪律下次
     信号日自会收敛）；其中 5 笔 dl_dv_blend 卖单订单号与当日已记账买单撞车、真实成交
     不再补记，周报会如实显示该缺口。
  2. 聚宽两轮实测已闭环（2026-07-06，用户两次贴回日志）：第一轮定位 StockOrder 强制
     100 整数倍 + 分钟级假停牌；第二轮天级 + 1000 万资金复测，取整问题消失（lot_size=100
     修法有效）但 20 只依然全部"今日停牌"拒单，天级假设证伪。结合 06-10 get_price 对可转债
     返回全 NaN 的旧证据，判定聚宽回测引擎无可转债行情、不支持可转债成交（平台能力边界）。
     已按预先写死的决策规则处置：脚本 diagnostic_only 默认 True（只跑候选池对照、不发单），
     聚宽降级为云端候选池交叉核对，执行证据全部走本地 prepare_fills 手工记录。
     可选低成本探针：聚宽模拟交易走实时行情路径，想试时把 diagnostic_only 改回 False
     挂一天即可，预期不高、不阻塞任何事。
  3. 前沿外推：价格类信号、组合配权层、业绩预告困境全部证否或封板；再要外推只剩事件驱动
     引擎 + 回售/强赎时间线数据（更大工程），或换数据源做行业中性等未试方向。
  4. 每月跑一次 fetch_history 定稿新退市券；业绩预告缓存每季度增量补新报告期。
```

## 2026-07-05 深夜：跑输年归因 + 三因子实验，抓出一个真信号接力点

```text
用户问三件事：给策略提优化方向、为什么有些年跑不过指数、可转债市场还有无可用因子。
用数据回答，不拍脑袋：先补数据源（真实抓齐全部 935 只券的正股日线，覆盖 41.6%→100%，
含退市正股，512 只零失败），再跑三路真实回测实验 + 对抗核实。

一、为什么跑输指数（真全域归因）：只有两个跑输年，且都是单点事件不是策略性缺陷。
  2023（-5.59% 对指数 -0.5%）几乎全来自 128100 搜特一只券爆雷：引擎反事实剔除它，
    2023 从 -5.59% 变 +1.31%、全样本 CAGR 18.51%→19.37%。
  2025（+10.33% 对 +18.7%）是股性大年跑输：策略持仓偏债性/低估，够不到高转股价值的
    强股性券吃到的 beta。这是双低策略的结构性取舍（换回撤保护），非 bug。

二、防爆雷实验（run_tail_credit.py，最有价值的产出），一个真信号：
  证伪：价格类前置信号全废（conv_value 速度、债价速度、因果下修计数）。搜特崩塌太快
    （conv_value<30 首日 05-18 晚于债价<50 的 05-10），任何速度/计数信号只截尾+误杀
    反弹券+牛年大让利+OOS 夏普降，与已否决的债底破位同病。稀释（提 N）降回撤但牛年
    让利超标；单券/发行人上限在 N=20 等权下不 binding。
  真信号：【正股质量筛】正股 close<2 元剔除。不是预测崩塌时点，而是永久回避低价正股
    对应的信用尾部券（搜特型爆雷都走"正股先长期仙股化→面值退市→转债归零"，搜于特正股
    2020 年就<2 元，早三年即排除）。全窗口只剔约 18 只、日均 4 只，几乎不误伤主流券。
    100% 正股覆盖下实测（10bp 主口径）：CAGR 18.51→19.11、夏普 1.37→1.47、回撤
    -18.62→-16.61、OOS 夏普 0.77→1.06，且 2023(+6.0pp)/2024(+2.0pp)/2025(+1.6pp)
    三年全升。覆盖从 41.6%→100% 后反而更干净，不是覆盖偏斜假象。
  落地：filters.stock_quality_mask(min_stock_price=2.0)，缺正股从宽、无前视，默认不进
    推荐组合。是否纳入主策略 baseline_buffer 属策略决策，留给用户决定（详见下"待用户拍板"）。
  边界：只防"正股先仙股化"型，不覆盖高价强赎踩踏/流动性挤兑/突发违约；K 档轻度过拟合。

三、新因子快测（docs/factor_scan_2026-07.md）：
  amplitude 低振幅腿：单腿 OOS 夏普 1.14（防御画像好），但与 cb_lowvol 周收益相关 0.89
    （同属低波家族），作独立腿增量有限；作 cb_lowvol 防御 sleeve 等权搭档抬样本外夏普
    +0.15。已加入 signal_lab 腿库 + signals.amplitude_signal 可复用；未改在用组合默认配置。
  stk_mom 第四腿（RP_four）：reject。OOS 夏普不升反降（20bp -0.11、50bp -0.12），
    全样本夏普退化 -0.19；分年归因显示收益全集中在 2025/2026 股性年、2018-2024 连年负贡献，
    单一 regime 依赖；等权对照同样退化，排除配比失误。归档 run_rp_four_leg.py。

数据/工程：正股日线补齐到 935/935（真实、零失败）；新增 run_tail_credit / run_rp_four_leg
两个可复现脚本；filters.stock_quality_mask + signals.amplitude_signal 两个纯函数；
signal_lab 腿库加 amplitude。新增 tests/test_factor_scan.py 4 用例（正股质量筛从宽、
振幅信号、因果下修无前视），全套单测 121→125 全过。修一处自纠：run_rp_four_leg 结论
文案本已写死"OOS 零增量"，全覆盖下真值是 -0.11（净损），改为按 d20/d50 动态陈述
（正是本项目反复强调的"报告文案也是代码"）。

【用户已拍板：纳入主策略，2026-07-05 晚】正股质量筛正式装进 baseline_buffer。
  实现：新增 filters.main_strategy_eligible（到期过滤 AND 正股质量筛），主策略选券资格
  统一由它构造；generate_signals 的 baseline_buffer 分支与 dashboard.collect_backtest
  共用此一处，纸面盘选券与仪表盘回测口径一致。新增 1 个测试（主策略资格 AND 正股质量筛），
  单测 125→126 全过。
  主策略新口径（10bp，此为 baseline_buffer 从此的规范数字，旧 18.51/1.37/-18.62 作废、
  仅 Git 历史留档）：CAGR 19.11%、夏普 1.47、回撤 -16.61%、对中证转债超额年化 11.41%、
  年化换手 852%（与旧 848% 基本持平）、2023 修正到 +0.41%、2024 +32.21%、2025 +11.89%。
  纸面盘已用新口径重建：baseline_buffer 一次性换掉 1 只仙股正股券（1买1卖19持有、换手10%），
  layered/rp_three 未纳入该筛、维持不变（0 换手）。仪表盘 dashboard_2026-07-05.html 已重建、
  口径标注更新为"正股质量筛(正股<2元)"、Edge headless 真渲染验证通过（主策略卡片 19.11/1.47）。

同日再问"主策略能否加因子做组合优化"，实测组合层前沿（run_main_combo）：
  加防御腿（cb_lowvol 低波）做组合能全面改善风险指标（夏普/回撤/样本外/抗成本），
  但一律以降年化收益为代价，无免费午餐，是"用收益换安全"的滑块。组合层与 RP_three 族
  同源，收敛到"主偏进攻 vs 防御组合"两条平行线。用户拍板：把最均衡的双低50%+RP_three50%
  做成防御 blend 候选 dl_rp_blend（multi_leg.build_dl_rp_blend_weights），进纸面盘
  并行跟踪、不替换主策略。真全域 20bp：回撤 -18%→-12%、样本外夏普 0.73→0.90、
  50bp 样本外 0.49→0.65，只让约 1.7pp 年化。全链路加策略已扫齐（generate_signals 分支+
  choices、run_daily DEFAULT_STRATEGIES+choices、review_daily/weekly_report choices、
  dashboard._PAPER_STRATEGIES），新增 2 个 blend 测试，单测 126→128 全过。纸面盘现 4 套：
  dl_rp_blend 首日建仓 59 只（双低20+RP_three腿的并集）、100% 换手属预期；其余 3 套 0 换手。
  仪表盘重建、Paper NAV 现 4 条线、Edge headless 真渲染验证通过。

同日再问"能否同时提高年化和夏普（把前沿往外推）"，三路实测（docs/factor_scan_2026-07.md 第五节）：
  诚实结论：现有数据里没有能同时干净抬高年化和夏普的策略变更；唯一不牺牲夏普就能抬净年化的是执行成本。
  ① 事件 alpha：改进下修腿 reject（事件 alpha 在生效日前兑现、日线持仓期错过窗口，要吃需事件驱动
     引擎+回售时间线数据 UNSUPPORTED_MODE）；强赎博弈腿 reject（高风险非高收益）。但发现深度价值篮子
     deep_value_signal（低转股价值深度OTM + 价贴债底各半 rank）：单腿 OOS 夏普 1.22；双低50%+深度价值50%
     在 target-weight 路径全面优于 dl_rp_blend（RP_three 版），全 14.5/1.40、OOS 夏普 1.01、50bpOOS 0.80
     对 dl_rp_blend 14.13/1.37/0.90/0.65，仅回撤略逊。但它与双低相关 0.77（非正交）、仍让约 1.3pp 全样本
     CAGR（IS 牛市让利），抬夏普/样本外但不抬全样本年化，是滑块更优点非"两个都涨"。已把 deep_value_signal
     写进 signals.py 并加进 run_main_combo 前沿（可复现），加 1 个测试。
  ② 信用尾部扩展 reject（8 变体全否）：正股质量筛 K=2.0 已吃尽廉价"移除亏损"alpha，更严红线/流动性
     尾部/正股大跌/债底极端全是截尾+误伤+牛年让利；再抬需 ST/财务/质押/现金流基本面数据。
  ③ 执行成本敏感度（唯一真杠杆）：成本对净 CAGR 高度线性，每 +10bp 单边 ≈ 降 1.0pp 净年化；真实滑点
     每比模型低 10bp 白捡约 +1pp，压到 10~20bp 值 +1~3pp、零策略风险。降换手不划算（buffer x3 毛 alpha
     损失是成本节省近 10 倍）。执行证据期最该盯真实成交价 vs 计划价的滑点分布，不是降换手。
  单测 128→129 全过（新增 deep_value_signal 测试）。

  【已执行 2026-07-05：用户拍板把防御 blend 换成深度价值版】dl_rp_blend 已在全链路替换为 dl_dv_blend
  （双低50% + 深度价值篮子50%）：新增 multi_leg.build_dl_dv_blend_weights + generate_signals 的
  dl_dv_blend 分支（含 deep_value 依赖东财价值序列字段的覆盖度护栏，复用 _rp_three_signal_date）；
  全链路 choices/DEFAULT_STRATEGIES/_PAPER_STRATEGIES 已把 dl_rp_blend 换成 dl_dv_blend；
  positions.csv 里 dl_rp_blend 的 59 行孤儿已清理。build_dl_rp_blend_weights 与 dl_rp_blend 名称仅
  保留在 run_main_combo 作研究对照行。新增 dl_dv_blend blend 测试，多腿测试 8 全过。
  ★未完成，交给新窗口★：还没跑 run_daily 重建 dl_dv_blend 纸面持仓（它现在无持仓、首日会全建仓）
  + 重建仪表盘 + Edge headless 真渲染验证。这是新窗口第一件事。

下一步优先级：
  1. 日常闭环照常（fetch_daily → run_daily），现跟踪 4 套纸面策略。主策略含正股质量筛。
     正股日线已全覆盖，建议 fetch_daily 纳入常规增量维护。
  2. 【执行证据期是当前最高价值项】攒 2~4 周真实纸面成交，盯真实成交价 vs 计划价的滑点分布，
     把有效单边滑点从模型的 30~50bp 压到 10~20bp 值 +1~3pp 净年化、零策略风险（③ 的结论）。
     同时比 baseline_buffer 与防御 blend 的真实回撤/换手，决定 blend 去留与是否换成深度价值版。
  3. layered/rp_three 是否也纳入正股质量筛未测，低优先。聚宽 SECINFO 仍等用户。
  4. 若要真把前沿往外推（同时抬年化和夏普），只能补数据源：正股基本面（ST/财务/质押/商誉/现金流）
     做非仙股型信用尾部筛，或回售/强赎公告时间线 + 事件驱动引擎吃下修/强赎事件 alpha。都是大工程。
```

## 2026-07-05 晚间：第二次全仓库逐行审查，修复 33 处接力点

```text
背景：用户要求再次逐文件逐行审查全仓库（真全历史面板重建后的新代码只审过一轮），
有 bug 立马修，修完更新全部文档。做法：12 路并行审查代理 + 每条发现 2+1 对抗核实，
代理中途撞会话限额（2 路审查 + 大批核实没跑成），于是全部约 80 个源文件由本人
逐行重读一遍、75 条疑似发现逐条核实，确认 33 处真问题并全部修复。全程 TDD，
单测 104 → 121 全过。

一、数据层修复（危害最大的一组，全是"同类病 #1 新鲜度锚定"的变种）：
  1. benchmark.py 基准指数缓存永久冻结：文件存在就直读、从不更新，实测冻在 06-04，
     所有超额对比静默失真。改 mtime TTL 1 天 + 重抓失败退回旧缓存并警告；固定日期
     "2025-01-01"的有效性校验改为"距今 30 天"动态口径。修复后主策略对中证转债
     超额年化 10.91% → 10.82%（新鲜基准），属数据修复不是策略变化。
  2. fetch_value_analysis / fetch_adj_logs 抓取失败写空缓存：历史券走永久缓存口径，
     一次网络抖动就把该券永久钉成"无数据"，断点续跑永不重试；adj 失败还会用空表
     覆盖真实下修记录。改为失败不落盘、退回旧缓存并警告（数据源明确返回空才落盘）。
  3. fetch_stock_daily 的 end_date 写死 "20261231"：2027 年起正股数据静默消失的
     定时炸弹。改远期上限。
  4. fetch_history "文件存在即跳过"漏洞：运营期内退市的券，日线文件是 fetch_daily
     存续期写的中途态，尾段永远缺失。加定稿名册 cb_history_finalized.json
     （尾日早于 2026-06-01 的存量自动入册），运营期内退市券会重抓一次补尾；
     另排除"已公告未上市"的待发券。建议每月跑一次 fetch_history 定稿新退市券。
  5. save_daily 改原子写；akshare spot 合并加 drop_duplicates；panel 停牌缺口改
     集合差并对损坏 CSV 打警告；fetch_daily --limit 模式探测券改从全量活跃券挑
     （避免退化回按双低分挑）；探测打印"领先数据不入库"的错话改掉。
  6. build_double_low：stock_code 为 NaN 时 zfill 成 '000nan' 绕过护栏的死代码修正；
     va 缓存缺列改 reindex 防 KeyError；报告"覆盖 100% 全程可信"改动态取数。

二、引擎与组合层：
  7. 引擎权重模式的分数门槛（本轮最重要的逻辑修复）：旧实现把权重行 reindex 到
     "可交易且当日分数非 NaN"的候选上，分数缺失的持仓被静默当 0 权重卖出；而
     topn_weights 塌缩护栏日恰恰给分数缺失的券保留权重，护栏被引擎击穿。
     改为权重只受"次日可交易"约束。真数据验证：RP_three 全指标与 07-05 逐位一致
     （健康数据零漂移），护栏语义在引擎口彻底闭合。
  8. 换手口径正名：引擎算的是"买+卖合计"（全换仓≈200%），历史注释/日报写"单边"
     是错的。统一改标签，数值不变、与历史可比。
  9. topn_weights 塌缩日空仓时不再往塌缩池建仓；combine_weights 腿数配比数不一致
     显式报错并注明 NaN 语义边界；risk_parity_coeffs 波动不可得显式报错；
     trade_metrics 部分减仓不再清空成本台账；price_limit_pct 注明是未接线的预留字段。

三、策略与研究脚本：
  10. n_downward_revisions 前视（run_priority/run_practical 两处）：面板列是全历史
      常量，当时点信号用=能看到未来的下修。新增 downward.cumulative_revisions_wide
      因果口径（生效日≤当日累计）。重跑后下修 sleeve 变体数字变化但负面结论不变
      （down_refined OOS 夏普 0.26/0.36，仍远弱于基线 0.71）。
  11. 塌缩护栏补齐到全部研究脚本的本地权重构造器（run_optimizations 三个、
      run_priority 两个、run_practical 两个），抽 portfolio.CoverageGuard 共用；
      重跑验证健康数据上零触发（基线 17.52/1.30、三层缓冲 17.71/1.20 逐位不变）。
  12. filters 强赎掩码 NaN 语义：conv_value 缺失从"剔除"改"从宽放行"（与到期过滤
      同口径），价值序列尾部滞后时不再误杀最近两周全场。
  13. regime 报告文案硬编码修复：旧代码把"温度计有效""逆风优势反增是好消息"写死，
      真全域数据方向反转后重跑会自打脸。改全动态陈述 + 降级声明；日报小节同步改
      "仅记录，不用于判断"口径。timing 均线预热期改中性满仓（旧代码把预热期当
      跌破均线降仓）；downward 事件研究自定义窗口越界不再负索引环绕取到未来价格、
      NaN 不再混进命中率、移除死参数 min_floor_ratio；make_score 未知 kind 报错。
  14. 报告类小修：run_drawdown 诊断 50bp 对 50bp 同口径比较；run_robustness
      平均仓位空序列护栏；docs 写文件全部改仓库根绝对路径；三个 RP 脚本 docstring
      里的幸存者面板旧数字注明"历史动机记录，已被 07-05 重校准取代"。

四、纸面盘与报表：
  15. 口径 A 现金感知：留现金策略（layered 降仓期）的区间收益不再被归一化放大成
      满仓口径；rp_three 按自己有订单的信号日配对区间（护栏回退期不再整段丢失）；
      口径 B 窗口起点跟随台账最早信号日。
  16. review_daily 无 --date 时跳过 weekly/ 等非日期目录（旧代码恒选中 weekly 报错）；
      trades.csv 同 order_id 多行按金额合并防持仓行扇出；generate_signals 空候选
      不再崩、保留老持仓改按当日排名序（与引擎缓冲带同构）。
  17. dashboard：collect_backtest 全程 try（兑现"缺数据不崩"承诺）、仅有口径 A 时
      不再显示"暂无数据"、健康行补面板最新日。build_charts：分年图年份动态取
      （旧硬编码 2021 起，把 2019~2021 最强年份从图里丢了）、接线中文字体、
      S 编号映射按真实入选 label 动态生成、空组热力图不再假报产物。
  18. 聚宽脚本 5 处：显式 set_order_cost（否则套聚宽股票默认费率含卖出印花税，
      成本被系统性高估）、目标内减仓先于加仓执行（权重和 100% 无现金缓冲，顺序错
      会让买单缺现金、释放的现金闲置一周）、非目标券清仓不设 1000 元门槛（小额
      出局券永远清不掉）、逐券兜底路径去掉 [:300] 静默截断、过时的"bond 子账户"
      docstring 修正。仅过语法检查，聚宽端行为仍需用户实测。

五、测试与依赖：
  19. 假测试修复：FormulaTest 三个永真断言（本地算术自证，从不 import src 代码）
      改为调用 merge._compute_double_low 与 reconstruct_bond 真实现；DelistingTest
      日历加长到真触发清算并断言 risk_log 清算事件；test_history_backfill 哨兵先
      assertIn 再断言参数（区分"没调用"与"以 None 调用"）；原子写测试断言无 .tmp 残留。
  20. 新增 tests/test_audit_fixes.py 18 个回归测试锁住本轮全部行为修复。
      requirements.txt 补 plotly/tabulate（一直在用但没写进依赖清单）。

六、重跑与验证（修 bug 后必须重刷下游）：
  - run_portfolio_combo 对照实验：引擎修复前后关键指标逐位一致、配比不变，
    07-05 全部权重类研究数字继续有效，其余 RP 脚本不必重跑。
  - 重跑 run_priority / run_filters / run_regime_monitor / run_practical /
    run_daily / build_charts 全部 RC=0。仪表盘 dashboard_2026-07-05.html
    Edge headless 真渲染验证（全部图表画出，分年图含 2018~2026 全年份）。
  - 纸面盘：baseline 0 换手；layered 16%（面板重建后波动目标曝险微调）；
    rp_three 48%（切换到新配比 0.145/0.458/0.397 的一次性调仓，07-05 已预告）。
    口径 B 盯市：baseline +6.23% / layered +2.58% / rp_three +1.16%
    （口径 A/B 均按本轮修正口径，与旧日报数字不可比）。

七、到期过滤 × 缓冲带真全域消融（同日晚间应用户要求完成，结论已闭环）：
  背景：真全域重跑 run_filters 后"仅到期过滤"边际消失（15.37/1.11 对 15.65/1.13），
  阶段 3 结论待重估。新增 src/backtest/run_maturity_ablation.py：
  {无过滤, 到期过滤} × {缓冲 1.0/1.5/2.0/3.0} × {10/20/50bp + 动态 30/50/80bp}。
  结论（详见 docs/maturity_buffer_ablation.md 与 reports/maturity_buffer_ablation.*）：
    - 到期过滤的边际随缓冲带单调走强：buffer x1.0 为负（-0.02/-0.05~-0.03，
      复现单独口径的"无效"）；x2.0 四档成本一致为正（全样本 +0.06、OOS +0.13~0.14）；
      x3.0 更强（+0.07/+0.16）。机制：无缓冲年化换手约 2250%，过滤价值被换手噪音
      淹没；缓冲带压到 850% 以下后"不让临期弱券赖在组合里"的价值才显现。
    - 到期过滤对最大回撤零影响（各档 mdd 边际 0.0），对换手几乎无影响。
    - 主策略现行配置（maturity × buffer2.0）在 8 个变体中主口径与动态滑点下
      夏普均为最高（18.51/1.37 与 15.23/1.15）。buffer x3.0 的 OOS 夏普更高
      （0.85 对 0.77）但全样本收益与夏普下降，属取舍非一致优势，不构成变更依据。
  决定：主策略配置维持不变；阶段 3 结论修正为"到期过滤有效的前提是低换手组合"。

下一步优先级：
  1. 日常闭环照常（fetch_daily → run_daily）；本轮修复对日常流程透明。
  2. 聚宽 SECINFO 实测仍等用户（脚本本轮又改了费率配置与下单顺序，实测时一并看）。
  3. 信用尾部筛研究（07-05 上一接力点第 2 条）排队；buffer x3.0 的 OOS 优势
     可作为低优先观察项（需先积累执行证据再谈更低换手）。
  4. 每月跑一次 fetch_history，让新退市券的日线定稿归档。
```

## 2026-07-05 真全历史面板：证据基座重建接力点

```text
这是项目开工以来对证据基座影响最大的一次修复，此前全部回测结论都要以本节为准重读。

一、问题的发现（回答"为什么有些年份跑不过指数"时挖出）：
  旧面板只回溯"当前可交易券"的历史。逐年数一遍横截面：2019 年中只剩 1 只券、
  2020 年 2 只、2021 年 56 只。2018~2019 的"回测"实际全程只持有 1 只券。
  更糟的是方向性：活到今天还没退市的老券恰恰是正股从没涨起来的输家，
  涨到强赎退市的赢家全不在样本里。早年数字被系统性压低（2019 年"跑输指数
  17.5 个点"就是这么来的），而所有"IS 弱 OOS 强"的叙事都建立在这个残缺样本上。

二、修复（TDD，单测 96 → 104 全过）：
  1. 新增 src/data/fetch_history.py：批量回补 universe 里历史/退市券的日线、
     价值序列、下修记录。日线必须串行（新浪接口经 py_mini_racer/V8 解 token，
     线程不安全，4 线程并发让整个进程原生崩溃、退出码 3；实测踩雷后改
     日线串行 + 价值/下修 4 线程并行）。断点续跑天然支持。
  2. build_double_low 加 --include-historical：历史券缓存永久有效（最终态）、
     无快照转股价则跳过校验口径、主口径（东财价值序列，实测对退市券完整可得）单腿走。
  3. config.PANEL_START=2018-09-04 + loader/aligned_wides 日历裁剪：退市老券日线
     可回溯到 2007，不裁剪会把回测拖回横截面更薄的早年。
  4. 修"搜特型静默丢弃"：强退后新浪实时表仍挂着它 → 被判活跃 → conv_price 空
     → 被 dropna 丢掉 → 历史分支也轮不到。搜特/110072/128114/128085 四只因此
     消失，其中搜特是最大信用雷，丢它=收益高估。改为不再按 conv_price 丢券。
  5. 备用通道：14 只 2007~2009 分离债新浪可转债接口拿不到，换通用债券接口
     bond_zh_hs_daily（沪市优先）全部抓回归档（存续期均在窗口前，面板裁剪，
     但档案零遗漏）。

三、完整度对账（universe 1030 只，零遗漏，逐只有下落）：
  935 只入面板（premium 覆盖逐年 100%，含搜特/蓝盾/亚药/正邦等全部已知爆雷券）
  77 只已归档但存续期在 2018-09-04 前结束（含 15 只分离债/老债，窗口外被裁剪）
  18 只无行情数据 = 约 13 只本周新发待上市（日常抓取会自动进来）+ 5 只定向私募
     （404xxx 等，无公开行情，非可投资域）。115003 为代码复用的定向债，17 行
     价格已归档但无价值序列，无法参与选券。

四、真全域下的回测结论重校准（全部脚本重跑，12 个 RC 全零）：
  基线双低（10bp 主口径）：CAGR 18.51%、回撤 -18.62%、夏普 1.37、年化换手 848%、
    对指数超额年化 10.91%。逐年：2019 +48.2（旧口径 +7.7 是数据假象）、2020 +34.3、
    2021 +38.3、2024 +30.2；真实输给指数的年份是 2023（-5.6 对 -0.5，搜特们的
    信用雷年）和 2025（+10.3 对 +18.7，股性大年跑输）。
  RP_three（20bp 研究口径）叙事反转：IS 夏普 1.79 / OOS 0.96 / 50bp OOS 0.72。
    旧的"IS 弱 OOS 强、吃 2023+ regime"是幸存者假象，真相是它的黄金期在
    2019~2021（滚动夏普 2.3），近年降到 1.0~1.3。对双低的优势仍成立但缩小：
    OOS 0.96 对 0.68、回撤 -13.65% 对 -15.95%、50bp 韧性 0.72 对 0.47。
    "OOS 夏普 1.25"时代作废。风险平价配比重估为 (0.145, 0.458, 0.397)，
    RP_THREE_DEFAULT_COEFFS 已更新（进攻腿真实波动被旧面板严重低估）。
  仍然成立的结论：防守腿窗口稳健性（单腿 OOS 回撤跨 5 窗口 -5.1%~-6.6%）、
    组合削尾机制（进攻腿 OOS 最差月 -9.7% 被摁到 -6.25%）、参数网格无孤峰
    （OOS [0.84, 1.12]）、配比扰动不敏感（std 0.035，等权 1.02 与 RP 0.96 相当）。
  被推翻/动摇的结论：
    - regime 信号灯全部结论作废：真全域上绿灯周市场反而弱（+2.4 对红灯 +12.5）、
      RP_three 在绿灯周强（+14.0 对 +6.0），与旧结论方向相反，疑似灯的定义
      对旧面板过拟合。降级为"仅记录、不用于任何判断"，日报小节保留但解读文案
      需重写，待重新研究。
    - 配权层"等权即最优"松动：反波动加权 OOS 0.76 对等权 0.68，封板解除，
      列为待验证方向（单次结果不足以反转结论，需走完整稳健性）。
    - layered 候选相对基线的优势基本消失（20bp 全样本 17.71/1.20 对基线
      17.52/1.30），候选地位待重估。
    - 动态腿间配比：逆势 1.03 对静态 0.96，仍在噪音带内，维持不采用。

五、下一步优先级：
  1. 下次 run_daily 时 rp_three 纸面持仓会按新配比 (0.145/0.458/0.397) 调仓，
     换手一次性放大属预期；layered 候选是否继续跟踪待用户决定。
  2. 信用尾部筛（价格 < 债底×0.85 剔除）从"备选"提为高优先研究：2023 年 -5.6%
     的爆雷年终于进了样本，这个过滤第一次有了真实的靶子。
  3. regime 信号灯重研究或永久降级，二选一。
  4. 聚宽 SECINFO 实测仍等用户（见 06-29 接力点）。
  5. 848% 年化换手意味着执行成本敏感度比旧认知更高，执行证据期更重要了。
```

## 2026-07-03 晚间：缓存新鲜度修复 + 数据闭环恢复接力点

```text
背景：数据断了 9 天（面板停在 06-24），且排查发现 premium/bond_floor 字段"滞后两周"
的真正根源是我们自己：fetch_value_analysis 与 fetch_adj_logs 的缓存是永久的，文件存在
就直接读、从不更新。这是 rp_three 信号日回退到 06-04、layered 塌缩事故的共同上游，
与 fetch_daily 06-10 修过的新鲜度 bug 同类。

本轮完成（TDD，新增 tests/test_value_cache.py 5 个用例，全套 86 → 91 全过）：
1. fetch_value_analysis 加数据源新鲜度下限：build_double_low 先按成交额挑活跃券
   绕过缓存探测数据源真实最新日（_value_freshness_floor），缓存未达此线的券重抓覆盖；
   探测全部失败退回永久缓存口径并打印警告。min_last_date=None 保留旧行为供离线复现。
2. fetch_adj_logs 加 mtime TTL 7 天：mtime 恒增长，过期必然重抓，不会像固定日期窗口
   那样把更新冻死；代价是新下修最多晚 7 天进入校验口径（主口径溢价率不受影响）。
3. 提速：build_double_low 新增 _prefetch_caches，4 线程并行预热两类缓存（每只券写
   各自文件、无共享状态），把网络等待从串行主循环拆出来；主循环因此去掉 0.3s 停顿，
   计算路径不变。缓存修复后的首次全量刷新（约 650 份缓存）从预计十几分钟压到约 8 分钟。
   慢的根源记录：免费源礼貌限速 + 断档 9 天 + 缓存全量过期三事叠加，约 1300 次串行请求。

数据闭环已恢复（fetch_cb_list → fetch_daily → build_panel → build_double_low →
coverage_audit → run_daily --assume-paper-filled --update-positions，全部 RC=0）：
  - 全域快照 1030 只，当前可交易 334 只；转债/正股/双低面板全部推进到 2026-07-03（距今 0 天）。
  - 覆盖率：转债日线 318/334（95.21%），正股 331/334（99.1%），双低面板 314/334（94.01%）。
  - 关键验证：最新日横截面 306 只券，premium/bond_floor 306/306 满格，价值字段
    首次与价格面板同日，不再滞后。
  - 三套策略信号日全部推进到 2026-07-03，rp_three 从 06-04 解冻（换手 67% 是从
    旧字段持仓切换到新鲜字段的一次性调整，属预期）。baseline_buffer 本期 0 换手。
  - regime 信号灯 07-03 红灯（中位溢价率 53.07 > 近 1 年基线 37.64）。
  - 口径 B 盯市（修复后口径）：baseline +6.27%、layered +2.41%、rp_three +0.83%。
  - 仪表盘 dashboard_2026-07-03.html 由 run_daily 自动重建，Edge headless 真渲染验证通过。

2026-07-04 仪表盘三处补强（TDD，新增 5 个用例，全套 91 → 96 全过，真渲染逐项验证）：
  1. 头部新增数据健康行：最新横截面券数、premium 覆盖、三策略最新信号日。
     项目历次事故（新券独占、字段塌缩、缓存冻结）共同点都是数据静默变旧变稀，
     现在打开仪表盘第一眼就能看出体征异常。collect_freshness 失败优雅退化不拖垮页面。
  2. 分年收益图改为双低与 RP_three 并排对比（用修正后的跨年基数口径）。
  3. 回测区标注口径（N=20 周度 到期过滤 缓冲x2 10bp）并在主策略卡片显示对
     中证转债的超额年化。regime 信号灯按用户 06-30 的决定继续只进日报、不进仪表盘。

下一步优先级：
  1. 日常闭环照常跑（fetch_daily → run_daily）；首次缓存迁移已完成，以后 value/adj
     缓存都是增量刷新，耗时回落到平时水平。
  2. 聚宽 SECINFO 实测仍是最高优先阻塞项（只能用户操作，见 06-29 接力点）。
  3. 进入 2~4 周执行证据积累期：维护 trades.csv、看日报与周报，不新增策略研究。
```

## 2026-07-03 全仓库逻辑排查与修复接力点

```text
背景：用户要求从头到尾排查回测逻辑、仪表盘生成等全部功能的逻辑谬误。做法：先并行五路
只读审查（引擎/数据层/纸面盘/策略与报表/研究脚本），再对每条疑似问题逐行核实源码，
确认为真才修，全程 TDD 先写失败测试。约 20 条疑似问题里确认 10 真、4 误报，
其余为已知局限或口径约定。

确认并修复的 10 个问题（按危害排序）：
1. 口径 B 纸面盯市净值整体失真（pnl.paper_nav）：旧实现把权重只填在信号日行，而引擎
   只在自己的周调仓日读权重表；信号日多半不是周调仓日，引擎读到整行 NaN 后回退成按
   raw 双低分选 top-20。三套策略的 Paper NAV 实际是同一条假曲线（06-24 日报里
   "累计盯市净值 -0.34%"是假数字）。修法：新增纯函数 _signal_weights_to_target_wide，
   把每个信号日权重落到其后第一个周调仓日，行内显式 0 打底，其余行保持 NaN。
   修复后三套净值分开：06-03~06-24 盯市 baseline +2.05% / layered +0.29% /
   rp_three +1.27%。与口径 A 的差异来自 t+1 执行纪律和窗口不同，属诚实口径差。
2. 引擎权重模式回退漏洞（engine._rebalance）：权重行无正权重时静默回退按 score 选
   top-N，而调用方普遍把权重表自身当 score_wide 传，回退会选出无意义的券。修法：
   权重模式下整行 NaN 视为无指令、保持持仓；显式全 0 行视为清仓指令、卖到现金；
   绝不回退分数排序。这是护住 paper_nav 和全部组合类研究脚本的底层通用修复。
3. regime 信号灯周对齐前视（run_regime_monitor）：周收益分组用了本周末（含本周数据
   算出）的灯色，注释却写"该周起点"。抽出纯函数 weekly_light（resample 后 shift(1)）。
   重跑后温度计差距从 +33.7%/-1.8% 收敛到 +19.0%/+5.5%，结论仍成立但旧报告夸大；
   切换开关结论反而更强：OOS 绿灯周 RP_three 对双低 -3.1 个点、红灯周 +5.9 个点，
   超额全部来自逆风周。docs/multi_leg_research.md 和 15/16 号讲解已同步修正。
4. 信号日护栏基线污染（generate_signals._choose_date）：近期常态用 tail(20) 中位数，
   稀疏日自身也算进基线，稀疏期超过 10 天护栏就失效。改成与 topn_weights 同构的
   顺序扫描基线，稀疏日不进基线。真数据上信号日仍正确选 06-24，无误伤。
5. PARTIAL 缺 actual_amount 被当全额成交（review_daily._fill_ratio 返回 1.0）：
   改为按未成交处理并打印提醒补录；FILLED 缺金额仍按纸面口径全额成交。
6. 仪表盘漏 rp_three（dashboard._PAPER_STRATEGIES 只有两套，且 collect_paper 在最新
   目录找不到订单就整个跳过）：加入 rp_three，持仓图与 P&L 曲线拆开处理，
   rp_three 信号日回退到旧目录时 P&L 仍能显示。
7. review_daily / weekly_report 的 argparse choices 漏 rp_three（与 07-01 修的
   run_daily 漏 choices 同类病，第三次出现。教训：加策略要全链路搜 choices 和
   策略清单常量）。
8. 引擎 initial_capital=0 除零（_apply_volume_cap / _round_to_lot）：加非正值防护。
9. 口径 A 区间收益把价格为 0 的退市券算成 -100%（pnl._period_return）：末价非正跳过。
10. fetch_daily 探测新鲜度抓的 12 只券日线被丢弃、主循环重抓：探测结果顺手入库。

核实为误报的 4 条（记录下来防将来重复怀疑）：
  merge.py 双低分单位混用（conv_premium_rate 本就是百分数，单位一致）；
  run_rp_robustness 函数定义顺序（模块级函数调用发生在运行时，合法）；
  engine 零权重被过滤丢信息（trade 循环 dict 默认 0 兜底）；
  topn_weights 冗余 if prev（纯赘余无功能影响，未动）。

验证：
  - 单测 66 → 78 全过（新增：引擎权重模式 3、护栏稀疏尾 1、pnl 4、weekly_light 1、
    fill_ratio 4）。旧引擎测试零回归，score 模式路径未动。
  - 裸基线重跑 10.99%/-19.84%/0.81，与文档旧数字的差异只来自数据窗口延长
    （06-03 → 06-24），回撤逐位一致。
  - 仪表盘重建 dashboard_2026-07-03.html 并用 Edge headless 真渲染读图验证：
    全部图表画出，Paper NAV 三条曲线（含 rp_three）分开显示。
  - regime 报告 reports/regime_monitor.md/.json 已按修正口径重生成，
    诚实边界里的周数改为动态取数。

文档同步：docs/engine_realism.md 加"目标权重行语义"；docs/paper_trading.md 加
"纸面盘 P&L 口径"小节并把策略表补齐三套；docs/multi_leg_research.md、
00_私人学习/15、16 号的 regime 数字按修正口径更新并注明旧数字作废。

同日第二轮（用户追加要求：大刀阔斧确保无 bug、被 bug 影响的结论一并修正）：

一、逐行读完剩余全部源码（数据层全家、全部 run_* 研究脚本、sources、config、
fonts、downward、build_charts 模式扫描），又修 9 处：
  1. metrics._by_year 跨年基数错误：旧实现用当年首日净值做基数，每年第一个交易日的
     收益被静默丢掉（一年丢一天）。改为用上一年末净值做基数。全部分年收益口径小幅变化。
  2. _rp_three_signal_date 护栏与 _choose_date 同病（tail(40) 基线被稀疏日污染），
     两者统一抽出 _latest_covered_date 顺序基线纯函数。
  3. review_daily 的 HOLD 分支把权重悄悄挪到 target_weight → 改为保持 current_weight
     （没发生的交易不能改权重）。
  4. positions.csv 写入改为临时文件 + 原子替换，写入中途崩溃不再留半截文件。
  5. run_lowvol_robustness 报告"过拟合检查"一行硬编码旧数字（120 日 1.25/-11.65），
     重跑后就是错话 → 改为动态取数并处理"60 日恰为最优"的分支。
  6. run_downward 报告尾注仍写"两 sleeve 按日收益等权"（06-10 已废止的旧口径描述，
     代码实际走权重合并进引擎）→ 文案改为真实做法。
  7. run_daily 买卖金额堆叠柱改为并排（堆叠把买+卖读成总额，语义错）。
  8. merge.py 集思录整表缺失时打印降级警告（in_redeem_universe 全 False 不再无声）。
  9. 无行为变化的清理：engine 把 weight_sum 提出逐券循环；portfolio 删冗余 if。

二、被引擎修复影响的研究结论全部重跑核对（"修 bug 后必须重刷下游数字"）：
  - 根因：修复前 cb_lowvol 等腿在权重表为空的开头一段（波动窗口未满 30 天）被旧引擎
    回退成"按列顺序买 20 只"，单腿净值开头被污染，进而污染 IS 波动与风险平价配比。
  - RP_three 主结果更好：OOS 夏普 1.21→1.25、50bp OOS 1.06→1.11、回撤 -12.6% 不变、
    IS 0.58 不变；配比重估为 (0.288, 0.356, 0.356)（旧 0.289/0.354/0.357，±0.002 内，
    印证配比不敏感），RP_THREE_DEFAULT_COEFFS 已更新并注明重估原因。
  - 稳健性全部复验通过且略强：参数网格 OOS [1.03, 1.26]、配比扰动 std 0.015、
    等权 1.27、防守腿单腿 OOS 回撤区间 [-7.45%, -5.64%] 与文档一致、滚动近年 1.48。
  - regime / 动态配比 / 券间配权研究重跑：数字与文档差异 ≤0.03 个百分点，
    全部负面结论维持（配权层封板、灯当切换开关会做反）。
  - drawdown_optimizations 未重跑：其权重表全程稠密，引擎修复不触及该路径（代码级确认）；
    signal_lab 走 score 模式不受影响，已重跑确认。
  - 结论重刷后同步进 README、docs/multi_leg_research.md、15/16 号讲解，
    均注明"2026-07-03 修复引擎后重算，方向不变、略好于旧报告"。

验证（第二轮）：单测 78 → 84 全过（新增 _by_year 2、rp_three 护栏 2、HOLD 1、原子写 1）；
仪表盘按修正口径重建并 Edge headless 真渲染复验。

同日第三轮（用户要求逐文件逐行零遗漏，并修正所有被 bug 影响的数据）：

一、补完最后一批逐行审查：trading_rules、run_optimizations、run_priority_optimizations、
run_practical_optimizations、run_robustness、build_charts、聚宽主脚本、剩余 6 个测试文件、
全部 __init__。发现并修复 1 处真隐患：run_priority_optimizations 的本地
_layered_weights_buffered 是没有字段塌缩护栏的旧副本，用当前数据重跑会在 06-12 后的
塌缩尾部单券超配，改为委托 run_drawdown_optimizations 的护栏版实现（参数不变）。
聚宽 v3/v4/v5 为归档调试快照（全仓库零引用、不运行），确认无引用后不深审。

二、抓到并修复全场最深的 bug：回测引擎跨进程不可复现：
  发现路径：重跑 drawdown_optimizations 时基线（score 模式）与 06-29 JSON 差 0.18pp，
  但该路径代码和数据都没变。用 git worktree 在旧提交上对照实验，进而发现同一份代码
  同一份数据两次运行结果都不同（净值 1.9815 vs 1.9771），PYTHONHASHSEED 固定后可复现。
  根因（探针逐层定位到 2021-01-25 的 113575）：清仓的 delta 是 -(shares*open)/open，
  除法舍入可留 ±1e-18 级浮点尘埃；引擎用 shares != 0 判定持仓，尘埃被缓冲带当成
  老持仓保留、后续被买回，组合从此分岔；尘埃的正负取决于成交循环里现金按 set 顺序
  累加的浮点噪音，而 set 顺序随 PYTHONHASHSEED 变。8 年基线净值差可达 0.65%。
  修复（TDD，先用价格对 100.0/100.74 造出确定性失败测试"幽灵持仓买回后暴跌"）：
    - 成交循环改为 sorted(union) 按券代码排序遍历，消灭顺序依赖；
    - 清仓后 |shares| < 1e-12 归零，尘埃不再是持仓。
  验证：真数据基线在 PYTHONHASHSEED=0/1/42 下逐位一致（nav 1.957172066450）；
  新增 tests/test_engine_determinism.py（跨进程种子测试 + 幽灵持仓测试），单测 84 → 86 全过。
  既有 ReproducibilityTest 只覆盖同进程，抓不到这类问题，教训记下。

三、被 bug 影响的数据全部修正：
  - 在确定性引擎下最终重跑全部 9 个研究脚本（signal_lab / portfolio_combo /
    rp_robustness / lowvol_robustness / tail_risk / regime_monitor / rp_dynamic_tilt /
    holding_weight_study / drawdown_optimizations），reports/ 下 JSON 与 MD 全部换成
    可复现口径。逐项核对后，此前写进文档的数字全部成立（RP_three OOS 1.25 / 50bp 1.11 /
    回撤 -12.6%、配比 0.288/0.356/0.356、稳健性网格 [1.03,1.26]、regime +19.0/+5.5 与
    -3.1/+5.9、tilt 与配权结论不变），裸基线规范值 10.99/-19.84/0.81 与文档一致。
  - 仪表盘按确定性口径重建（dashboard_2026-07-03.html）并 Edge headless 真渲染验证。
  - 说明：非确定性时代的历史 reports/*.md 是当时抽样值的存档，不回溯改写；
    以本轮重跑产物为准。旧纸面日报里的口径 B 数字此前已声明作废。

下一步优先级：
  1. 日常闭环照常：fetch_daily → run_daily。下次日报的 P&L 小节按修复后的口径 B 出数，
     与旧日报数字不可比，属预期；分年收益也换了跨年基数口径，与旧表逐年数字略有出入。
  2. 聚宽外部模拟盘下单仍卡 SECINFO 诊断（只能用户操作，见 06-29 接力点）。
  3. 若继续找增量，只在选券信号或组合结构层（配权层已证伪封板）。
```

## 2026-07-01 layered 单券超配 bug 修复 + 持仓调整增强研究接力点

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

3. 持仓调整型增强研究（回应"能否通过调整持仓增强"），两方向均负面，有数据支撑：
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
       但压尾部分两套机制，全样本靠三腿分散（cb_lowvol 自己 2020-2021 也吃过 -24.25% 回撤、
       并不一直防守），OOS 才靠 cb_lowvol 托底（OOS 回撤仅 -7.32%、无≥10%回撤段）。
       即防守腿的托底能力本身有 regime 性，印证边界第 1/3 条。报告 reports/tail_risk.md/.json，
       45 单测仍全过。讲解已补进 15 号文档"再补一关：进攻腿的尾部到底有多凶"一节并更新边界第 3 条。】
     【RP_three regime 监控已完成 2026-06-30：新增 src/backtest/run_regime_monitor.py，
       做"低溢价/低波行情信号灯"（绿灯=中位溢价率<近1年滚动中位 且 low_premium 对双低60日因子动量>0）。
       systematic-debugging 抓出并修了两个真实缺陷：(1) 初版用 IS 段冻结绝对阈值，但全市场溢价率中枢
       逐年上漂(2018中位~10→2024~54)，OOS 绿灯占比 0% 是 degenerate bug 非 regime 无效，改用滚动1年
       中位自适应基线后绿灯恢复正常(全样本15.6%/OOS33.1%/2025年69%)；(2) 脚本预设"绿灯超额>红灯=有效"
       的二元判据把有价值结论误判成"证据不足"，重写为两层结论。干净数据两层真相：
       (a) 作为市场温度计有效(OOS绿灯周市场+33.7%/红灯-1.8%)；
       (b) 作为 RP_three/双低 切换开关方向相反且是好消息，OOS 红灯逆境 RP_three 对双低超额 3.88 个点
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
       走过一个弯路：曾改用 set_subportfolios 配 type='bond' 子账户，但 'bond' 不是聚宽合法 type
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
          没真正验证图能渲染，验证不到位，教训。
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
     清掉换成这一只券，纯属横截面覆盖不足触发的假信号。

本轮已完成：
  - 在 _choose_date 加横截面覆盖度护栏：信号日的有效券数须 ≥ 近期 20 日中位数的 60%，
    否则回退到最近一个覆盖完整的交易日，并打印被跳过的日期和原因。
    现在信号日正确回退到 06-09，并打印"跳过 06-12/15/16（券数远低于近期常态）"。
  - src/data/fetch_daily.py：_source_freshness_floor 改为返回 (floor, probed)，
    探测成功/回退窗口可区分（为将来需要时留出裁剪依据，本轮未在 fetch 层裁剪，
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
    传 rules 时启用真实成交模型，滑点买高卖低、分项费用、min_lot 取整、成交量部分成交、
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
  重新调配比榨不出额外夏普，标准公式本身已接近最优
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
  ， 机制最硬、最不易过拟合，一次性测完看是否值得，预计增量有限
方向2（更可能有价值）：转向「实盘前验证」，进阶段 5 模拟盘 + 实盘前检查 + 上面的成本压力测试。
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
python -m src.backtest.run_maturity_ablation # 到期过滤×缓冲带 真全域消融（2026-07-05）
python -m src.backtest.run_tail_credit # 信用尾部/防爆雷：正股质量筛 vs 价格前置信号 vs 稀释（2026-07-05）
python -m src.backtest.run_rp_four_leg # RP_four 第四腿 stk_mom（负面结论归档，2026-07-05）
python -m src.backtest.run_main_combo # 主策略组合层前沿：双低+防御腿，产出 dl_rp_blend 候选（2026-07-05）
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

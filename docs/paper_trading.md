# 模拟盘环境

## 强赎执行守门

晚间闭环先刷新强赎证据。现在有四条独立发现线路：集思录状态快照，以及巨潮、上交所、深交所三家官方公告源。JSL 的 `已公告强赎`、`公告要强赎`、`已满足强赎条件` 进入守门；任一官方源先发现正式赎回、到期兑付或近期条件提示，也能独立阻断。风险券禁止新买，现有持仓目标归零并生成卖单。

该风险事件可以覆盖同一周订单已冻结的常规限制。JSL 快照失败时全局禁买；CNInfo、SSE、SZSE 任一官方源本轮失败，也不能复用缓存中的“不提前赎回”来放行。标题级“不提前赎回”证据暂限自公告日起 30 日。`official_announcements_coverage.json` 分别记录三家官方源的连续覆盖，实盘信号要求 JSL 和三家官方源都更新到当天。晚间即使是非交易日也刷新，早晨成交前再刷新；失败时 BUY 全停、SELL 仍可继续。强赎退出不受普通两次重试上限约束。仪表盘和策略目录下的 `redemption_alerts.csv` 会展示状态、公告源、最后交易日及官方证据。详细口径见 `docs/redemption_guard.md`。

现行主策略硬过滤是到期不少于 1 年、正股价不低于 2 元，再在当前纸面执行层叠加上述实时强赎守门。AA-/ST/固定流动性阈值不是当前硬过滤。历史研究使用逐公告日公司行为侧车和严格终值证据，不拿当前强赎快照倒改历史资格。

本页记录模拟盘环境搭建。当前阶段只做纸面模拟：生成候选池、调仓建议、成交模板、复盘日志和图表，不连接券商、不真实下单。

> 当前运行状态（2026-08-05）：最近周度冻结信号截至2026-07-31，日线面板和现实账户收盘净值
> 已推进至2026-08-04，官方公告也刷新至2026-08-04。最新页面为
> `reports/dashboard_2026-08-05.html`。历史研究段实际展示双低主策略和双低深度价值的严格终值曲线；
> 固定逆波动率组合`RP_three`因34只历史持仓券缺可靠终值而`BLOCKED`，不是三条曲线整体回退。
> `CB_AutoFills`与`CB_EveningLoop`两个Windows计划任务已重新注册并处于待执行状态，但尚待下一次
> 计划触发成功后才能写成“恢复运行”。08-03的54笔OPEN记录是错过实时窗口后按官方开盘价完成的
> 一次性历史重建，只维持账本连续性，不是真实成交、实时纸面成交或滑点校准证据。

以下为2026-08-02当日历史快照：周日没有新增交易日，本轮没有写入纸面账本、没有补造周末净值，
也没有给7月31日订单事后填价。现实账户继续以7月31日为准：主策略100,896.62元、现金13,619.20元；RP_three
101,796.25元、现金36,835.47元；双低深度价值101,888.48元、现金19,046.27元。仪表盘中的
历史研究曲线与这些实际张数账户彼此独立，历史终值补齐不会重写现实成交和现金。

## 2026-07-31 周度更新

本次只推进既定策略，不修改双低公式、持仓数、缓冲带或过滤条件。由于自动任务已经注销，
2026-07-24冻结的57张现实订单没有在下一交易日留下成交证据。系统没有拿7月27日行情事后
补造成交，而是在新信号日把它们标为 `CANCELLED / superseded_by_new_signal`。

7月31日按最新行情重新冻结55张现实订单：

| 策略 | 活跃订单 | 买单 | 卖单 | 现实净值 | 现金 |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline_buffer | 15 | 7 | 8 | 100,896.62 | 13,619.20 |
| rp_three | 9 | 6 | 3 | 101,796.25 | 36,835.47 |
| dl_dv_blend | 15 | 7 | 8 | 101,888.48 | 19,046.27 |
| layered_vol18_floor70（审计） | 16 | 9 | 7 | 99,032.21 | 18,196.35 |

`fills_realistic.csv`仍为44条，本轮前后SHA256均为
`4D832CA4EACB14F75C107855E550D4721FDFB80E2409D7AF3B97B5DCCFCCE97F`。这证明本轮没有
偷偷增加成交记录；现金和实际张数也没有因生成新目标而改变。订单只是待执行意图，只有未来真实
执行窗口留下的可核验证据才能进入成交表。

仪表盘只展示主策略、RP_three和双低深度价值，合计39张活跃余单。周度持仓区间最新一段为
7月24日至31日，三者分别为+0.7785%、+0.6297%和+0.9407%；这些是现有实际张数的周度
收盘盯市变化，不等于7月31日新订单已经成交。

## 2026-08-05 任务重新注册与Aug3开盘历史重建

按用户指示重新注册两个计划任务，并按"收盘打分→下一交易日开盘执行"的策略规则，对错过实时
观察窗口的07-31冻结名单做一次性历史重建。任务是否真正恢复，必须等待后续09:35和20:00计划
触发成功后确认。开工前先备份账本到
`data/paper/_backup_before_resume_20260805_101157/`（9 个 CSV）。

数据推进：抓 8 月日线并重建面板到 **2026-08-04**（`double_low_panel.csv` 709,028 行）；
公司行为历史补到 2026-08-04（巨潮首次 JSONDecodeError，重跑成功），终值验证现金事件
仍为 23 只、与 08-02 基线一致，未被扰动。

重建口径（关键，写清供审计）：07-31是周五、周度冻结日，按策略纪律其55笔现实订单应在下一交易日
**2026-08-03（周一）开盘**执行，但当时没有留下实时执行证据。本次用realistic账户的**OPEN模式**：
官方开盘价加减12bp不利滑点，
整手、显式现金、成交量容量上限、对 07-31 收盘的涨跌停校验。**注意**：生产的 `auto_fills`
只在交易日 09:35 实时 SPOT 窗口成交、明确不倒填今开；本轮是事后补跑，SPOT 盘口已不可得，
因此改用官方开盘价（`data/daily/cb/*.csv` 的 Aug3 open）驱动 OPEN 模式，价格真实可回链、
非臆造，但仍然只是模拟重建。强赎守门的正确时点是**08-03开盘前**：可以使用08-01已经公开的
公告阻断113667买入，但不能使用08-03开盘后或08-05才知道的信息；原“07-31时点快照”表述作废。

结果：守门取消1笔买单（113667命中开盘前已知强赎风险），其余**54笔生成Aug3 OPEN历史重建
记录，0失败、0待重试**。`fills_realistic.csv`由44增至98（+54，notes记
`REALISTIC_PAPER_OPEN(open@)`）。这些记录必须在任何成交率、真实滑点或容量校准中单独排除。
随后用 `snapshot_from_panel` 分别按 Aug3、Aug4 收盘盯市。baseline_buffer 净值：

| 日期 | 事件 | NAV | 现金 | 持仓市值 |
| --- | --- | ---: | ---: | ---: |
| 2026-07-31 | 冻结55笔订单 | 100,896.62 | 13,619.20 | 87,277.42 |
| 2026-08-03 | 生成54笔OPEN历史重建 | 101,486.07 | 13,594.27 | 87,891.80 |
| 2026-08-04 | 收盘盯市 | 101,044.37 | 13,594.27 | 87,450.10 |

仪表盘`reports/dashboard_2026-08-05.html`已更新，纸面段含Aug3/4重建后账户净值。历史研究段中，
双低主策略和双低深度价值严格曲线正常展示；只有固定逆波动率组合`RP_three`因34只历史路径终值
缺口而`BLOCKED_TERMINAL_DATA`。两个计划任务已注册：`CB_AutoFills`计划每交易日09:35按SPOT
口径执行，`CB_EveningLoop`计划每交易日20:00闭环；首轮成功触发前不得写成“已恢复成功”。

## 2026-08-05成交证据与周度账本审计

现实成交表新增四个不可缺的审计字段：`evidence_class`、`recorded_at`、`quote_timestamp`和`run_id`。
已有生产账本先备份到`data/paper/_backup_before_evidence_schema_20260805_145500/`，再做只增列迁移；
迁移后旧字段逐值保持不变，`accounts_realistic.csv`、`nav_realistic.csv`和`pending_realistic.csv`
哈希不变。当前98笔记录分为：

```text
LIVE_PUBLIC_QUOTE_PROXY              44笔  公共实时盘口代理，可作纸面执行证据，但不是券商回报
HISTORICAL_OPEN_RECONSTRUCTION       54笔  事后官方开盘重建，只用于现金/张数/NAV连续性
LEGACY_UNCLASSIFIED                   0笔
```

持仓表新增`valuation_at`，记录每只券最新价格真正对应的交易日；`updated_at`仍表示账本写入时间。
如果某只券长期缺价，刷新整张面板不会再把它的旧价格伪装成最新日期。

主策略监控将总账和可用执行证据分开：主策略共有26笔现实账本记录，其中11笔实时公共盘口代理纳入
实现偏差，15笔历史OPEN重建排除；金额加权实现偏差为230.03bp。这个数字仍包含信号到报价期间的
市场变动，不能称为纯盘口滑点。

仪表盘的周度净值和“周度持仓区间盈亏”已经改为实际账户账本：实际张数、现金、费用、部分成交、
余单和公司行为共同决定NAV，不再读取旧`pnl.holding_period_pnl`目标权重估算。逐账户对账结果为：

| 账户 | 状态 | 展示处理 |
| --- | --- | --- |
| 双低主策略 | OK | 展示实际账户资产卡、周度净值和区间 |
| 双低深度价值 | OK | 展示实际账户资产卡、周度净值和区间 |
| 三腿固定逆波动率组合 | DEGRADED | 隐藏净值、资产卡和周度区间；实际张数持仓只供处置 |

三腿账户降级不是策略收益判断，而是会计证据问题：3条已应用到期公司行为缺会计日期、张数或现金
证据，且2026-07-09至10有5,590.80元现金残差。在证据补齐并重新对账前，不得把该账户画成有效
净值曲线。

## 目标

模拟盘要回答三个问题：

```text
1. 数据、候选池和盯市每天是否稳定更新；可执行调仓信号只在每周最后交易日冻结
2. 调仓建议是否清楚、可执行
3. 回测里的成本假设和真实观察到的滑点是否接近
```

底层纸面执行流程暂仍维护四套策略账本，另保留一个观察版本；仪表盘只展示 `baseline_buffer`、`rp_three` 和 `dl_dv_blend`：

| 策略代码 | 含义 | 用途 |
| --- | --- | --- |
| baseline_buffer | 双低 + 到期过滤 + 正股质量筛(正股<2元剔除) + 缓冲带x2；执行时再叠加实时强赎守门 | 当前稳健主线，纸面跟踪 |
| layered_vol18_floor70 | 三层组合 + 层内缓冲 + 波动目标18%/底仓70% | 真全历史下表现不佳，转为研究归档；旧账户继续记账审计，仪表盘不展示 |
| rp_three | 固定逆波动率(low_premium+cb_lowvol+debt_floor) | 组合候选，2026-07-01 接入纸面跟踪；2026-07-27 修复周频缓冲语义后配比为(0.1443,0.4557,0.4000)，只影响后续新信号，不追溯旧账 |
| dl_dv_blend | 双低50% + 深度价值篮子50%(低转股价值+价贴债底) 凸组合 | 防御 blend 候选，2026-07-05 接入纸面跟踪；拿部分收益换更低回撤和更高夏普，前身 dl_rp_blend(RP_three 版)已被它取代 |
| layered_ma60 | 三层组合 + 层内缓冲 + 市场温度MA60降至70% | MA降仓观察策略，可选跟踪 |

`rp_three` 和 `dl_dv_blend` 继续与主策略并行观察真实换手、滑点、未成交和持仓变化。`layered_vol18_floor70` 不再作为有效候选展示；底层旧账和复现入口暂时保留，避免无声删除历史审计证据。

2026-07-13 口径边界：仪表盘的三条**历史回测曲线**已统一使用主策略资格条件（到期不少于
1 年 + 正股价格不低于 2 元），便于同条件比较；`baseline_buffer` 和 `dl_dv_blend` 的纸面选券
本来就使用该资格条件，但 `rp_three` 当前纸面分支仍沿用原多腿研究口径并叠加实时强赎守门。
本轮没有重写 `rp_three` 的实际持仓、冻结订单或现实账户。若以后决定迁移，必须在新的周度
信号日显式生成目标和订单，并保留迁移前后审计记录，不能直接改旧账。

2026-07-15 口径补充：仪表盘新增的“同口径无止损、8%、10%、15%”是独立历史研究图，
不把纸面账户从三套扩成六套，也不生成止损版目标、持仓或订单。当前现实账户仍按各自周度信号、
实时强赎守门和公司行为规则执行；三档价格止损没有接入 `generate_signals` 或 `auto_fills`。

同日起纸面图表严格按周频展示。2026-07-15 后续修正进一步删除了老板版旧 `paper_nav` 图：
可执行账户曲线从6月15日起展示，7月9日前用当时已冻结的 `orders.csv` 按10万元、10张整手、
2.6bp费用、12bp单边滑点、现金、容量、涨跌停和余单约束重建，7月9日起接现实侧车实际账本。
底层 `nav_realistic.csv` 和旧 `paper_nav` 仍逐日保存审计。`holding_period_pnl` 不再事后要求目录日期
必须恰好是周末交易日，而是对每个策略在每个 W-FRI 自然周采用最后一份真实留存信号；因此
6月24日这份当周唯一快照被保留，7月6日至10日的同周补跑只取7月10日。最新账户卡片、现金、
当前持仓、余单和强赎提醒仍显示当天状态，因为它们是执行监控，不代表调仓频率。

## 外部模拟盘：聚宽

在不能开券商模拟柜台的前提下，当前新增聚宽作为外部云端模拟盘：

```text
platforms/joinquant/baseline_buffer.py
platforms/joinquant/baseline_buffer_v4.py
platforms/joinquant/baseline_buffer_v5.py
platforms/joinquant/README.md
```

聚宽的角色是“外部准时运行和模拟成交观察”，本地 `src.paper_trading` 的角色是“研究基准、候选池、订单台账和周报复盘”。两者并行，不互相替代。

第一版聚宽只迁移主线 `baseline_buffer`，暂不上 `layered_vol18_floor70`。原因是先验证平台是否稳定、是否能买卖可转债、订单和持仓是否清楚，再迁移复杂候选。

聚宽版当前口径：

```text
09:05  用上一交易日数据生成目标持仓
09:35  发模拟调仓订单
14:55  打印持仓观察日志
每周第一个交易日调仓一次
N=20，缓冲带x2，50bp 保守滑点
```

重要差异：

```text
本地主线：双低 + 到期过滤 + 正股<2元剔除 + 缓冲带x2 + 当前执行强赎守门
聚宽第一版：双低 + 缓冲带x2（未完整复刻上述过滤和守门）
```

聚宽策略运行环境里最方便拿到的是可转债每日转股溢价率表和日行情，第一版没有完全复刻本地的到期、正股价格和实时强赎守门。因此聚宽结果只用于执行观察，不单独作为策略优劣结论。正式研究结论仍以本地回测和本地纸面台账为准。

聚宽每日重点看：

```text
定时任务是否触发
可转债订单是否发出
成交/撤单/失败状态
持仓数量和仓位
现金比例
运行日志中的 top10 双低候选和 planned_turnover
```

### 2026-06-08 聚宽排错记录

用户已把聚宽脚本复制到平台并开始回测。第一轮发现组合每天都是 cash，日志显示：

```text
2026-05-06 09:05:00 - 2026-04-30 无候选人
2026-05-07 09:05:00 - 非每周再平衡日
```

据此判断，不是下单失败，而是目标持仓没有生成。随后做了三次兼容修正：

```text
v2：不再依赖 get_all_securities(types="conbond")，改用 bond.CONBOND_DAILY_CONVERT 作为可转债候选源。
v3：如果账户仍空仓，即使不是每周第一个交易日，也继续尝试首次建仓。
v4：转股溢价率表和价格表不再按完整 security 合并，改按 6 位 bond_code 合并。
```

当前最新日志：

```text
candidate build: convert_rows=310 price_rows=310 merged_candidates=0
merge sample conv=[{'bond_code':'123114','security':'123114.XSHE'}, ...]
price=[{'bond_code':'123114','security':'123114.XSHE'}, ...]
```

这说明可转债表、价格表都拿到了，且样本 `bond_code` 已经能对上；候选仍为 0，问题更可能发生在合并后的数值清洗阶段，比如聚宽返回的 `convert_premium_rate` 或 `close` 带百分号、逗号、空字符串或其他格式，导致 `pd.to_numeric` 后全部变成 NaN。

v5 已完成：

```text
1. 在聚宽脚本里增加 raw_merge_rows、close_notna、premium_notna、positive_close_rows 日志。
2. 对 close 和 premium 先转字符串，去掉 %、中文百分号、逗号和空白，再转数值。
3. 若 premium 以小数形式返回，再乘以 100。
4. 若候选仍为空，会打印合并样例和 raw numeric sample。
5. 只有 merged_candidates > 20 后，再检查 09:35 的 ORDER 日志。
```

### 2026-06-29 聚宽排错进展

候选池已跑通（`final_candidates=310`、`target_count=20`、`TOP10/TARGET` 正确）。之后逐层剥出下单环节的问题：

```text
1. 20 只目标券全被 SKIP_PAUSED 假停牌拦截 → 已修：is_paused 降级为仅记日志不跳过
   （聚宽回测可转债 paused 字段不可靠，akshare 核验当天全部巨量成交、根本没停牌）。
2. 去掉假停牌后 ORDER_BUY 发出来了，但撞"开仓数量必须是100的整数倍→0" + StockOrder 停牌。
3. 弯路：曾改用 set_subportfolios(type='bond')，但 'bond' 不是聚宽合法 type，抛异常回退、白改。
   已核实可转债在聚宽用默认 'stock' 账户，无需子账户，已回退。
4. 当前卡点：可转债被报"100 整数倍"（真实是 10 张一手），疑似被识别成股票。
   改为先诊断不猜：prepare_targets 加 SECINFO 日志打印 get_security_info（type/交易单位），
   待用户聚宽端实测后对症修下单取整。详见 platforms/joinquant/README.md。
```

## 运行命令

在仓库根目录运行：

```bash
python -m src.paper_trading.generate_signals --strategy baseline_buffer
python -m src.paper_trading.generate_signals --strategy layered_vol18_floor70
python -m src.paper_trading.review_daily --date 2026-06-03 --strategy baseline_buffer
python -m src.paper_trading.run_daily
python -m src.paper_trading.weekly_report
```

本机建议使用 Windows Python：

```powershell
py -3.14 -B -m src.paper_trading.generate_signals --strategy baseline_buffer
py -3.14 -B -m src.paper_trading.generate_signals --strategy layered_vol18_floor70
py -3.14 -B -m src.paper_trading.review_daily --date 2026-06-03 --strategy baseline_buffer
py -3.14 -B -m src.paper_trading.run_daily
py -3.14 -B -m src.paper_trading.weekly_report
```

## 每日批量入口

每天常规跟踪优先使用批量入口，它会依次处理 `baseline_buffer`、`layered_vol18_floor70`、`rp_three` 和 `dl_dv_blend`。每日都会更新账户盯市和仪表盘，但可执行订单严格沿用主回测的周度频率：只有每周最后一个交易日生成新目标，其余交易日沿用最近周度信号，不做日频换仓。

```bash
python -m src.paper_trading.run_daily
```

本机 Windows Python：

```powershell
py -3.14 -B -m src.paper_trading.run_daily
```

这个命令会做：

```text
1. 为四套纸面跟踪策略生成信号
2. 输出 orders/candidates/trades_template/summary
3. 运行日终复盘
4. 输出 daily_run.md
5. 输出 daily_turnover_by_strategy.png 和 daily_trade_amount_by_strategy.png
6. 收尾自动重建仪表盘（--no-dashboard 可跳过）
```

如果当天还没有真实模拟成交，只想验证链路：

```powershell
py -3.14 -B -m src.paper_trading.run_daily --assume-paper-filled
```

如果确认要把复盘后的持仓写回总持仓：

```powershell
py -3.14 -B -m src.paper_trading.run_daily --assume-paper-filled --update-positions
```

第一天从空仓开始才加 `--fresh-start`：

```powershell
py -3.14 -B -m src.paper_trading.run_daily --fresh-start --assume-paper-filled --update-positions
```

后续正常跟踪不要加 `--fresh-start`，否则会把已有持仓当成不存在。

## 周报入口

每周或需要汇报前运行：

```bash
python -m src.paper_trading.weekly_report
```

本机 Windows Python：

```powershell
py -3.14 -B -m src.paper_trading.weekly_report
```

默认汇总最新信号日前 7 个自然日。也可以指定日期：

```powershell
py -3.14 -B -m src.paper_trading.weekly_report --start 2026-06-03 --end 2026-06-07
```

周报输出：

```text
data/paper/weekly/YYYY-MM-DD_YYYY-MM-DD/weekly_report.md
data/paper/weekly/YYYY-MM-DD_YYYY-MM-DD/weekly_turnover.png
data/paper/weekly/YYYY-MM-DD_YYYY-MM-DD/weekly_trade_amount.png
data/paper/weekly/YYYY-MM-DD_YYYY-MM-DD/weekly_order_status.png
data/paper/weekly/YYYY-MM-DD_YYYY-MM-DD/weekly_slippage.png
reports/paper_weekly_YYYY-MM-DD_YYYY-MM-DD.md
```

周报重点看执行记录，不用来单独判断策略优劣：

```text
计划换手
买卖金额
订单状态
成交日志是否完整
平均滑点和最大不利滑点
未成交/放弃原因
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

2026-07-15 当前接力：老板版已删除旧目标权重净值图。可执行周度净值从6月15日起展示：7月9日前按当时冻结名单和现实约束重建，7月9日起接实际纸面账本，并在迁移日明确分界。周度区间按“该策略每个自然周最后一份真实留存信号”配对，已补回主策略6月24日至7月3日约+2.32%的区间；7月3日至10日约-3.14%。主策略和 RP_three 可从6月15日展示，7月3日才建立的 dl_dv_blend 不倒填。底层日频台账和旧 `paper_nav` 均未删除或改写。

2026-07-15 同日较早：仪表盘新增主策略止损独立对照图，四条线只改变 `stop_loss_pct`，共用主策略资格、周度/x2、下一交易日开盘、单边10bp和日线涨跌停近似。8%/10%/15%仍为研究变体，不改变三套老板版纸面账户、现有持仓、冻结订单和现实成交台账。最初只把纸面净值图由逐日点收敛为每周一个点，随后已由上段的迁移前规则重建和旧图删除方案取代。

2026-07-14 当前接力：强赎守门已从 JSL + CNInfo 双线扩为 JSL + CNInfo/SSE/SZSE 四路发现。首次三官方源初始化覆盖到 2026-07-14，耗时 471.3 秒；完成后 3 天重叠增量约 18~25 秒。统一守门有 150 条全历史风险记录，其中 139 条唯一官方匹配、10 条仅存历史歧义、1 条 JSL 风险未获官方核验；当前 JSL 赎回名单命中 17 只且无歧义。现实账户命中 7 个风险代码、15 个“策略×代码”持仓行，既有持续退出单已完整覆盖，本轮未新增或取消订单。新版 `reports/dashboard_2026-07-14.html` 已显示公告源与交叉确认来源，历史策略曲线未改。

2026-07-12 当前接力：最新有效周度信号仍为 2026-07-10。本轮安全修复已完成并通过全仓 259 项测试。CNInfo 首次全市场 bootstrap 已建立 2025-11-14 至 2026-07-12 的连续覆盖，日常 3 天重叠增量实跑约 8.3 秒。周末订单对账取消 2 张风险买单、替换 8 张普通卖单，现有 8 个风险代码对应 18 张完整持续退出单，均未成交。万青、家悦、本钢三只 RP_three 到期持仓已按官方个人税后金额通过显式 `MATURITY` 入账并移除，RP_three 现金为 41,177.33 元。新版仪表盘为 `reports/dashboard_2026-07-12.html`。

2026-07-08 历史状态：执行证据期已经开始，不再停留在“纸面流程能不能跑通”。

```text
自动任务：CB_AutoFills 和 CB_EveningLoop 已注册，最近运行结果均为 0。
数据与信号：晚间闭环已把数据、真全历史双低面板、四套策略日报和仪表盘推进到 2026-07-07。
持仓：positions.csv 当前保留四套策略，baseline 20 只，layered 20 只，rp_three 50 只，dl_dv_blend 39 只。
成交台账：trades.csv 已有 81 笔 FILLED，2026-07-06 为 38 笔，2026-07-07 为 36 笔，2026-07-08 为 7 笔。
第一份周报：data/paper/weekly/2026-07-01_2026-07-07/weekly_report.md，镜像到 reports/paper_weekly_2026-07-01_2026-07-07.md。
历史修补：2026-07-06 信号里的 113644 艾迪转债四笔卖出曾缺 planned_price，已按 2026-07-03 最近有效面板价 147.219 补齐。
仍需盯：2026-07-03 layered 和 rp_three 是历史 REVIEW_ONLY 缺口；2026-07-07 rp_three 仍有 1 笔 128108 待处理。
```

旧的 2026-06-09 开跑记录保留在 Git 历史里。现在日常只看最新信号日、自动任务日志、周报和成交台账完整性。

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
data/paper/YYYY-MM-DD/daily_run.md
data/paper/YYYY-MM-DD/daily_turnover_by_strategy.png
data/paper/YYYY-MM-DD/daily_trade_amount_by_strategy.png
data/paper/weekly/YYYY-MM-DD_YYYY-MM-DD/weekly_report.md
data/paper/weekly/YYYY-MM-DD_YYYY-MM-DD/weekly_turnover.png
data/paper/weekly/YYYY-MM-DD_YYYY-MM-DD/weekly_trade_amount.png
data/paper/weekly/YYYY-MM-DD_YYYY-MM-DD/weekly_order_status.png
reports/paper_daily_YYYY-MM-DD_<strategy>.md
reports/paper_daily_run_YYYY-MM-DD.md
reports/paper_weekly_YYYY-MM-DD_YYYY-MM-DD.md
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

对严格下一交易日成交的样本，上述差值可以近似反映隔夜跳空、买卖价差和执行偏离。若订单因自动任务
停用、停牌或网络等原因延迟多日，计划价到成交价的差异还包含期间市场涨跌，统一称为“实现偏差”
（implementation shortfall），不能再简称真实滑点。监控报告必须同时披露信号日、成交日和延迟天数。

## 如何看到真实滑点

纸面盘默认用 `--assume-paper-filled`，按计划价成交，滑点恒为 0，只用来验证链路是否通。要看真实滑点，得把真实（或人工模拟）的成交价填进 `data/paper/trades.csv`，再跑不带 `--assume-paper-filled` 的复盘和周报。整条链路已经就位，缺的只是真实成交价这一个输入。

### 真实成交价从哪来

原本有两个候选来源，2026-07-06 实测后聚宽通道判死；同日起"手工模拟记录"由
auto_fills 自动化（见下一小节），日常不再需要人工动手：

```text
手工模拟记录：每周调仓日在 09:35 前后（对应 t+1 开盘后的可成交时点），按券商行情或
  聚宽行情记下每只调仓券的实际成交价和成交金额。当前立即可做、零依赖，也最贴近本地
  回测的 t+1 开盘成交纪律。
聚宽模拟盘导出：这条通道已判定走不通（2026-07-06 两轮实测：分钟级和天级都把一切
  可转债订单判"今日停牌"拒单，聚宽回测引擎没有可转债行情数据，平台能力边界，
  见 platforms/joinquant/README.md）。聚宽只保留候选池对照用途。所以当前真实成交价
  的唯一来源就是上面的手工模拟记录。
```

### trades.csv 要填哪几列

`generate_signals` 在每套策略当天目录下生成 `trades_template.csv`，已经填好 order_id、signal_date、strategy、bond_code、action、planned_price、planned_amount，status 是 PLANNED。你要补的核心只有两列：

```text
actual_price   真实成交价，算滑点只需要这一列
actual_amount  真实成交金额，更新持仓权重的成交比例要用这一列
```

另外把 status 改成 FILLED（全部成交）、PARTIAL（部分成交）或 SKIPPED（没买到）；未成交时在 reason 里写原因。slippage_bp 留空即可，复盘脚本会用计划价和实际价按上面成交日志一节的公式自己算。

### 自动闭环（2026-08-05已重新注册，待首轮成功验证）：两个Windows计划任务

代码已具备完整自动闭环能力。**2026-08-05按用户指示已重新注册两个任务**（CB_EveningLoop
每交易日20:00、CB_AutoFills每交易日09:35，均带电池启动/错过补跑/睡眠唤醒）。注册成功不等于
运行成功；必须等两个任务各自完成一次计划触发，并核对退出码和新日志后再更新状态。以后如需再次
注册或注销，命令如下（卸载命令见脚本头部注释）：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File platforms\windows\register_auto_fills.ps1
```

它注册两个任务：

```text
CB_EveningLoop  每天 20:00  晚间闭环 src.paper_trading.evening_loop：
  先跑 fetch_cb_list -> fetch_redemption_announcements 刷新强赎证据；后者内部独立查询
  CNInfo、SSE、SZSE，任一家失败都不会推进共同覆盖状态；交易日再继续
  fetch_daily -> build_panel ->
  build_double_low --include-historical -> run_daily --assume-paper-filled
  --update-positions（数据、面板、信号、日报、仪表盘）。
  顺序即依赖：信号读的 double_low_panel.csv 只有 build_double_low 会写，缺重建步
  信号就建在旧面板上。--include-historical 必带：不带就只用现存券重建，935 只的
  真全历史面板会塌回 315 只、回测数字全假（2026-07-06 实测踩雷；历史券走永久缓存，
  带上只是多读盘不重抓）。任何一步失败立即停链，坏数据不往下传，修复后重跑同一条
  命令即可。另有一道守门：同一 (信号日, 策略) 的订单只生成一次（数据源没出新交易日
  时重复跑不会重出订单，防订单号与已记账成交撞车），--regenerate 可强制重出。
  日志 data/paper/evening_loop.log。
CB_AutoFills    每天 09:35  自动记录真实成交价 src.paper_trading.auto_fills（见下）。
  日志 data/paper/auto_fills.log。
```

两个脚本都读取交易日历（日历本地缓存 30 天）。`CB_AutoFills` 在非交易日退出；`CB_EveningLoop`
在非交易日仍先刷新强赎证据，再跳过行情、面板和信号步骤。机器要求到点处于开机或睡眠状态
（睡眠会被唤醒；彻底关机后错过 09:35 实时窗口，不再自动用今开价补造历史成交）。

频率守门：交易日历用于判断每个 `W-FRI` 周期的最后一个真实交易日，正常周通常是周五，节前缩短周可能是周四或更早。若日历不可用，系统保守只认周五，宁可少调一次，也不会退化成每天调仓。`generate_signals` 的手工单策略入口仍可用于每日研究快照；自动 `run_daily` 才强制 `weekly_only=True`。

口径（写进每行 notes 供审计）：

```text
SPOT（09:30~10:15 窗口内跑）：买单只取卖一价、卖单只取买一价，把跨价差算进滑点；
  盘口缺失、买卖盘交叉或报价陈旧都不成交，不再退回最新成交价。
错过窗口：不再自动取今日开盘价倒填。订单保持未成交，等待下一次可验证的实时窗口
  或显式人工处理，不能把事后已知开盘价写成自动成交。
t+1 纪律：只执行信号日早于当天的订单，信号当日不执行。
幂等：已记录的 order_id 不会重复写，一天跑多次、错过后补跑都安全。
停牌券跳过并警告（绝不硬造价格），复牌日自动补记；长期停牌用 prepare_fills 手工标 SKIPPED。
网络：实时表抓取遇到短暂断流会自动重试；连续失败仍让任务显式失败，订单尝试次数不增加。
新鲜度：SPOT 的 ticktime 必须能解析且位于 09:25 至当前时刻，并且距离运行时刻不超过 5 分钟；
  缺失、未来时刻、早于集合竞价或超过 5 分钟的快照都按陈旧报价拒绝，旧证据台账和现实账户共用同一过滤结果。
强赎：成交前先刷新守门；刷新失败时不执行任何 BUY，已冻结 SELL 和已知风险退出仍可执行。
```

2026-07-06 首日实测曾有 38 笔 `AUTO_OPEN` 记录，平均滑点 14.15bp；这些行作为历史审计保留，
不倒删也不改写。2026-07-12 起自动链路不再新增延迟 OPEN 倒填。2026-07-13 又把 4 笔旧
`AUTO_SPOT(last@...)` 回退价成交改为 `REVIEW_ONLY`，原因是它们没有可验证买一/卖一盘口，
不再进入周报或滑点校准。另 1 单（113644 当日停牌零成交）当时正确跳过留待复牌。

### 用 prepare_fills 手工补录（例外情况用）

四套策略的模板分散在各自目录，手工逐个抄 order_id 很费事。`src.paper_trading.prepare_fills` 把这一步压成两条命令。

第一步，汇总待填行：

```powershell
py -3.14 -B -m src.paper_trading.prepare_fills
```

它扫四套跟踪策略最新的 `trades_template.csv`，把所有待成交行汇到一张 `data/paper/fills_todo.csv`，自动跳过 `trades.csv` 里已经记过的订单。你只在这一个文件里填 actual_price、actual_amount，改 status。

第二步，并入总台账：

```powershell
py -3.14 -B -m src.paper_trading.prepare_fills --commit
```

它把你填了成交价（或标了 SKIPPED 等未成交状态）的行并进 `data/paper/trades.csv`，按 order_id 去重替换，走临时文件原子写。只填了一半、还是 PLANNED 又没填价的行不会被并入，留着下次继续填。

### 计划价不能为空

滑点是用计划价和实际价相减算出来的。计划价为空时，哪怕 auto_fills 抓到了实际盘口价，也不能判断这笔交易是好还是坏。

2026-07-08 修过一次这类问题：113644 艾迪转债在 2026-07-06 信号日没有当日面板行，旧持仓卖出订单的 planned_price 为空。现在 `generate_signals._latest_panel` 会给订单描述取“不晚于信号日的最近一条面板记录”，候选排序仍用信号日数据，但卖出旧持仓能拿到计划价。`auto_fills` 也加了防线：如果待成交行没有正的 planned_price，就跳过并报警，不写入 FILLED。

遇到类似情况，先不要硬填实际价。先查订单模板的 planned_price 是否缺失，再决定是补最近有效面板价，还是把该单标为 SKIPPED。
### 跑复盘和周报看滑点分布

成交价并进 `trades.csv` 后，跑不带 `--assume-paper-filled` 的复盘：

```powershell
py -3.14 -B -m src.paper_trading.review_daily --date <信号日> --strategy <策略>
```

复盘会算每笔滑点，在 review.md 里报平均滑点和最大不利滑点，并出 `slippage.png` 滑点分布直方图。周报再汇总一段时间：

```powershell
py -3.14 -B -m src.paper_trading.weekly_report
```

在 `weekly_report.md` 的策略日汇总表里看每套策略每个信号日的平均滑点和最大不利滑点，`weekly_slippage.png` 画出周度平均滑点走势。确认要按真实成交更新持仓时，复盘加 `--update-positions`，它用实际成交金额算成交比例来更新 `positions.csv` 的权重。

### 为什么这一步值得认真做

执行成本对净年化几乎是线性的：每 10bp 单边成本约等于降 1pp 净年化。本地回测用的是 10 到 50bp 的保守 proxy 滑点。真实滑点每比模型低 10bp，就白捡约 1pp 净年化；把有效单边滑点从 30 到 50bp 压到 10 到 20bp，值 +1 到 3pp 净年化，且零策略风险。所以执行证据期最该盯的是真实成交价对计划价的滑点分布，而不是急着降换手（降换手省下的成本远小于损失的毛 alpha）。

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

每日批量图：

```text
daily_turnover_by_strategy.png       两套策略计划换手
daily_trade_amount_by_strategy.png   两套策略计划买卖金额
```

周报图：

```text
weekly_turnover.png       周度计划换手
weekly_trade_amount.png   周度计划买卖金额
weekly_order_status.png   周度订单状态
weekly_slippage.png       周度平均滑点，有真实成交日志时生成
```

这些图主要用来快速发现执行问题：是否交易过于集中，是否仍有大量订单未处理，是否滑点突然变大。

## 纸面盘 P&L 口径

`src/paper_trading/pnl.py` 保留旧审计口径，并为老板版仪表盘增加迁移前可执行规则重建；底层仍逐日算账，仪表盘只做周频采样：

```text
口径 A holding_period_pnl：相邻周度留存信号之间的持仓区间收益，买入持有，区间内不再平衡。
  先按策略筛出有订单的日期，再按 W-FRI 自然周只留最后一份；历史同周日频补跑不会拆出日频柱，
  但当周唯一的中途留存快照不会因事后补齐交易日历而丢失。
  起点或末点缺价、或价格非正的券跳过并计数（面板里有价格为 0 的退市券），
  不把数据缺陷当成 -100% 收益。缺价券的权重只在投入部分内重分配，现金占比保持：
  留现金的策略（如 layered 降仓期）收益不会被归一化放大成满仓口径。
  区间按"该策略自己有订单的信号日"配对：rp_three 因护栏回退到旧目录时，
  权重延续到它自己的下一个信号日，不会整段丢失。
口径 B paper_nav：把纸面目标权重喂统一回测引擎连续盯市出净值，走 t+1 开盘成交纪律。
  信号日权重由 _signal_weights_to_target_wide 落到其后第一个周调仓日（引擎只在
  周调仓日读权重表），其余日保持 NaN，引擎对 NaN 行保持持仓不动，等价买入持有。
  窗口起点跟随台账里最早的有效信号日。
  底层保留供日报和审计使用；老板版仪表盘不再展示这张旧目标权重净值图。
口径 C executable_nav_history：把每周最后一份真实留存 `orders.csv` 原样放回信号日，
  统一引擎在下一交易日开盘执行。模拟10万元、10张整手、卖出优先、现金约束、2.6bp费用、
  12bp单边滑点、上一交易日成交量1%容量、普通涨跌停和最多2日未成交重试。
  只用于6月15日至现实账户迁移前的图表补齐，不写入或改写任何 `*_realistic.csv`。
```

口径 A/B 都是旧纸面盯市估算。口径 C 虽使用可执行约束，仍是基于历史冻结名单的规则重建，
不是券商成交回报；7月9日后的现实侧车也只是本地纸面成交账本。仪表盘把迁移后实际账本的相对收益
接在迁移前重建累计收益之后，并在迁移日画明边界，不把绝对资产额伪装成同一只从6月真实运行的账户。

2026-07-03 修正记录：口径 B 旧实现把权重填在信号日行上，但引擎只在周调仓日读表，读到空行后回退成按双低分选 top-20，三套策略的 Paper NAV 实际是同一条假曲线，此前日报里的累计盯市数字作废。同日起引擎在权重模式下不再回退：NaN 行保持持仓，显式全 0 行清仓到现金。

2026-07-05 修正记录：口径 A 改为现金感知（见上），留现金策略的历史区间数字与旧日报不可比；引擎权重模式改为只受"次日可交易"约束（不再按当日分数/eligible 筛权重券），护栏维持的持仓不再被引擎误卖。同日 review_daily 对 trades.csv 里同一 order_id 的多行成交按金额合并（防持仓行扇出），无 --date 参数时只认日期目录（跳过 weekly/）。

日终复盘更新持仓时的成交比例规则（review_daily）：

```text
FILLED 且填了 actual_amount：按 actual/planned 截断到 [0,1]
FILLED 未填 actual_amount：按计划全额成交（纸面口径）
PARTIAL 未填 actual_amount：按未成交处理并打印提醒补录，不能当成全额成交
```

## 可执行纸面账户（2026-07-09 起）

旧 `positions.csv`、`trades.csv` 和 `pnl.paper_nav` 保留不动，作为迁移前目标权重历史和执行证据。新增 `realistic_account.py` 维护旁路账户，不把旧目标权重倒填成虚构的真实成交。

```text
accounts_realistic.csv    每个策略的现金、初始资本和迁移来源
positions_realistic.csv   实际持有张数、最新价及其valuation_at、市值、实际/目标权重
pending_realistic.csv     冻结后的整手订单、剩余张数、尝试次数和失败原因
fills_realistic.csv       每笔纸面成交的价格、张数、金额、费用、证据类别、记录/报价时间和运行批次
nav_realistic.csv         由实际持仓市值加现金得到的账户净值
corporate_actions_realistic.csv  显式票息、到期、回售、赎回、退市和违约回收事件
```

执行顺序和约束：

```text
1. 每晚先刷新强赎证据；即使是非交易日也执行这一步。交易日再应用已确认且到期的公司行为，用最新面板收盘价盯市；下一轮信号随后读取更新后的现金和实际持仓作为缓冲带基准。
2. 在信号日冻结目标名单和目标权重；信号日不成交，严格等下一交易日。目标权重意外超过 100% 时先归一化，禁止形成杠杆或凭空增加本金。
3. 用账户当时净值把目标权重换成张数，并向下取 10 张整手。已有持仓若信号日面板缺价，用账上最后有效价冻结卖单，不静默漏掉仓位。
4. 同一策略先卖后买；卖出回款扣费后才能用于买入，现金不允许为负。
5. 早晨执行前重新刷新强赎守门。刷新失败时全部 BUY 禁用；SELL 仍可继续，不能因风险数据故障增加仓位。
6. SPOT 模式买入只取卖一、卖出只取买一；盘口缺失、买卖盘交叉或报价陈旧都不成交。错过实时窗口不再用 OPEN 倒填。
7. 常规交易日按前收盘上下 20% 检查涨跌停；触及不利方向不成交。
8. 单次成交不超过实时累计成交量的 1%；无可靠成交量时不假设能够成交。
9. 停牌、无报价、涨跌停、现金不足或容量不足会留下余单；普通余单下一交易日再试一次。
10. 同一交易日重复运行不重复计数或成交；普通余单第二个交易日仍未完成则标记 FAILED，等待新信号重判。
11. 强赎、到期兑付或摘牌退出不受上述普通重试上限约束；成功刷新未解除风险且实际持仓未归零时，卖出意图持续保留。
12. 成交按万分之 2.6 计费；晚间闭环即使没有订单，也按面板最新收盘价记录实际账户净值。
13. 公司行为只处理显式事件：COUPON 入现金但保留持仓；REDEMPTION/MATURITY/PUT/DELIST/DEFAULT_RECOVERY/DEFAULT_ZERO 按每张净回收额入现金并移除持仓。缺价本身不自动等于违约；同一 event_id 只允许入账一次。
```

同一信号日的 `orders.csv` 仍是冻结事实。若现实侧车文件曾因异常没写出来，下一次运行只从这份冻结订单恢复 `orders_realistic.csv`，不会重算名单；若已有更新信号在执行，旧目录也不会覆盖新余单。

订单编号还承担成交表与余单表的主键职责。2026-07-26 审计发现，旧的强制同日重生成只按
“日期+策略+代码”编号，历史取消单可能重复。现在每批订单加入12位稳定内容指纹：完全相同的批次
重复运行仍保持幂等；同一信号日的目标内容发生变化时得到新批次编号；若只写入半批就发生碰撞，
程序拒绝继续，不静默混单。

历史 `pending_realistic.csv` 已用安全修复入口处理15个重复编号、18行重复记录；修复前先确认这些
编号没有被 `fills_realistic.csv` 引用。修复后余单表230行无重复或空编号，44条成交无重复订单号，
也没有指向不存在订单的成交。以后若再次发现历史重复，只能运行：

```powershell
py -3.14 -B -m src.paper_trading.realistic_account --repair-duplicate-pending-ids
```

只要重复编号已被成交表引用，程序会失败关闭，必须人工逐笔核对，不能自动改号。

2026-07-10 运行记录：09:35 新浪实时表响应中断，旧程序整次退出，五笔 2026-07-09 订单没有增加市场成交尝试；20:00 周五新信号按既定覆盖规则取消旧余单。审查随后确认 07-09 是周四，这五笔订单本来就不应属于周度主策略。修复后当前有效订单全部来自 07-10 周五信号，等待下一交易日执行；实时表短暂断流则由新重试器处理。

迁移边界：2026-07-09 只把当时 `positions.csv` 的权重和最后有效价离散成一个 10 万元整手快照，来源标记为 `MIGRATED_WEIGHT_SNAPSHOT`。这不是历史真实成交回放。由于一手最低需要 `价格 × 10` 元，目标金额不足一手的微小仓位会留作现金；因此复杂分散策略在 10 万元账户里会出现明显现金拖累，这是现实约束，不应归一化回满仓。

仪表盘现在按账户审计状态展示可执行账户卡片、实际张数持仓，以及6月15日起的连续周度净值。
迁移前部分明确标为“规则重建”，7月9日起为实际纸面账本；旧`paper_nav`图和旧目标权重区间均不再
进入正式页面，但底层旧账保留供历史审计。三腿账户当前`DEGRADED`，所以只显示实际张数持仓和
失败原因，不显示其资产卡、净值或区间。`dl_dv_blend`直到7月3日才建立，因此不向6月倒填。

2026-07-24 历史现实快照（已由本页顶部7月31日状态覆盖）：主策略净值100,320.75元、现金13,619.20元（13.58%）；`dl_dv_blend`
净值100,883.20元；`rp_three`净值101,204.05元。7月24日新冻结的主策略10笔、270张余单，
以及其他策略余单，都等待7月27日下一交易日的实时窗口，不在周末假成交。主策略11条既有成交的
金额加权实现偏差为230.03bp，信号到成交中位和最大均为5个自然日，因此暂不用于校准纯滑点。

## 当前限制

```text
1. 没有接券商接口，也没有真实成交回报。
2. positions.csv 只在 review_daily 加 --update-positions 时更新，避免误覆盖。
3. layered_ma60 的 MA60 降仓只控制总仓位，剩余仓位视作现金。
4. 信号依赖本地 data/，若数据没有更新，模拟盘日期也不会更新。
5. 可执行账户已加入整手、现金、费用、容量和余单重试；旧权重台账继续保留供审计。
6. 周报只能汇总已经写入本地台账的内容；如果没有把真实模拟成交写进 trades.csv，周报会提示成交总账缺口。
7. SPOT 新鲜度仍是基于无日期的 ticktime 做时间窗口判断，不是交易所级行情序号；未接券商回报前保守拒绝可疑快照。
8. 三家官方源的“不提前赎回”当前纸面守门仍只用标题级证据，因此暂用自公告日起 30 日的保守有效期；另有 PDF 正文解析侧车用于近期持仓公告复核，结果标为 `PARSED_NEEDS_REVIEW`，不会自动解除风险。
9. 主策略和双低深度价值历史路径已通过当前严格终值检查；RP_three仍因34只历史持仓券缺口失败关闭。实时守门只改善建立后的执行，不能替代任一历史账户的逐券终值证据。
10. 2026-08-03的54笔`REALISTIC_PAPER_OPEN(open@)`属于事后历史重建。它们只维持现金、张数和
    净值连续性，必须从真实成交率、滑点分布和容量参数校准样本中排除。
```

2026-08-05两个计划任务已重新注册并等待首轮成功验证。07-31名单已按用户指示生成08-03开盘的
54笔历史重建记录（OPEN模式、官方开盘价加减12bp，仅此次事后补跑），计划中的CB_AutoFills
每交易日09:35按实时SPOT口径成交、
错过窗口仍保留未成交不事后补价。继续积累 `fills_realistic.csv` 和失败原因，用可验证的实时成交
记录校准容量上限和费用假设；08-03历史重建以及SPOT的`last@`回退价均不进入滑点参数。公司行为
仍要求官方净兑付金额确认；PDF解析先作为待复核侧车，不直接替代人工确认。未接券商回报前仍不能
称为真实成交。

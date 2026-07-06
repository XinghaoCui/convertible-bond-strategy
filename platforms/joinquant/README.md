# 聚宽模拟盘接入说明

> 2026-07-06 状态：两轮实测证实聚宽回测引擎不支持可转债成交（详见文末两节），
> 聚宽已降级为云端候选池对照，脚本默认 diagnostic_only=True 不再发单。
> 执行证据走本地手工记录（docs/paper_trading.md 的 prepare_fills 流程）。
> 本文其余章节保留为排错历史记录。

本目录放聚宽模拟交易使用的外部平台策略。当前只迁移主线策略：

```text
baseline_buffer = 双低 + 缓冲带x2
```

本地仓库的正式研究主线是“裸双低 + 到期过滤 + 缓冲带x2”。聚宽脚本先只保留双低和缓冲带，没有完全复刻“到期>=1年”过滤。原因是第一阶段目标不是追求策略完全一致，而是先确认聚宽能稳定完成三件事：

```text
拿到可转债转股溢价率数据
拿到可转债前一交易日收盘价
生成目标持仓并发出模拟订单
```

这三件事跑通后，再逐步加到期过滤、强赎监控和执行约束。

## 为什么先用聚宽

在不能开券商模拟柜台的前提下，聚宽的优势是：

```text
1. 可以云端定时运行，不依赖本机开机。
2. 有网页模拟盘，便于观察净值、持仓和订单。
3. 有可转债数据表和行情接口，可以独立生成双低候选。
4. 策略代码可以保持 Python 形式，迁移成本低。
```

米筐实时模拟更接近盘口，但可转债功能有企业版门槛；PTrade/QMT更接近券商真实交易，但你当前不能开模拟柜台。因此第一阶段用聚宽最可落地。

## 策略文件

```text
platforms/joinquant/baseline_buffer.py      当前唯一推荐复制的主脚本
platforms/joinquant/baseline_buffer_v3.py   历史调试版，不再推荐
platforms/joinquant/baseline_buffer_v4.py   历史调试版，不再推荐
platforms/joinquant/baseline_buffer_v5.py   历史调试版，不再推荐
```

后续只复制 `baseline_buffer.py`。旧版保留只是为了追溯之前排错，不再继续维护。

## 运行口径

脚本内定时：

```text
09:05  用上一交易日数据生成目标持仓
09:35  发模拟调仓订单
14:55  打印持仓观察日志
```

调仓频率：

```text
每周第一个交易日调仓一次
```

这对应本地回测的核心纪律：

```text
t日收盘信号，t+1开盘后成交
```

只是聚宽模拟盘无法精确卡到开盘集合竞价成交，所以用 09:35 作为更稳的可成交时点。

## 初始参数

```text
持仓数量：20
缓冲带：2.0，也就是持仓仍在前40名内就保留
滑点：50bp 价格相关滑点
最小调仓金额：1000元
```

这些参数偏保守，目的是先验证可执行性，而不是追漂亮净值。

## 聚宽模拟盘设置建议

新建模拟交易时建议：

```text
初始资金：100000元
频率：分钟级模拟
基准：中证转债指数，如平台不支持则忽略
策略：baseline_buffer.py
```

第一次开跑后重点看：

```text
1. 09:05 是否打印 CONVERT_TABLE
2. 09:05 是否打印 CANDIDATE_BUILD，且 final_candidates > 20
3. 09:05 是否打印 TARGET_READY target_count=20
4. 09:35 是否打印 ORDER_BUY 或 ORDER_SELL
5. 14:55 是否打印 OBSERVE，且 cb_positions 接近 20
6. 订单是否买到 11xxxx.XSHG 或 12xxxx.XSHE 的可转债，而不是股票或基金
```

最重要的成功日志是：

```text
CONVERT_TABLE date=... rows=...
CANDIDATE_BUILD ... final_candidates=...
TARGET_READY signal_date=... target_count=20 ...
ORDER_BUY 11xxxx.XSHG ...
ORDER_BUY 12xxxx.XSHE ...
OBSERVE ... cb_positions=...
```

如果没有这些日志，不要判断策略收益，先排查数据和订单链路。

## 每日观察

聚宽网页重点看：

```text
订单
成交
持仓
可用现金
净值曲线
运行日志
```

本地仓库继续每天跑：

```powershell
py -3.14 -B -m src.paper_trading.run_daily
py -3.14 -B -m src.paper_trading.weekly_report
```

如果本地信号日还没推进，而聚宽已经推进，优先相信聚宽的准时运行情况，但不要立刻判断策略好坏。真正要比较的是连续2到4周的：

```text
换手
成交失败
滑点
持仓偏离
执行日志完整性
```

## 当前已知差异

```text
1. 聚宽版第一版没有完全复刻本地的到期>=1年过滤。
2. 聚宽可转债数据口径可能与东财/集思录不同，双低排名会有差异。
3. 聚宽模拟撮合不是券商真实盘口，仍不是实盘。
4. 可转债走默认 stock 账户（pindex=0）下单；尚未加入手工撤单复盘。
   注：聚宽合法 SubPortfolioConfig type 无 'bond'，可转债本就用 stock 账户。
5. 50bp滑点是保守近似，不是逐券动态滑点。
6. 2026-07-06 两轮实测最终结论（详见文末两节）：聚宽回测引擎无可转债行情数据，
   分钟级和天级都把一切可转债订单判"今日停牌"拒单，平台能力边界、非本方代码问题。
   聚宽降级为候选池对照（diagnostic_only=True），执行证据走本地 prepare_fills。
```

## 判断是否继续用聚宽

先跑一周。满足下面条件就继续：

```text
1. 每个交易日定时任务都正常触发。
2. 每周调仓日能发出可转债订单。
3. 持仓数量、仓位和本地目标没有明显偏离。
4. 模拟成交价格没有离谱。
5. 运行日志足够清楚，方便复盘。
```

如果一周内出现可转债无法下单、数据缺失严重、定时任务不稳定，再退回本地纸面盘或改试米筐。

## 下一步操作

在聚宽里先不要直接开长期模拟。按这个顺序做：

```text
1. 新建策略，完整复制 platforms/joinquant/baseline_buffer.py。
2. 先跑短回测：2026-05-01 到 2026-06-05，初始资金 100000 元。
3. 看日志是否出现 CONVERT_TABLE、CANDIDATE_BUILD、TARGET_READY、ORDER_BUY、OBSERVE。
4. 如果 final_candidates > 20 且有 ORDER_BUY，再开模拟交易。
5. 如果 final_candidates=0、price_rows=0 或没有 ORDER_BUY，把完整日志复制回来排查。
```

这次新主脚本把平台设置都包进安全 `try`，用 `CONBOND_DAILY_CONVERT` 查转股溢价率，用 `get_price` 查前一交易日收盘价，并给批量取价失败留了单券取价 fallback。目标是减少“代码直接报错”或“一直全现金但不知道原因”的情况。

## 旧版问题记录

之前 v3/v4/v5 的主要问题是版本太多、排错路径太复杂。后续只维护 `baseline_buffer.py`。

2026-06-10 定位到全现金的真正原因：转股溢价率表（`CONBOND_DAILY_CONVERT`）一切正常，
`premium_notna=310`、`raw_merge_rows=310`，但 `close_notna=0`、`price_sample` 里 close 全是 nan。
即问题不在证券池、不在 merge、不在数值清洗，而在 `get_price` 对可转债取单日收盘价返回全 nan。
新版 `baseline_buffer.py` 因此把取价主来源改为 bond 数据库的可转债日行情表（与溢价率表同源同口径），
`get_price` 降级为 fallback，并在首次构建候选时打印 `BOND_TABLES` / `BOND_TABLE price_like_columns`
自检日志，便于在不同聚宽版本下确认真实表名和价格列名。

如果聚宽仍然全现金，只看新脚本的固定日志字段：

```text
BOND_TABLES candidates / BOND_TABLE price_like_columns
PRICE_TABLE table / date / close_notna
CONVERT_TABLE rows
CANDIDATE_BUILD conv_rows / premium_notna / price_rows / raw_merge_rows / close_notna / positive_close / final_candidates
TARGET_READY target_count
ORDER_BUY / ORDER_SELL
OBSERVE cb_positions
```

常见失败判断：

```text
CONVERT_TABLE 没有出现：聚宽 bond 表或字段不可用。
close_notna=0（旧症状）：get_price 对可转债返回全 nan，已改用 bond 价格表为主来源。
PRICE_TABLE 未出现：候选价格表名都不匹配，把 BOND_TABLES 那行发回来确认真实表名。
PRICE_TABLE 出现但 close_notna=0：表对列不对，把 BOND_TABLE price_like_columns 发回来。
raw_merge_rows=0：转股表 security 与价格表 security 对不上。
final_candidates>20 但没有 ORDER_BUY：交易函数、交易时间或模拟盘权限问题；
  也可能是被 SKIP_PAUSED 全拦（2026-06-29 已修，见下）。
```

## 2026-06-29 候选池跑通后撞到假停牌全拦

```text
进展：候选池终于跑通，日志出现 final_candidates=310、target_count=20、TOP10/TARGET 都正确。
  困扰多轮的 close 全 nan / merged_candidates=0 已解决。

新症状：09:35 下单时 20 只目标券全部 SKIP_PAUSED（判为停牌）被跳过，账户仍全现金。

根因：rebalance 用 is_paused()（即 get_current_data()[security].paused）做下单前停牌护栏。
  聚宽回测里可转债的 paused 字段不可靠，会对正常交易券系统性误报 True。
  源头核验（akshare 真实行情）：2026-05-06 三房110092/闻泰110081/旺能128141/新港111013
  全部正常交易，成交量 200万~1845万张，根本没停牌。20 只一天全停牌本就不可能。

修复：移除 rebalance 里的 is_paused 硬跳过，降级为只打 PAUSED_FLAG 日志不拦单。
  真停牌的券由下游两道真护栏兜底：拿不到价 -> SKIP_NO_PRICE，下单量不足一手 -> SKIP_TINY，
  且 order_target 对真停牌券本就不会成交。is_paused 函数保留但仅供诊断。

下一步：复制 baseline_buffer.py 重测 2026-05-01~06-05，确认 09:35 出现 ORDER_BUY、
  14:55 OBSERVE 的 cb_positions > 0、账户不再全现金。
```

## 2026-06-29 续：去掉假停牌后又撞到"被当股票撮合"

```text
进展：去掉 is_paused 硬跳过后，ORDER_BUY 真的发出来了。但每只券紧接着连撞两条：
  "开仓数量必须是100的整数倍，调整为 0" → 下单数量被砍成 0
  "下单失败，证券(xxx)今日停牌: StockOrder..." → 0 股空单被拒（个别报"未上市或已退市"）
  结果还是全现金。

根因（StockOrder 类名是铁证）：聚宽默认是股票账户，可转债打到股票账户会被当股票撮合，
  要求 100 股整数倍（可转债真实是 10 张一手）、误报 StockOrder 停牌。我们按 10 张算出的
  40/50 张被股票规则砍成 0。而且 10万÷20只=每只5000元，连 100 张一手（约1.2万）都买不起，
  就算改 100 整数倍也照样取整成 0，这本身就说明"被当股票"了，不是仓位问题。
  停牌依旧是假的：akshare 已证实这些券当天巨量成交。

修复尝试（已证伪，保留记录）：initialize 用 set_subportfolios 配
  [SubPortfolioConfig(cash=0, type='stock'), SubPortfolioConfig(cash=本金, type='bond')]。
  这一版错了：'bond' 不是聚宽合法的 SubPortfolioConfig type，set_subportfolios 抛空异常、
  回退单账户，日志只剩一行 "set_subportfolios skipped, fallback to single account:"（异常消息为空），
  问题原样还在。教训：又一次凭综合来源（非官方原文）下结论，没核实 type 合法值就改。

正解（已核实 type 合法值）：可转债在聚宽里就用 'stock' 类型账户，它和股票一样在交易所挂牌、
  走股票子账户结算，没有单独的可转债/bond type。合法 type 只有 stock / stock_margin /
  index_futures / futures / open_fund / bond_fund / mmf 等，bond_fund 是债券基金不是可转债。
  所以根本不需要配子账户，默认主组合（pindex=0）就是 stock 账户。已回退掉 SubPortfolioConfig，
  g.bond_pindex=0，下单/估值走主组合。

仍待查的真问题：可转债在 stock 账户里为何被要求"100 整数倍"而非 10 张一手？
  真实规则：沪深可转债最小交易单位都是 10 张（每张面值100元，10张=一手），不是 100。
  聚宽报 100 整数倍 + StockOrder，高度怀疑是把这些券识别成了股票而非可转债。
  下一步先诊断不猜：prepare_targets 里对前 3 只目标券打印 get_security_info（SECINFO 日志），
  看聚宽这个环境把它们的 type 识别成什么、最小交易单位是多少，再决定下单怎么改。

诚实边界：聚宽平台脚本本地只过语法检查，跑不了 get_security_info/order_target，必须用户在聚宽端实测。

下一步：复制最新 baseline_buffer.py 重测 2026-05-01~06-05，把 SECINFO 那几行日志贴回来：
  SECINFO 110092.XSHG -> {'type': ..., 'min_volume'/'lot': ...}
  据此判断是代码格式问题、type 识别问题，还是下单函数取整问题。
```

## 2026-07-06 SECINFO 实测结果：病根定位，下一轮改两个回测设置

用户在聚宽端跑了 2026-05-01 到 06-05 的分钟级短回测（初始资金 10 万），把 09:05 和
09:35 的完整日志贴了回来。这份日志把上面"仍待查的真问题"回答完了。

三条实测事实：

```text
1. SECINFO 110092.XSHG -> {'type': 'conbond', 'name': 'sfzz', ...}
   三只券全部 type='conbond'。标的识别正确，"被登记成股票"的假设排除。
   但 Security 对象没有任何交易单位属性（min_volume/lot/trade_unit/round_lot 全部
   不存在），10 张还是 100 股的规则不在元数据里，藏在撮合引擎里。
2. 每笔下单都是"开仓数量必须是100的整数倍，调整为 0" + StockOrder：
   撮合引擎没有可转债订单通道，一律按股票规则包装。我们按真实市场 10 张一手
   算出的 30~50 张全被砍成 0。
3. 20 只目标券全部 PAUSED_FLAG=True 且下单报"今日停牌"（另有 1 只报"未上市或已退市"），
   而 akshare 核实当天这些券成交量数百万到千万张。解释：这是分钟级回测，聚宽的
   回测数据里可转债只有日线（CONBOND_DAILY_PRICE 查数正常），没有分钟行情，
   09:35 撮合引擎拿不到分钟报价就把所有券判成停牌。假停牌的根源是缺分钟数据。
```

诊断结论：卡点是两层叠加，都在聚宽引擎侧，不是我们的代码 bug：

```text
分钟级回测 + 可转债 = 必然全员假停牌（无分钟行情）
100 整数倍 + 10 万资金 20 只等权 = 必然取整成 0（每只 5 千，一手 100 张约 1.2 万都不够）
```

已对症改脚本（baseline_buffer.py）：

```text
g.lot_size 10 改 100：迁就聚宽引擎的 100 整数倍规则。真实市场仍是 10 张一手，
  迁移到真实盘或其他平台时要改回 10（代码里有注释）。
新增 ALL_SKIP_TINY 警告：全部目标被取整成 0 时明确提示"初始资金买不起一手"，
  不再让人对着一排 SKIP_TINY 猜。
文件头写入本节结论与推荐回测设置。
```

下一轮实测（改两个设置，代码不用再动）：

```text
频率：天级（不要分钟级）
初始资金：1,000,000
时间：2026-05-01 到 2026-06-05
看什么：09:35 的 ORDER_BUY 后面是否跟着成交（不再有"100 整数倍调整为 0"和
  "今日停牌"），14:55 OBSERVE 的 cb_positions 是否 > 0、账户不再全现金。
```

诚实边界：天级频率能否绕开假停牌是待验证假设（依据是日线数据在 bond 数据库里
确实存在），不是已证实的结论。如果天级回测依然拒单，说明聚宽回测引擎根本不支持
可转债成交，聚宽就降级为只做候选池对照，执行证据全部走本地手工记录
（prepare_fills，见 docs/paper_trading.md）。

## 2026-07-06 续：天级复测证伪最后一个假设，聚宽降级为候选池对照

用户按推荐设置复测（天级频率、初始资金 1000 万、同时间段、Python3）：

```text
取整问题消失：ORDER_BUY 张数 4000~5300（100 整数倍），无一条"调整为 0"，
  无 ALL_SKIP_TINY。lot_size=100 加大资金的修法有效。
但 20 只目标券依然全部"下单失败，证券今日停牌"（123129 报"未上市或已退市"），
  14:55 OBSERVE cb_positions=0、账户全现金。次日 retry 逻辑正常触发，同样全拒。
```

"天级频率能绕开假停牌"的假设被证伪。证据链就此闭合：

```text
2026-06-10 旧发现：get_price 对可转债返回全 NaN（引擎行情路径无可转债数据，
  当时被迫改用 bond 研究库 CONBOND_DAILY_PRICE 取价）。
2026-07-06 第一轮：分钟级全员假停牌。
2026-07-06 第二轮：天级依然全员假停牌，且下单尺寸已完全合规。
结论：聚宽撮合引擎的行情库里没有可转债数据（研究库有、引擎不读），
  引擎拿不到报价就把一切可转债订单判停牌，与频率、资金、代码格式全都无关。
  这个环境的聚宽回测不支持可转债成交，是平台能力边界，不是本方代码 bug。
```

处置（执行 2026-07-06 预先写死的决策规则，不恋战）：

```text
聚宽降级为候选池对照：脚本 g.diagnostic_only 默认改 True，只跑 09:05 的
  CONVERT_TABLE/CANDIDATE_BUILD/TOP10/TARGET（这条链一直很稳，310 只候选、
  排名与本地信号可交叉对照），不再发注定失败的订单。
执行证据全部走本地手工记录：prepare_fills 两条命令 + review_daily/weekly_report
  出真实滑点分布（docs/paper_trading.md"如何看到真实滑点"一节）。
可选低成本探针（不阻塞、预期不高）：聚宽模拟交易走实时行情、与回测是不同数据
  路径，若哪天想试，把 diagnostic_only 改回 False 挂一天模拟交易看 09:35 是否
  成交即可。失败也无损失。
```

本节之前"判断是否继续用聚宽"的五条标准里，第 2 条（每周调仓日能发出可转债订单）
在回测环境被判定为平台不支持，聚宽的角色从"外部模拟盘"收缩为"云端候选池对照"。

# 聚宽模拟盘接入说明

本目录放聚宽模拟交易使用的外部平台策略。当前只迁移主线策略：

```text
baseline_buffer = 双低 + 缓冲带x2
```

本地仓库的正式研究主线是“裸双低 + 到期过滤 + 缓冲带x2”。聚宽脚本第一版保留双低和缓冲带，但没有完全复刻“到期>=1年”过滤，因为聚宽策略运行环境里最方便拿到的是可转债每日转股溢价率表和日行情，未把本地全域表里的到期字段直接带过去。这个版本先用于外部模拟成交、准时运行和持仓观察，不替代本地回测结论。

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
platforms/joinquant/baseline_buffer.py      最新主脚本
platforms/joinquant/baseline_buffer_v4.py   v4 显式版本，避免聚宽编辑器或浏览器缓存旧代码
platforms/joinquant/baseline_buffer_v5.py   v5 显式版本，增加数值清洗和更细日志
```

把 `baseline_buffer.py` 或当前指定的显式版本完整复制到聚宽策略编辑器，新建模拟交易。若用户反馈“还是上一版代码”，优先让用户复制显式版本文件，例如 `baseline_buffer_v5.py`。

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
1. 09:05 是否按时打印 signal_date 和 top10 double-low
2. 09:35 是否生成订单
3. 订单是否买到可转债，而不是股票或基金
4. 持仓数量是否接近20只
5. 计划换手是否合理
6. 聚宽持仓和本地 data/paper/positions.csv 是否大体一致
```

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
4. 聚宽脚本按等权目标下单，还没有加入整数手、最小交易单位和手工撤单复盘。
5. 50bp滑点是保守近似，不是逐券动态滑点。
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

## 2026-06-08 全现金修复记录

第一次在聚宽回测时出现：

```text
2026-05-06 09:05:00 - 警告 - 2026-04-30 无候选人
2026-05-06 14:55:00 - total_value=100000 cash=100000 cb_positions=0
2026-05-07 09:05:00 - 非每周再平衡日
```

判断：不是下单失败，而是 09:05 没有生成候选池，导致目标持仓为空。旧版还只在每周第一个交易日尝试调仓，所以第一天失败后，后面几天会继续保持现金。

已修复：

```text
v2:
1. 不再依赖 get_all_securities(types="conbond") 取可转债池。
   改为直接使用 bond.CONBOND_DAILY_CONVERT 作为候选来源。

v3:
2. 如果账户还没有任何可转债持仓，即使不是每周第一个交易日，也继续尝试首次建仓。
   这样 5月6日候选为空后，5月7日会再次尝试，而不是等到下周。

v4:
3. 转股溢价率表和价格表改用 6 位 bond_code 合并，不再依赖完整 security 字符串完全一致。

v5:
4. 对 close 和 convert_premium_rate 做数值清洗，兼容百分号、中文百分号、逗号、空白和空字符串。
   同时增加 raw_merge_rows、close_notna、premium_notna、positive_close_rows 和原始数值样例日志。

调试日志:
5. 增加候选构建日志：
   candidate build: convert_rows=... price_rows=... raw_merge_rows=... close_notna=... premium_notna=... positive_close_rows=... merged_candidates=...
```

把新版 `baseline_buffer.py` 重新复制到聚宽后，回测日志里应至少看到：

```text
candidate build: convert_rows=... price_rows=... merged_candidates=...
signal_date=... target_count=20 planned_turnover=...
ORDER 11xxxx.XSHG ...
ORDER 12xxxx.XSHE ...
```

### 当前未解决点

用户复制 v4 后，最新日志为：

```text
candidate build: convert_rows=310 price_rows=310 merged_candidates=0
merge sample conv=[{'bond_code':'123114','security':'123114.XSHE'}, ...]
price=[{'bond_code':'123114','security':'123114.XSHE'}, ...]
```

这说明：

```text
1. bond.CONBOND_DAILY_CONVERT 能取到 310 行。
2. get_price 也能取到 310 行。
3. 两边样例 bond_code 已经一致，例如 123114。
4. 仍然 merged_candidates=0，问题大概率在合并后的数值清洗阶段。
```

最可能原因：

```text
convert_premium_rate 或 close 在聚宽环境里不是普通数字，可能含 %、逗号、空字符串、中文格式或对象类型。
pd.to_numeric 后 close/premium 全部变成 NaN，随后 dropna 把候选全删掉。
```

v5 已完成。下一次复制 `baseline_buffer_v5.py` 后，应重点看：

```text
1. raw_merge_rows 是否大于 0。
2. close_notna、premium_notna 是否接近 raw_merge_rows。
3. positive_close_rows 是否大于 20。
4. merged_candidates 是否大于 20。
5. 若 merged_candidates 大于 20，再看 target_count=20 和 ORDER 日志。
```

如果仍然全现金，把这些日志复制回来：

```text
candidate build
raw merge / numeric clean
close/premium raw sample
empty / no candidates 警告
```

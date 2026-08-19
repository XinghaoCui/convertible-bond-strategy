# 可转债全域数据质量检查报告（2026-08-12）

- 全域记录数：**1047**（含已退市/已摘牌历史券 723 只，刻意保留以缓解幸存者偏差）
- 当前可交易：**324** 只（策略实际选券范围）
- 主键（转债代码）重复：**0**
- 双低分可计算比例：全域 31.04%，**可交易口径 99.69%**

## 源覆盖
- 已上市：1039
- 集思录强赎表覆盖（在转股期/可交易）：317
- 新浪实时行情覆盖：308

## 关键列缺失率（可交易口径 / 全域口径）
- bond_code: 可交易 0.0% / 全域 0.0%
- bond_price: 可交易 0.0% / 全域 0.0%
- conv_premium_rate: 可交易 0.31% / 全域 68.96%
- double_low_score: 可交易 0.31% / 全域 68.96%
- rating: 可交易 0.31% / 全域 0.19%

## 价格异常（可交易口径）
- 低于 70.0：1
- 高于 400.0：10
- 非正价：0
- 待核对清单：
    - 118064 联瑞转债 @ 409.662
    - 118058 微导转债 @ 441.804
    - 123255 鼎龙转债 @ 442.6
    - 123176 精测转2 @ 470.0
    - 118030 睿创转债 @ 547.38
    - 127037 银轮转债 @ 559.0
    - 127096 泰坦转债 @ 582.472
    - 113615 金诚转债 @ 756.763
    - 123241 欧通转债 @ 886.0
    - 123118 惠城转债 @ 1000.005
    - 110072 广汇转债 @ 44.267

## 评级分布（前 20）
- AA: 283
- AA-: 271
- A+: 162
- AA+: 110
- AAA: 104
- A: 45
- A-: 15
- AA+sti: 10
- CC: 7
- BBB+: 7
- C: 4
- B-: 4
- AA-sti: 4
- BBB: 4
- AAsti: 4
- A+sti: 3
- nan: 2
- CCC: 2
- BBB+sti: 1
- A-sti: 1

## 字段可靠性分级
- **高**：bond_code, bond_name, stock_code, stock_name, bond_price, stock_price, conv_price, conv_value, conv_premium_rate, double_low_score, rating, issue_size, outstanding_size, maturity_date, conv_start_date, redeem_trigger_price, redeem_status, list_date, is_listed, in_redeem_universe, in_spot_universe, outstanding_size_source, outstanding_size_is_fallback, snapshot_date
- **中**：volume, amount
- **低**：last_trade_date, redeem_count_days

> 说明：免费接口默认不含已退市/已摘牌转债，存在幸存者偏差，回测结论需保守解读。
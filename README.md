# Convertible Bond Strategy

本项目研究 A 股可转债中的小资金轮动策略。第一版基线策略采用双低可转债轮动，后续会在数据、回测、风控和模拟盘验证完成后，再考虑增强规则。

## 研究目标

建立一套适合小资金执行的可转债策略流程:

```text
数据获取
信号计算
风险过滤
组合构建
回测评估
模拟盘跟踪
实盘前检查
```

策略不承诺稳定盈利。项目重点是验证双低信号是否还有超额收益，并控制信用风险、强赎风险、流动性风险和执行误差。

## 基线策略

双低分:

```text
double_low_score = bond_price + 100 * conversion_premium
```

基础规则:

```text
按双低分从低到高排序
剔除高风险标的
选择前 N 只可转债
等权持有
按周度或月度调仓
```

第一轮会测试 `N = 10, 20, 30, 50`，并比较不同调仓频率和交易成本假设。

## 风险控制方向

第一版会优先处理这些风险:

```text
强赎公告和接近强赎触发
低评级和潜在违约
正股 ST、低价和退市风险
到期时间过短
成交额不足
单券集中度过高
```

## 目录结构

```text
src/        代码
  config.py        全局配置：路径、数据源优先级、风控阈值
  data/            数据层：多源采集、合并、存储、质量检查
    sources/       可插拔数据源适配器（东财 / 集思录 / 新浪 / 宁稳网）
docs/       策略说明和研究记录
data/       本地数据，默认不提交到 Git
reports/    回测图表和阶段报告，默认不提交到 Git
notebooks/  临时研究 notebook
```

## 数据层

采用多源采集，统一接口接入，互相补字段和交叉校验：

```text
东方财富   全市场可转债一览（含历史券，缓解幸存者偏差），转股溢价率、评级、发行规模
集思录     到期日、剩余规模、强赎触发价与强赎状态（风控关键字段）
新浪       实时价、成交量、成交额（流动性）
宁稳网     交叉校验源，适配器接口已留好，待接入
```

运行：

```bash
python -m src.data.fetch_cb_list      # 横截面快照 + 数据质量报告
python -m src.data.fetch_daily        # 转债与正股日线（增量续传）
python -m src.data.build_panel        # 收盘价面板 + 日线质量报告
python -m src.data.build_double_low   # 历史双低面板（双口径互验）+ 报告
python -m src.backtest.run_backtest   # 基线回测 + 参数扫描 + 净值图
python -m src.backtest.run_filters    # 风控过滤逐个评估 + 缓冲带对比
python -m src.backtest.run_enhance    # 信号增强 + 择时，样本内外验证
python -m src.backtest.run_downward   # 下修事件研究 + 预判策略
python -m src.backtest.run_weighting  # 双低分配比（价格 vs 溢价率）扫描
python -m src.backtest.run_execution  # 成本/滑点压力测试 + 缓冲带执行可行性评估
python -m src.backtest.run_optimizations # 多方向优化实验
python -m src.backtest.run_priority_optimizations # 第二层重点优化实验
python -m src.backtest.run_drawdown_optimizations # 第三层收益/回撤优化实验
python -m src.backtest.run_robustness # MA降仓/波动目标参数稳健性 + 热力图
python -m src.backtest.run_practical_optimizations # 实盘前执行可行性统一实验
python -m src.reports.build_charts # 把核心结果转成 docs/assets 可提交图表
python -m src.paper_trading.generate_signals --strategy baseline_buffer # 模拟盘主策略信号
python -m src.paper_trading.generate_signals --strategy layered_vol18_floor70 # 模拟盘优化候选信号（当前并行跟踪）
python -m src.paper_trading.generate_signals --strategy layered_ma60 # 模拟盘 MA降仓观察信号（可选）
python -m src.paper_trading.review_daily --date 2026-06-03 --strategy baseline_buffer # 模拟盘日终复盘
python -m src.paper_trading.run_daily # 批量跑 baseline_buffer 与 layered_vol18_floor70 的每日纸面流程
python -m src.paper_trading.weekly_report # 汇总纸面模拟周报和执行图表
```

数据源细节见 `docs/data_sources.md`，回测方法见 `docs/backtest.md`，增强与样本外验证见 `docs/enhancements.md`，多方向优化实验见 `docs/optimizations.md`，第二层重点优化见 `docs/priority_optimizations.md`，收益/回撤优化见 `docs/drawdown_optimizations.md`，参数稳健性见 `docs/robustness.md`，实盘前执行可行性见 `docs/practical_optimizations.md`，图表索引见 `docs/charts.md`，模拟盘环境见 `docs/paper_trading.md`。

## 当前状态

阶段 1 数据打通 + 阶段 2 基线回测 + 阶段 3 风控过滤 + 阶段 4 增强策略已完成。阶段 5 前置的成本/滑点压力测试、多方向优化实验、参数稳健性检查、实盘前执行可行性统一实验、纸面模拟跟踪启动、每日入口和周报入口已完成。

数据：

```text
横截面 1016 只（含历史券），日线转债 26.9 万行 + 正股 57.1 万行，覆盖 2018-09 至今
历史双低面板 26.6 万行 / 328 只，主口径溢价率/债底/双低分覆盖 100%（双口径互验）
```

基线回测（双低轮动，N=20 周度 10bp，无泄漏，2018-09~2026-06）：

```text
累计 139.5%，年化 11.94%，最大回撤 -20.6%，夏普 0.86，月胜率 69.9%
中证转债指数同期年化 7.76%，超额 +4.18%
参数扫描稳健：持仓越集中收益越高（N=10>20>50），说明双低信号有区分度
```

风控过滤（逐个评估，成本 20bp）：

```text
价格上限/强赎这类「上行封顶」过滤会砍掉赢家，单独加入收益与夏普双降，不照搬面试版规则
五个过滤器里只有「到期≥1 年」真正改善风险调整后收益（夏普 0.78→0.83）
降换手缓冲带最有效：buffer×2.0 把年换手从约 1260% 砍到约 380%（降七成），夏普基本不掉
```

增强策略（严格样本内外验证，IS 2018-2022 / OOS 2023-2026）：

```text
小盘 tilt、zscore 双低、择时降仓、下修博弈、配比扫描，没有一个在样本外稳健跑赢基线
下修事件 alpha 真实（公告前 30 日 +4.2%、胜率 84%）但简单预判篮子不能稳健兑现
双低配比 score=价格+k×溢价率，k=1 等权在样本内外都接近峰值，重调配比无额外夏普
结论：基线「双低 + 到期过滤」稳健、难被简单技巧超越，是当前推荐进入纸面模拟验证的策略
  全样本 11.6% / 夏普 0.83 / 回撤 -21%，年化跑赢中证转债约 4%
```

执行成本压力测试：

```text
高换手基线在 50bp 单边成本下，年化降到 6.42%，夏普降到 0.51
到期过滤 + 缓冲带x2 将年换手从约 1260% 降到约 383%
该版本在 50bp 固定成本下年化 9.60%、夏普 0.72；在 30/50/80bp 流动性分档滑点下年化 9.93%、夏普 0.74
结论：当前更适合模拟盘的版本是「双低 + 到期过滤 + 缓冲带x2」，不是纸面收益最高的高换手版本
```

多方向优化实验：

```text
反波动加权降低回撤但收益、夏普和换手不理想，暂不采用
信号平滑能降换手，但全样本收益和夏普弱于推荐基线
三层组合全样本略好（11.88%/夏普0.82），但换手过高，需下一轮叠降换手机制
强赎风险分层惩罚效果弱，强赎更适合做监控和执行规则
双低70%+下修30% sleeve 的 OOS 夏普较高（0.93），但样本内弱，需更细下修概率模型
流动性过滤降回撤但压收益，适合放到模拟盘执行层而非硬选券过滤
```

第二层重点优化：

```text
三层组合+层内缓冲：20bp 全样本 12.39%/夏普0.86，OOS 17.63%/夏普1.13，换手约 639%
50bp 下仍有全样本 10.25%/夏普0.73，OOS 14.58%/夏普0.96
月度三层组合与层内缓冲结果接近，说明三层组合更怕过度交易
精细下修 sleeve 反而弱化，说明下修 alpha 不能靠简单静态过滤器堆出来
20日信号平滑只适合作为降换手备选，不是收益增强主线
```

第三层收益/回撤优化：

```text
三层缓冲+市场温度MA60降至70%：20bp 全样本 11.04%/回撤-22.49%/夏普0.84，OOS 14.95%/夏普1.08
三层缓冲+波动目标14%：20bp 全样本 11.18%/回撤-20.72%/夏普0.90，降回撤明显但高成本收益一般
三层缓冲+波动目标18%：20bp 全样本 11.98%/回撤-21.36%/夏普0.89，收益保留更多
防守层加权、价格软约束、回撤预算止损没有成为主线
当前新增「回撤控制候选」：三层组合 + 层内缓冲 + 波动目标18%/底仓70%
```

参数稳健性检查（现金仓位与再平衡成本计入引擎）：

```text
MA降仓：MA40/60/80/100 × 降至60/70/80%，动态滑点下最佳 MA40降至80% 为 10.00%/回撤-25.12%/夏普0.76
波动目标：12/14/16/18% × 底仓50/60/70%，动态滑点下波动目标18%/底仓70% 为 10.74%/回撤-23.24%/夏普0.81
波动目标能更稳定地压回撤；MA降仓在真实交易成本口径下换手和成本偏高
当前不直接替换主策略，把波动目标18%/底仓70%作为回撤控制候选继续观察
```

实盘前执行可行性统一实验：

```text
执行层低流动性跳过/每次最多新增5只：回撤降低但平均仓位约76%，动态滑点下收益降到约7%，不直接替换主策略
强赎硬过滤和强赎分层惩罚：收益和夏普明显变弱，强赎更适合做监控和禁止新买规则
低评级剔除、低评级仓位约束：结果有改善但使用当前评级快照，有前视偏差，只能作为实盘监控参考
三层单券≤6%：动态滑点 9.22%/回撤-22.33%/夏普0.77，降低回撤但平均仓位约76%，可作为风控观察项
下修 sleeve、偏债腿、低相关组合：没有形成足以替换主策略的稳定增量，暂不进入当前纸面跟踪组合
三层波动18%/底仓70%：动态滑点 10.53%/回撤-23.06%/夏普0.79，仍是优化候选里最均衡的纸面跟踪版本
极防守版三层波动12%/底仓50%：动态滑点 9.10%/回撤-21.21%/夏普0.79，可作为老板要求更低回撤时的展示版
```

图表化展示：

![第三层收益回撤散点](docs/assets/drawdown_risk_return_2026-06-08.png)

![执行成本冲击](docs/assets/execution_cost_impact_2026-06-08.png)

![稳健性收益回撤散点](docs/assets/robustness_risk_return_2026-06-08.png)

![实盘前执行可行性散点](docs/assets/practical_risk_return_2026-06-08.png)

模拟盘环境：

```text
已新增 src/paper_trading/generate_signals.py
已新增 src/paper_trading/review_daily.py
已新增 src/paper_trading/run_daily.py
已新增 src/paper_trading/weekly_report.py
已接入 baseline_buffer、layered_ma60、layered_vol18_floor70 三个纸面信号
当前开始纸面模拟跟踪两套版本：baseline_buffer 与 layered_vol18_floor70
已生成 orders/candidates/trades_template/summary 和候选池、目标权重图
已用 --assume-paper-filled 跑通日终复盘，输出 review/positions_after 和交易金额、状态、滑点图
已新增每日批量入口，输出 daily_run.md、daily_turnover_by_strategy.png、daily_trade_amount_by_strategy.png
已新增周报入口，输出 weekly_report.md、weekly_turnover.png、weekly_trade_amount.png、weekly_order_status.png
2026-06-08 已更新数据，但转债日线最新仍停在 2026-06-03，当前模拟盘信号日为 2026-06-03
首日纸面建仓已写入 data/paper/positions.csv：baseline_buffer 20 只、layered_vol18_floor70 21 只，两个策略权重和均为 100%
再次运行每日流程时，因为两套策略已经在目标持仓上，当前信号日计划换手为 0%
输出目录：data/paper/YYYY-MM-DD/<strategy>/
```

当前仍不直接替换主策略。下一步执行验证侧连续 2~4 周记录真实成交价、成交金额、未成交原因和滑点；研究侧不再密集扫参数，优先用纸面模拟验证执行成本。

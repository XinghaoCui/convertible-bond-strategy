# 可转债项目交接：动态余额数据工程暂停点

> 更新时间：2026-08-03
> 数据截止：2026-07-31
> 本轮状态：动态余额 `WAIT_DATA / 尚未验证`；正式发现层暂停在 41/99 个有效分片
> Git状态：未提交、未推送，保留开工前全部未提交改动

## 0. 动态余额官方数据工程暂停交接

### 0.1 安全停机与现场状态

用户要求今天先暂停。主 agent 已终止本轮唯一的生产发现进程，随后确认没有残留 Python 进程。
没有并行进程继续写缓存、状态表、观察数据或 composite；开工前已有未提交改动也没有被覆盖或
回滚。

```text
旧 sse_query_cache             41个分片，仅作审计证据
旧 sse_query_cache_v2          41个分片，仅作审计证据
正式 sse_query_cache_v3        41 / 99个分片
逐文件完整性复核               41有效、0无效、0归档无效
v3当前合计                     2,228条公告行、51次请求、51页
剩余分片                       58个
生产写入者                     0
```

这里的 41/99 是已通过新版缓存契约的原始发现进度，不代表解析完成、composite 通过或因子有效。
正式 composite CSV 没有被未完成抓取覆盖。

### 0.2 本轮已经修复的风险

- `src/data/fetch_exchange_balance_history.py`：SSE v3 缓存绑定查询版本、日期、关键词、显式总条数、
  分页、行数、公告身份和内容哈希；异常缓存留证后重抓。SZSE 按日期分段，强制校验
  `announceCount`，保留同公告多附件。PDF 无可信历史哈希或哈希不符时必须重下。
- `src/data/exchange_announcements.py`：整个连接、重定向和响应体读取受 45 秒墙钟硬期限约束，
  避免 socket 超时在分块读取时反复重置导致永久挂起。
- 抓取、解析、审计和合成均有排他锁。网络请求可以在单一受控进程内有限并行；SSE 前10个稳定
  分片保持串行，之后最多并发2，异常立刻回到串行。
- `src/data/build_balance_history.py`、`fetch_szse_legacy_balance.py`、
  `audit_balance_anomalies.py` 与 `build_balance_composite.py`：补齐上游版本、审计日期、目标集合、
  输入输出哈希和发布契约。任何闸门失败只写失败审计，上一份正式数据保持不动。
- 所有 `REVIEW_PARSE / REVIEW_IDENTITY / REVIEW_CONFLICT`、跨关键词身份冲突、哈希不匹配和未知
  隔离都失败关闭；隔离标记从上游原样继承。
- composite 的活动券分母来自独立市场清单。缺日线或起始日期未知的整只券仍在分母中，只能记作
  缺口，不能通过缩小分母抬高覆盖率。
- 新增 `src/data/audit_balance_signal_availability.py`，按2018-2022开发期、2023-2024历史验证、
  2025+历史留出分别审计周频信号日 `t`、`t-20` 和双端余额可用率。固定门槛为每段80%。
- `src/strategy/dynamic_balance_factor.py` 继续执行预注册公式、公告下一交易日生效、修订留版、
  晚披露旧期不覆盖已知较新期以及隔离失败关闭。代码可实现不等于因子已经验证。

四条 subagent 审查线已经结束，主 agent 已阅读其实际代码与测试并复跑专项。没有直接采用未经
复核的子智能体结论。

### 0.3 测试状态

```text
当前传输/交易所公告专项                     48/48通过
composite专项（含独立分母反例）              13/13通过
较早扩大动态余额/数据专项                    106/106通过
硬期限助手加入前的完整全套                   865/865通过，失败0、错误0、跳过0
当前最终工作树全套                           待下次重跑
```

临时依赖保留在 `%TEMP%\cb_balance_deps`，没有污染全局 Python 或改动仓库依赖。865 项全套是在
最后一个网络硬期限助手及其测试加入前跑的，因此只能作为最近完整基线，不能写成当前最终验收。

### 0.4 研究状态和硬边界

当前状态必须保持：

```text
WAIT_DATA
动态余额因子尚未验证
```

本轮没有计算 IC、ICIR、Q1-Q5 或收益标签，没有跑10/20/50bp账户，没有进入组合、机器学习、
主策略、纸面账户或仪表盘。只有发现、解析、各层审计、composite 和三阶段周频双端可用率全部通过，
才可改为 `DATA_READY_PENDING_IC`；这个状态也只表示可以开始因子检验，不表示 Alpha。

### 0.5 下次从哪里继续

1. 先读本节、`AGENTS.md`第7节和`docs/dynamic_balance_factor_prereg.md`，检查工作树与残留进程。
2. 保持单一生产写入者，从已有41个v3分片断点续传：

   ```powershell
   python -B -m src.data.fetch_exchange_balance_history --stage discover --start 2018-09-04 --end 2026-08-03 --workers 1
   ```

3. 99/99 后逐文件用正式加载器复核查询参数、总条数、分页、内容哈希和身份唯一性。失败分片先隔离
   再单独重抓，不能解析或合成。
4. 发现层全过后再解析：

   ```powershell
   $env:PYTHONPATH="$env:TEMP\cb_balance_deps"
   python -B -m src.data.fetch_exchange_balance_history --stage parse --start 2018-09-04 --end 2026-08-03 --workers 4
   ```

5. 依次运行交易所直连审计、深交所旧版/巨潮/异常审计、composite、周频 `t/t-20` 可用率审计。
6. 数据闸门失败就保留 `WAIT_DATA` 并记录精确缺口；通过也只写
   `DATA_READY_PENDING_IC`。最后复跑专项、关键反例和当前工作树全套测试。

本轮没有提交或推送授权，不要在下次接力时擅自提交。

---

以下保留本日较早完成的股票经典因子迁移实验，避免交接信息丢失。

## 1. 本轮做了什么

用户要求检验股票市场经典因子在可转债上是否有效。本轮先排除已经测试过的正股60日动量、
下行波动、RSJ、PriceToHigh和正股Amihud，再在看结果前固定五个不重复的定义：

```text
stock_momentum_12_1   正股12-1动量，赢家优先
stock_reversal_20     正股20日反转，近期输家优先
stock_lowvol_60       正股60日低波，低波优先
stock_max_return_20   正股20日MAX，低MAX优先
stock_skewness_60     正股60日已实现偏度，低正偏优先
```

使用主策略相同资格过滤、周频信号、信号日冻结、下一交易日开盘到下一周执行开盘的收益标签，
分为2018-2022开发期、2023-2024历史验证、2025+历史留出。没有扫描窗口、方向和权重。

正股未复权日收益绝对值超过22%的观察置空，不前向填充。五项共同做批内BH-FDR，并计算
Rank IC、ICIR、Q1-Q5、与双低相关性和控制双低后的增量IC。只有机械IC闸门与统计支持闸门
同时通过，才允许运行10/20/50bp严格终值账户。

## 2. 研究结果

三段数字依次为开发期、历史验证、历史留出。

| 因子 | Rank IC | Q1-Q5周收益差 | 2023+增量IC | 结论 |
| --- | ---: | ---: | ---: | --- |
| 12-1动量 | -0.0107 / -0.0186 / -0.0103 | 0.2304% / -0.0175% / 0.2045% | -0.0184 | 固定方向三段均负，失败 |
| 20日反转 | 0.0019 / -0.0031 / 0.0304 | -0.1928% / -0.1654% / -0.3083% | 0.0157 | 验证期反向，三段头尾差均负 |
| 60日低波 | 0.0407 / 0.0546 / 0.0179 | -0.1423% / 0.1093% / -0.1445% | 0.0364 | 三段IC为正，2025+头尾差反向且不显著 |
| 20日MAX | 0.0316 / 0.0382 / 0.0245 | -0.1494% / 0.0684% / -0.1270% | 0.0313 | 三段IC为正，2025+头尾差反向且不显著 |
| 60日偏度 | 0.0156 / 0.0144 / 0.0090 | 0.0701% / 0.0577% / -0.2387% | 0.0117 | 信号太弱且近期反向 |

五项状态均为`REJECTED_IC_GATE`。低波和MAX是本批信息量最高的两项，但“全截面平均排序略有
信息”没有变成稳定的极端组收益差。五项都没有获准进入账户层，所以10/20/50bp列是
`NOT_RUN_IC_GATE`，不是缺失工作，也没有任何可发布的CAGR、夏普或净值曲线。

另外登记四项`BLOCKED_POINT_IN_TIME_DATA`：账面市值比、盈利质量、资产增长和正股市值。
缺少信号日当时已知的财报版本、公告时间和逐日股本结构，不得用当前快照回填历史。

## 3. 新增与修改

```text
src/strategy/stock_classic_factors.py
src/backtest/run_stock_classic_factor_scan.py
tests/test_stock_classic_factors.py
tests/test_stock_classic_factor_scan.py
tests/test_audit_fixes.py
docs/factor_library/12_股票经典因子迁移实验_2026-08-03.md
docs/factor_library/stock_classic_factor_registry_2026-08-03.csv
docs/factor_library/README.md
docs/factor_experiment_registry.md
README.md
AGENTS.md
```

私人学习新增：

```text
00_私人学习/50_股票经典因子搬到转债为什么大多失效_2026-08-03.md
```

研究产物：

```text
reports/stock_classic_factor_scan_2026-08-03.json
reports/stock_classic_factor_scan_2026-08-03.csv
reports/stock_classic_factor_scan_2026-08-03.md
```

报告JSON使用最终协议和数据输入指纹；CSV为9行，含5项已测因子和4项数据阻断，Markdown、
CSV、JSON名称与状态已核对一致，无NaN序列化。

## 4. 测试与审查

```text
新模块针对性测试            12/12通过
扩大因子/引擎专项            97/97通过
全仓unittest discover       803/803通过
失败/错误/跳过              0/0/0
```

当前终端默认Python 3.13缺`akshare`、`tabulate`和`pymupdf`。为完成全测，只把这些依赖和
AkShare的`py-mini-racer`传递依赖临时放入系统临时目录`cb_test_deps`，没有修改全局Python、
仓库依赖或`requirements.txt`；全测结束后该临时目录已删除。

全测第一次发现`BenchmarkFreshnessTest.test_stale_cache_triggers_refetch`把新鲜数据写死为
2026-07-03；到2026-08-03时正好越过30天生产新鲜度门槛。已改成相对当天构造日期，测试语义
仍是“mtime过期必须重抓、合并旧缓存”，单项和全套复测均通过。生产基准逻辑未改。

## 5. 项目其他状态没有变化

- 主策略规则沿用2026-08-02状态；本轮没有重跑或调参。
- 纸面账户仍诚实停在2026-07-31，本轮没有生成订单、成交或净值。
- 正式仪表盘仍为`reports/dashboard_2026-08-02.html`，本轮未更新。
- 动态余额因子继续`WAIT_DATA`，没有读取暂停中的不完整余额数据。
- 两个Windows计划任务继续关闭，没有恢复自动抓取或自动成交。
- 没有提交或推送。

## 6. 股票经典因子线后续

1. 不对本批五因子反向、不换窗口、不调权重；低波和MAX只等待冻结后的未来周频数据。
2. 若要继续股票经典因子，先获取逐时点财报版本、公告时间和逐日股本结构，再单独预注册
   价值、质量、投资或规模中的一项。
3. 主线仍是固定监控主策略是否赚钱，以及在严格研究纪律下寻找新转债因子。
4. 动态余额线已由本文件第0节的新暂停点接管；恢复方式以第0.5节为准，完成数据闸门前继续
   `WAIT_DATA`。

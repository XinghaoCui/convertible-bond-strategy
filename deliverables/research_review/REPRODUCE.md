# 复现说明

## 环境

- Python 3.14
- 依赖见项目根目录`requirements.txt`
- Windows和PowerShell是当前验证环境

安装依赖：

```powershell
py -3.14 -m pip install -r requirements.txt
```

运行全套测试：

```powershell
py -3.14 -B -m unittest discover -s tests
```

生成策略仪表盘：

```powershell
py -3.14 -B -m src.reports.dashboard
```

运行主要研究入口：

```powershell
py -3.14 -B -m src.backtest.run_factor_library_ic
py -3.14 -B -m src.backtest.run_factor_master_table
py -3.14 -B -m src.backtest.run_stock_classic_factor_scan
```

## 数据说明

代码、测试、研究协议和精选结果进入Git；原始行情、公告PDF、缓存、账户明细和大体积中间产物不进入公开仓库。原因包括数据授权、仓库体积、个人路径和账户信息保护。

因此，公开仓库可以复核代码结构、公式、时序约束、失败关闭逻辑、测试和已发布结果，但在没有同一批原始数据时，不能从零生成完全相同的数值。发布目录中的JSON、CSV和Markdown保留了对应阶段的指标与审计证据；`manifests/`提供文件级哈希。

## 回测口径

正式研究合同的核心约束：

```text
主策略相同资格过滤
周频信号
信号日冻结名单
下一交易日开盘成交
Top 20，2倍缓冲带
单边10bp主口径，另做成本压力
开发期：2018-2022
历史验证：2023-2024
历史留出：2025+
```

账户曲线只有在数据覆盖、终值现金、IC稳定性、增量IC和现实性闸门均通过后才允许发布。当前终值现金v2的市场级闸门仍未通过，因此最新版仪表盘主动隐藏相关历史曲线。

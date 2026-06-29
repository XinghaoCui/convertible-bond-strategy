# 可转债策略可视化仪表盘 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 用一条命令生成一个自包含的 Plotly 交互式 HTML 仪表盘，把回测净值/回撤/风险收益/分年和模拟盘持仓/换手/滑点集中到一页，全中文标签。

**Architecture:** 新增 `src/reports/dashboard.py` 单一职责模块：三个采集函数（回测实时调引擎门面、优化读 JSON 缓存、模拟盘读 csv）→ 每类数据转一个 Plotly Figure → 区块 HTML 拼装器（数据缺失返回"暂无数据"占位）→ `assemble_html` 合成单页。新增 `src/reports/fonts.py` 注册系统中文字体供旧 matplotlib 脚本复用。任一数据源失败只降级该区块，不让整页崩。

**Tech Stack:** Python 3.14、plotly 6.8.0（已装）、pandas、复用 `src.backtest.runner` / `src.backtest.loader` / `src.backtest.benchmark`。

---

## 文件结构

| 文件 | 职责 | 创建/修改 |
| --- | --- | --- |
| `src/reports/fonts.py` | matplotlib 中文字体探测注册（雏形已写，本计划校验定稿） | 已创建 |
| `src/reports/dashboard.py` | 仪表盘主模块：采集→绘图→拼装→生成 HTML | 创建 |
| `tests/test_dashboard.py` | 字体回退、数据缺失降级、HTML 组装、净值图（雏形已写，逐任务补全） | 已创建 |
| `src/reports/build_charts.py` | 开头调 `fonts.setup_chinese_font()`，关键标题中文化 | 修改 |

数据流（只读不重算原则）：

| 数据 | 来源 | 函数 |
| --- | --- | --- |
| 主策略净值/回撤/分年/指标 + 基准 | 实时调 `runner.run_cb_backtest` | `collect_backtest()` |
| 多策略风险收益对比 | 读 `reports/drawdown_optimizations_*.json` | `collect_optimizations()` |
| 模拟盘持仓/候选/换手/滑点 | 读 `data/paper/<信号日>/<策略>/*.csv` | `collect_paper()` |

---

## Task 1: 字体模块定稿与测试

**Files:**
- Verify: `src/reports/fonts.py`（雏形已写）
- Test: `tests/test_dashboard.py`（TestFonts，雏形已写）

- [ ] **Step 1: 确认 fonts.py 内容正确**

Run: `py -3.14 -B -c "from src.reports import fonts; print(fonts.find_chinese_font())"`
Expected: 打印一个字体名（如 `SimHei`），不抛错。

- [ ] **Step 2: 运行字体测试**

Run: `py -3.14 -B -m unittest tests.test_dashboard.TestFonts -v`
Expected: 2 个测试 PASS（`test_find_returns_name_or_none`、`test_setup_does_not_raise`）。

若 fonts.py 缺失或测试失败，按以下完整内容写入 `src/reports/fonts.py`：

```python
"""matplotlib 中文字体探测与注册。"""
from __future__ import annotations

import matplotlib
import matplotlib.font_manager as fm

_CANDIDATES = ["SimHei", "Microsoft YaHei", "SimSun", "STHeiti", "WenQuanYi Zen Hei"]


def find_chinese_font() -> str | None:
    available = {f.name for f in fm.fontManager.ttflist}
    for name in _CANDIDATES:
        if name in available:
            return name
    return None


def setup_chinese_font() -> str | None:
    font = find_chinese_font()
    if font is not None:
        matplotlib.rcParams["font.sans-serif"] = [font] + matplotlib.rcParams.get("font.sans-serif", [])
        matplotlib.rcParams["axes.unicode_minus"] = False
    return font
```

- [ ] **Step 3: Commit**

```bash
git add src/reports/fonts.py tests/test_dashboard.py
git commit -m "feat: 中文字体探测注册模块 fonts.py"
```

---

## Task 2: dashboard 模块骨架 + 区块降级占位

**Files:**
- Create: `src/reports/dashboard.py`
- Test: `tests/test_dashboard.py`（TestSectionMissingData，雏形已写）

- [ ] **Step 1: 运行降级测试，确认当前失败**

Run: `py -3.14 -B -m unittest tests.test_dashboard.TestSectionMissingData -v`
Expected: FAIL，`AttributeError: module 'src.reports.dashboard' has no attribute ...` 或 `ModuleNotFoundError`。

- [ ] **Step 2: 写 dashboard.py 骨架与三个区块降级占位函数**

写入 `src/reports/dashboard.py`：

```python
"""可转债策略可视化仪表盘：一条命令生成自包含 Plotly 单页 HTML。

用法（仓库根）：
    py -3.14 -B -m src.reports.dashboard
产出 reports/dashboard_<日期>.html，双击用浏览器打开。

设计见 docs/superpowers/specs/2026-06-24-strategy-dashboard-design.md。
任一数据源缺失只降级该区块为"暂无数据"占位，不让整页崩。
"""
from __future__ import annotations

import datetime as dt

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from src.config import REPORTS_DIR, ensure_dirs

_PLACEHOLDER = '<div class="placeholder">暂无数据：{reason}</div>'


def _placeholder(reason: str) -> str:
    return _PLACEHOLDER.format(reason=reason)


def _backtest_section_html(backtest: dict | None) -> str:
    if not backtest:
        return _placeholder("回测数据不可用（引擎未跑通或面板缺失）")
    return ""  # Task 4 填充


def _optimization_section_html(optimization: dict | None) -> str:
    if not optimization:
        return _placeholder("优化对比数据不可用（reports 下无 *_optimizations_*.json）")
    return ""  # Task 5 填充


def _paper_section_html(paper: dict | None) -> str:
    if not paper:
        return _placeholder("模拟盘数据不可用（data/paper 下无信号产物）")
    return ""  # Task 6 填充
```

- [ ] **Step 3: 运行降级测试，确认通过**

Run: `py -3.14 -B -m unittest tests.test_dashboard.TestSectionMissingData -v`
Expected: 3 个测试 PASS。

- [ ] **Step 4: Commit**

```bash
git add src/reports/dashboard.py
git commit -m "feat: dashboard 骨架与区块降级占位"
```

---

## Task 3: HTML 组装器 assemble_html

**Files:**
- Modify: `src/reports/dashboard.py`
- Test: `tests/test_dashboard.py`（TestAssembleHtml，雏形已写）

- [ ] **Step 1: 运行组装测试，确认失败**

Run: `py -3.14 -B -m unittest tests.test_dashboard.TestAssembleHtml -v`
Expected: FAIL，`AttributeError: ... has no attribute 'assemble_html'`。

- [ ] **Step 2: 在 dashboard.py 末尾追加 assemble_html**

```python
_PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>可转债策略仪表盘</title>
<style>
 body {{ font-family: "Microsoft YaHei", SimHei, sans-serif; margin: 24px; background:#fafafa; }}
 h1 {{ font-size: 22px; }}
 h2 {{ font-size: 17px; border-left: 4px solid #2563eb; padding-left: 8px; margin-top: 28px; }}
 .meta {{ color:#666; font-size: 13px; margin-bottom: 16px; }}
 .placeholder {{ color:#999; padding: 24px; background:#f0f0f0; border-radius:6px; }}
</style>
</head>
<body>
<h1>可转债策略仪表盘</h1>
<div class="meta">数据截至 {data_date} ｜ 生成于 {today}</div>
<h2>回测：净值与风险收益</h2>
{backtest}
<h2>策略对比</h2>
{optimization}
<h2>模拟盘：持仓 / 换手 / 滑点</h2>
{paper}
</body>
</html>"""


def assemble_html(backtest: dict | None, optimization: dict | None,
                  paper: dict | None, data_date: str) -> str:
    today = dt.date.today().isoformat()
    return _PAGE_TEMPLATE.format(
        data_date=data_date,
        today=today,
        backtest=_backtest_section_html(backtest),
        optimization=_optimization_section_html(optimization),
        paper=_paper_section_html(paper),
    )
```

- [ ] **Step 3: 运行组装测试，确认通过**

Run: `py -3.14 -B -m unittest tests.test_dashboard.TestAssembleHtml -v`
Expected: 2 个测试 PASS（含中文区块标题、数据日期、`<html>`）。

- [ ] **Step 4: Commit**

```bash
git add src/reports/dashboard.py
git commit -m "feat: assemble_html 单页模板组装"
```

---

## Task 4: 回测采集 + 净值/回撤/分年 Plotly 图

**Files:**
- Modify: `src/reports/dashboard.py`
- Test: `tests/test_dashboard.py`（TestNavFigure 雏形已写 + 新增 collect 测试）

- [ ] **Step 1: 在 tests/test_dashboard.py 的 TestNavFigure 后补一个采集结构测试**

```python
class TestCollectBacktest(unittest.TestCase):
    def test_collect_backtest_shape(self):
        # 真跑一次主策略；若面板缺失应返回 None 而非抛错
        result = dashboard.collect_backtest()
        if result is not None:
            self.assertIn("nav", result)
            self.assertIn("metrics", result)
            self.assertIsInstance(result["nav"], pd.Series)
            self.assertGreater(len(result["nav"]), 0)
```

- [ ] **Step 2: 运行净值图测试，确认失败**

Run: `py -3.14 -B -m unittest tests.test_dashboard.TestNavFigure -v`
Expected: FAIL，`has no attribute '_nav_figure'`。

- [ ] **Step 3: 在 dashboard.py 追加导入与回测采集/绘图**

在文件顶部 import 区追加：

```python
from src.backtest.benchmark import load_cbond_index
from src.backtest.loader import aligned_wides
from src.backtest.metrics import compute_metrics
from src.backtest.runner import run_cb_backtest
from src.strategy.filters import build_filter_masks, combine
from src.strategy.signals import make_score
```

追加采集函数（主策略 = 双低 + 到期过滤 + 缓冲带x2，与 generate_signals 口径一致）：

```python
def collect_backtest() -> dict | None:
    """实时跑主策略 baseline_buffer，返回净值/基准/指标。面板缺失返回 None。"""
    try:
        score, open_w, close_w = aligned_wides()
    except FileNotFoundError:
        return None
    raw = make_score("raw").reindex(index=score.index, columns=score.columns)
    eligible = combine(build_filter_masks(raw), ["maturity"])
    result = run_cb_backtest(raw, open_w, close_w, n_hold=20, freq="W",
                             cost_bps=10.0, eligible_wide=eligible, buffer_mult=2.0)
    bench = load_cbond_index()
    metrics = compute_metrics(result.nav, result.turnover, bench)
    bench_aligned = None
    if bench is not None:
        bench_aligned = bench.reindex(result.nav.index).ffill().dropna()
    return {"nav": result.nav, "benchmark": bench_aligned, "metrics": metrics}
```

追加三个 Plotly 图函数：

```python
def _nav_figure(nav: pd.Series, benchmark: pd.Series | None) -> go.Figure:
    fig = go.Figure()
    base = nav / nav.iloc[0]
    fig.add_trace(go.Scatter(x=base.index, y=base.values, name="双低主策略", mode="lines"))
    if benchmark is not None and len(benchmark):
        b = benchmark / benchmark.iloc[0]
        fig.add_trace(go.Scatter(x=b.index, y=b.values, name="中证转债指数", mode="lines"))
    fig.update_layout(title="净值曲线（起点=1.0）", xaxis_title="日期",
                      yaxis_title="净值", hovermode="x unified")
    return fig


def _drawdown_figure(nav: pd.Series) -> go.Figure:
    base = nav / nav.iloc[0]
    dd = (base / base.cummax() - 1.0) * 100
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dd.index, y=dd.values, name="回撤", fill="tozeroy",
                             line=dict(color="#dc2626")))
    fig.update_layout(title="回撤水位图", xaxis_title="日期", yaxis_title="回撤 %")
    return fig


def _year_figure(by_year_pct: dict) -> go.Figure:
    years = list(by_year_pct.keys())
    vals = [float(by_year_pct[y]) for y in years]
    fig = go.Figure(go.Bar(x=years, y=vals, marker_color="#2563eb"))
    fig.update_layout(title="分年收益", xaxis_title="年份", yaxis_title="收益 %")
    return fig
```

- [ ] **Step 4: 运行净值图测试，确认通过**

Run: `py -3.14 -B -m unittest tests.test_dashboard.TestNavFigure tests.test_dashboard.TestCollectBacktest -v`
Expected: PASS（`_nav_figure` 返回含 trace 的 Figure；`collect_backtest` 结构正确或 None）。

- [ ] **Step 5: 填充 `_backtest_section_html`，把三张图转 div**

把 Task 2 中 `_backtest_section_html` 的 `return ""` 替换为：

```python
    figs = [
        _nav_figure(backtest["nav"], backtest.get("benchmark")),
        _drawdown_figure(backtest["nav"]),
        _year_figure(backtest["metrics"].get("by_year_pct", {})),
    ]
    m = backtest["metrics"]
    cards = (f'<div class="meta">CAGR {m.get("cagr_pct")}% ｜ '
             f'最大回撤 {m.get("max_drawdown_pct")}% ｜ 夏普 {m.get("sharpe")} ｜ '
             f'年化换手 {m.get("annual_turnover_pct")}%</div>')
    divs = [pio.to_html(f, include_plotlyjs=False, full_html=False) for f in figs]
    return cards + "\n".join(divs)
```

- [ ] **Step 6: Commit**

```bash
git add src/reports/dashboard.py tests/test_dashboard.py
git commit -m "feat: 回测采集与净值/回撤/分年 Plotly 图"
```

---

## Task 5: 优化对比散点采集 + 绘图

**Files:**
- Modify: `src/reports/dashboard.py`
- Test: `tests/test_dashboard.py`

- [ ] **Step 1: 追加优化采集测试**

```python
class TestCollectOptimizations(unittest.TestCase):
    def test_returns_none_or_list(self):
        result = dashboard.collect_optimizations()
        self.assertTrue(result is None or isinstance(result, list))
```

- [ ] **Step 2: 运行，确认失败**

Run: `py -3.14 -B -m unittest tests.test_dashboard.TestCollectOptimizations -v`
Expected: FAIL，`has no attribute 'collect_optimizations'`。

- [ ] **Step 3: 追加采集与散点函数**

顶部 import 区追加：

```python
import glob
import json
import os
```

追加：

```python
def collect_optimizations() -> list | None:
    """读最新一份 drawdown_optimizations JSON，提取各变体的收益/回撤/夏普。无则 None。"""
    paths = sorted(glob.glob(str(REPORTS_DIR / "drawdown_optimizations_*.json")))
    if not paths:
        return None
    data = json.loads(open(paths[-1], encoding="utf-8").read())
    out = []
    for v in data.get("variants", []):
        m = v.get("cost_20", {}).get("full")
        if not m:
            continue
        out.append({"label": v.get("label", "?"),
                    "cagr": float(m["cagr_pct"]),
                    "mdd": abs(float(m["max_drawdown_pct"])),
                    "sharpe": float(m["sharpe"])})
    return out or None


def _scatter_figure(variants: list) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=[v["mdd"] for v in variants],
        y=[v["cagr"] for v in variants],
        mode="markers+text",
        text=[v["label"] for v in variants],
        textposition="top center",
        marker=dict(size=12, color=[v["sharpe"] for v in variants],
                    colorscale="Viridis", showscale=True, colorbar=dict(title="夏普")),
        hovertemplate="%{text}<br>回撤 %{x:.1f}%<br>CAGR %{y:.1f}%<extra></extra>",
    ))
    fig.update_layout(title="策略风险收益对比（20bp）",
                      xaxis_title="最大回撤 %（越低越好）",
                      yaxis_title="CAGR %（越高越好）")
    return fig
```

把 `_optimization_section_html` 的 `return ""` 替换为：

```python
    return pio.to_html(_scatter_figure(optimization), include_plotlyjs=False, full_html=False)
```

- [ ] **Step 4: 运行，确认通过**

Run: `py -3.14 -B -m unittest tests.test_dashboard.TestCollectOptimizations -v`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add src/reports/dashboard.py tests/test_dashboard.py
git commit -m "feat: 策略风险收益对比散点"
```

---

## Task 6: 模拟盘采集 + 持仓/候选绘图

**Files:**
- Modify: `src/reports/dashboard.py`
- Test: `tests/test_dashboard.py`

- [ ] **Step 1: 追加模拟盘采集测试**

```python
class TestCollectPaper(unittest.TestCase):
    def test_returns_dict(self):
        result = dashboard.collect_paper()
        self.assertIsInstance(result, dict)  # 无数据时返回空 dict，不抛错
```

- [ ] **Step 2: 运行，确认失败**

Run: `py -3.14 -B -m unittest tests.test_dashboard.TestCollectPaper -v`
Expected: FAIL，`has no attribute 'collect_paper'`。

- [ ] **Step 3: 追加采集与绘图**

顶部 import 区追加：

```python
from src.config import DATA_DIR
```

追加（读最新信号日两套策略的 orders.csv 持仓权重）：

```python
_PAPER_STRATEGIES = ["baseline_buffer", "layered_vol18_floor70"]


def collect_paper() -> dict:
    """读最新信号日各策略的持仓权重。无产物返回空 dict。"""
    paper_dir = DATA_DIR / "paper"
    if not paper_dir.exists():
        return {}
    day_dirs = sorted(d for d in glob.glob(str(paper_dir / "2*")) if os.path.isdir(d))
    if not day_dirs:
        return {}
    latest = day_dirs[-1]
    signal_date = os.path.basename(latest)
    out: dict = {"signal_date": signal_date, "holdings": {}}
    for strat in _PAPER_STRATEGIES:
        orders = os.path.join(latest, strat, "orders.csv")
        if not os.path.exists(orders):
            continue
        df = pd.read_csv(orders, dtype={"bond_code": str})
        held = df[pd.to_numeric(df["target_weight"], errors="coerce") > 0].copy()
        if len(held):
            held = held.sort_values("target_weight", ascending=False)
            out["holdings"][strat] = held[["bond_code", "bond_name", "target_weight"]]
    return out if out["holdings"] else {}


def _holdings_figure(strat: str, held: pd.DataFrame) -> go.Figure:
    labels = held["bond_code"].astype(str) + " " + held["bond_name"].fillna("").astype(str)
    fig = go.Figure(go.Bar(
        x=labels, y=pd.to_numeric(held["target_weight"], errors="coerce") * 100,
        marker_color="#16a34a",
        hovertemplate="%{x}<br>权重 %{y:.2f}%<extra></extra>"))
    fig.update_layout(title=f"{strat} 持仓权重", xaxis_title="转债", yaxis_title="权重 %")
    return fig
```

把 `_paper_section_html` 的 `return ""` 替换为：

```python
    parts = [f'<div class="meta">最新信号日：{paper.get("signal_date", "?")}</div>']
    for strat, held in paper.get("holdings", {}).items():
        parts.append(pio.to_html(_holdings_figure(strat, held),
                                 include_plotlyjs=False, full_html=False))
    return "\n".join(parts)
```

- [ ] **Step 4: 运行，确认通过**

Run: `py -3.14 -B -m unittest tests.test_dashboard.TestCollectPaper -v`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add src/reports/dashboard.py tests/test_dashboard.py
git commit -m "feat: 模拟盘持仓采集与绘图"
```

---

## Task 7: run() 入口 + Plotly JS 内嵌 + CLI

**Files:**
- Modify: `src/reports/dashboard.py`
- Test: 手动端到端

- [ ] **Step 1: 追加 run() 主入口（注意 plotly.js 只内嵌一次）**

```python
def run() -> str:
    """生成仪表盘 HTML，返回文件路径。"""
    ensure_dirs()
    backtest = collect_backtest()
    optimization = collect_optimizations()
    paper = collect_paper()
    data_date = "未知"
    if backtest and len(backtest["nav"]):
        data_date = str(backtest["nav"].index.max().date())
    body = assemble_html(backtest, optimization, paper, data_date)
    # 把 plotly.js 内嵌一次到 <head>，使整页离线自包含
    js = pio.to_html(go.Figure(), include_plotlyjs=True, full_html=False)
    script = js[js.find("<script"):js.find("</script>") + len("</script>")]
    body = body.replace("</head>", script + "</head>", 1)
    today = dt.date.today().isoformat()
    path = REPORTS_DIR / f"dashboard_{today}.html"
    path.write_text(body, encoding="utf-8")
    print(f"[dashboard] 已生成：{path}")
    return str(path)


if __name__ == "__main__":
    run()
```

- [ ] **Step 2: 端到端运行**

Run: `py -3.14 -B -m src.reports.dashboard`
Expected: 打印 `[dashboard] 已生成：...reports/dashboard_2026-06-24.html`，无异常。

- [ ] **Step 3: 校验产物自包含且含中文**

Run: `py -3.14 -B -c "html=open('reports/dashboard_2026-06-24.html',encoding='utf-8').read(); print('净值' in html, '模拟盘' in html, 'Plotly' in html, len(html))"`
Expected: `True True True <大数字>`（含中文区块、内嵌 Plotly、文件非空）。

- [ ] **Step 4: 全套单测回归**

Run: `py -3.14 -B -m unittest discover -s tests -v`
Expected: 原有 26 个 + 本计划新增测试全 PASS。

- [ ] **Step 5: Commit**

```bash
git add src/reports/dashboard.py
git commit -m "feat: dashboard run 入口与 Plotly JS 内嵌"
```

---

## Task 8: build_charts 中文化（消除 S1/E1 妥协根源）

**Files:**
- Modify: `src/reports/build_charts.py`

- [ ] **Step 1: 在 build_charts.py 顶部 import 后调用字体注册**

在 `import matplotlib.pyplot as plt` 之后、`run()` 之前追加：

```python
from src.reports.fonts import setup_chinese_font  # noqa: E402

setup_chinese_font()
```

- [ ] **Step 2: 把英文图标题改中文（最小改动，仅 set_title/坐标轴）**

逐个替换（保持其余逻辑不变）：
- `"Priority Optimization: Return vs Drawdown (20bp)"` → `"第二层优化：收益 vs 回撤（20bp）"`
- `"Drawdown Optimization: Return vs Drawdown (20bp)"` → `"回撤优化：收益 vs 回撤（20bp）"`
- `"Execution Cost Impact"` → `"执行成本冲击"`
- `"Max drawdown, abs % (lower is better)"` → `"最大回撤 %（越低越好）"`
- `"CAGR % (higher is better)"` → `"CAGR %（越高越好）"`
- `cbar.set_label("Sharpe")` → `cbar.set_label("夏普")`

- [ ] **Step 3: 运行 build_charts 确认不崩**

Run: `py -3.14 -B -m src.reports.build_charts`
Expected: 打印各图路径，无字体警告导致的崩溃（缺 JSON 时跳过对应图属正常）。

- [ ] **Step 4: Commit**

```bash
git add src/reports/build_charts.py
git commit -m "feat: build_charts 注册中文字体并中文化标题"
```

---

## Self-Review

**Spec coverage（逐条对照设计文档）：**
- Plotly 单 HTML 自包含 → Task 7 内嵌 plotly.js ✓
- 净值/回撤水位/风险收益/分年 → Task 4（净值/回撤/分年）+ Task 5（风险收益散点）✓
- 模拟盘持仓 → Task 6 ✓
- 净值实时调引擎门面 → Task 4 `collect_backtest` 调 `run_cb_backtest` ✓
- 优化/稳健性读 JSON 缓存 → Task 5 读 `drawdown_optimizations_*.json` ✓
- 模拟盘读 data/paper csv → Task 6 ✓
- 全中文标签 → 各图 update_layout 中文 + Task 8 ✓
- fonts.py 服务旧脚本 → Task 1 + Task 8 ✓
- 数据缺失"暂无数据"占位不崩 → Task 2 三个降级函数 ✓
- 一条命令 → Task 7 CLI ✓
- 测试（字体回退/缺失降级/HTML 结构/净值） → Task 1/2/3/4 ✓

**已知缩减（YAGNI，与 spec 边界一致）：** 模拟盘换手/滑点趋势图（spec ⑥⑦）本计划只实现持仓权重图（⑤）。换手/滑点依赖连续多日 trades.csv，当前模拟盘信号日单一、无真实成交记录，画出来是空图。**待真实成交日志积累后另起一个小任务补 ⑥⑦**，此处 log 说明而非静默砍。回撤水位图（②）已纳入 Task 4。

**Placeholder scan：** 无 TBD/TODO；每个代码步骤含完整可运行代码。

**Type consistency：** `collect_backtest` 返回 `{nav, benchmark, metrics}` 在 Task 4 定义、Task 7 消费一致；`collect_paper` 返回 `{signal_date, holdings}` 在 Task 6 定义、`_paper_section_html` 消费一致；`_scatter_figure` 入参 `{label,cagr,mdd,sharpe}` 在 Task 5 自洽。

---

## 备注：模拟盘换手/滑点（spec ⑥⑦）后续补充

当前 `data/paper` 只有单信号日产物、无连续 trades.csv，换手/滑点趋势图数据为空。
积累 2~4 周真实纸面成交后，新增 `collect_paper` 读 `weekly_report` 产物与 `trades.csv`，
补 `_turnover_figure`/`_slippage_figure` 两图。本轮先 log 占位，不画空图。

"""仪表盘可测核心的单元测试：字体回退、数据缺失降级、HTML 组装。

绘图本身（Plotly figure 的视觉）不在单测覆盖范围；这里锁定的是"数据缺失不崩"
"HTML 含预期区块""字体探测失败能回退"这些可断言的契约。
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from src.reports import dashboard, fonts


class TestFonts(unittest.TestCase):
    def test_find_returns_name_or_none(self):
        # 不假设具体字体（不同机器不同），只要求返回 str 或 None，绝不抛错
        result = fonts.find_chinese_font()
        self.assertTrue(result is None or isinstance(result, str))

    def test_setup_does_not_raise(self):
        # 注册字体不应抛错，返回选中字体名或 None
        result = fonts.setup_chinese_font()
        self.assertTrue(result is None or isinstance(result, str))


class TestSectionMissingData(unittest.TestCase):
    """每个区块在数据缺失时应返回占位 HTML，而不是抛错。"""

    def test_backtest_section_handles_none(self):
        html = dashboard._backtest_section_html(None)
        self.assertIn("暂无数据", html)

    def test_paper_section_handles_empty(self):
        html = dashboard._paper_section_html({})
        self.assertIn("暂无数据", html)

    def test_optimization_section_handles_none(self):
        html = dashboard._optimization_section_html(None)
        self.assertIn("暂无数据", html)


class TestAssembleHtml(unittest.TestCase):
    def test_assemble_contains_expected_blocks(self):
        # 即使三类数据全空，也要生成结构完整、含中文区块标题的 HTML
        html = dashboard.assemble_html(
            backtest=None, optimization=None, paper={}, data_date="2026-06-24"
        )
        self.assertIn("可转债策略", html)
        self.assertIn("净值", html)
        self.assertIn("模拟盘", html)
        self.assertIn("2026-06-24", html)
        # 自包含：内嵌 plotly.js，不依赖外网
        self.assertIn("<html", html.lower())

    def test_assemble_is_string(self):
        html = dashboard.assemble_html(
            backtest=None, optimization=None, paper={}, data_date="2026-06-24"
        )
        self.assertIsInstance(html, str)
        self.assertGreater(len(html), 0)


class TestFreshnessLine(unittest.TestCase):
    """头部数据健康行：项目多次事故都是"数据静默变旧变稀"，仪表盘第一行要能看出来。"""

    def test_renders_counts_and_signal_dates(self):
        line = dashboard._freshness_line({
            "panel_end": "2026-07-03", "n_bonds_last_day": 306,
            "premium_covered": 306, "signal_dates": {"baseline_buffer": "2026-07-03",
                                                     "rp_three": "2026-07-03"},
        })
        self.assertIn("306", line)
        self.assertIn("2026-07-03", line)

    def test_none_degrades_to_empty(self):
        self.assertEqual(dashboard._freshness_line(None), "")

    def test_assemble_includes_freshness_when_given(self):
        html = dashboard.assemble_html(backtest=None, optimization=None, paper={},
                                       data_date="2026-07-03",
                                       freshness="横截面 306 只券")
        self.assertIn("横截面 306 只券", html)
        # 不传也不能崩
        html2 = dashboard.assemble_html(backtest=None, optimization=None, paper={},
                                        data_date="2026-07-03")
        self.assertIsInstance(html2, str)


class TestYearFigureWithRp(unittest.TestCase):
    def test_second_series_adds_grouped_trace(self):
        fig = dashboard._year_figure({2024: 5.0, 2025: 8.0},
                                     rp_by_year={2024: 6.0, 2025: 9.0})
        self.assertEqual(len(fig.data), 2)

    def test_single_series_keeps_one_trace(self):
        fig = dashboard._year_figure({2024: 5.0, 2025: 8.0})
        self.assertEqual(len(fig.data), 1)


class TestNavFigure(unittest.TestCase):
    def test_nav_figure_from_series(self):
        # 给一段净值序列，应能产出一个 plotly Figure（有 data trace）
        idx = pd.date_range("2024-01-01", periods=10, freq="D")
        nav = pd.Series(range(100, 110), index=idx, dtype=float)
        fig = dashboard._nav_figure(nav, benchmark=None)
        self.assertEqual(len(fig.data), 1)


class TestBacktestSectionScope(unittest.TestCase):
    def test_backtest_section_shows_scope_note_without_stoploss(self):
        idx = pd.date_range("2024-01-01", periods=4, freq="D")
        nav = pd.Series([1.0, 1.01, 1.02, 1.03], index=idx)
        metrics = {"cagr_pct": 10.0, "max_drawdown_pct": -2.0, "sharpe": 1.2,
                   "annual_turnover_pct": 100.0, "by_year_pct": {2024: 3.0}}
        html = dashboard._backtest_section_html({
            "nav": nav,
            "benchmark": None,
            "metrics": metrics,
        })
        self.assertNotIn("10%止损", html)
        self.assertIn("研究回测（非可执行账户）", html)
        self.assertIn("frozen-target", html)
        self.assertIn("whole-lot", html)
        self.assertIn("现金约束", html)
        self.assertIn("成交量容量约束", html)
        self.assertIn("余单重试", html)
        self.assertIn("历史强赎、回售、到期赎回事件时间线也未接入", html)
        self.assertIn("历史回测曲线只展示", html)
        self.assertIn("dl_dv_blend", html)

    def test_nav_figure_is_labeled_as_research_backtest(self):
        idx = pd.date_range("2024-01-01", periods=4, freq="D")
        nav = pd.Series([1.0, 1.01, 1.02, 1.03], index=idx)
        fig = dashboard._nav_figure(nav, benchmark=None)
        self.assertIn("研究回测", fig.layout.title.text)
        self.assertIn("研究回测", fig.data[0].name)


class TestOptimizationFreshness(unittest.TestCase):
    def test_collect_and_render_exposes_independent_cache_dates(self):
        payload = {
            "variants": [{
                "label": "测试变体",
                "cost_20": {"full": {
                    "cagr_pct": 12.3,
                    "max_drawdown_pct": -8.4,
                    "sharpe": 1.1,
                    "end": "2026-07-03",
                }},
            }],
        }
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "drawdown_optimizations_2026-07-05.json"
            cache.write_text(json.dumps(payload), encoding="utf-8")
            with patch.object(dashboard, "REPORTS_DIR", Path(tmp)):
                optimization = dashboard.collect_optimizations()

        self.assertIsNotNone(optimization)
        self.assertEqual(optimization[0]["cache_source_date"], "2026-07-05")
        html = dashboard._optimization_section_html(optimization)
        self.assertIn("drawdown_optimizations_2026-07-05.json", html)
        self.assertIn("缓存源日期 2026-07-05", html)
        self.assertIn("缓存内研究回测数据截至 2026-07-03", html)
        self.assertIn("不沿用页首", html)

    def test_legacy_variant_list_gets_unknown_date_warning(self):
        html = dashboard._optimization_section_html([{
            "label": "旧调用方", "cagr": 10.0, "mdd": 8.0, "sharpe": 1.0,
        }])
        self.assertIn("缓存源日期未知", html)
        self.assertIn("不沿用页首", html)


class TestRedemptionAlerts(unittest.TestCase):
    def test_alert_table_contains_official_link(self):
        alerts = pd.DataFrame([{
            "strategy": "baseline_buffer", "bond_code": "113632", "bond_name": "鹤21转债",
            "redeem_status": "已公告强赎", "shares": 40, "last_trade_date": "2026-07-21",
            "announcement_title": "提前赎回公告",
            "announcement_url": "https://example.test/cninfo",
        }])
        html = dashboard._paper_section_html({
            "signal_date": "2026-07-10", "redemption_alerts": alerts,
        })
        self.assertIn("强赎风控", html)
        self.assertIn("https://example.test/cninfo", html)

    def test_risky_holding_is_red(self):
        held = pd.DataFrame([{
            "bond_code": "113632", "bond_name": "鹤21转债", "current_weight": 0.05,
            "shares": 40, "redeem_status": "已公告强赎", "last_trade_date": "2026-07-21",
            "redemption_action": "EXIT_BLOCK_BUY",
        }])
        fig = dashboard._actual_holdings_figure("baseline_buffer", held)
        self.assertEqual(fig.data[0].marker.color[0], "#dc2626")

class TestEmbedPlotlyjs(unittest.TestCase):
    """锁住"plotly.js 库本体必须完整嵌入"契约（2026-06-24 白屏 bug 回归防护）。

    旧实现用 js.find("<script") 字符串切片抽库，只截到第一段约 170KB，
    截不全约 3.5MB 的库本体，浏览器里 Plotly 未定义直接白屏。这里断言库本体特征
    都在，不是只匹配到调用文本 Plotly.newPlot（那是当时假阳性的来源）。
    """

    def test_library_body_fully_embedded(self):
        body = "<html><head></head><body></body></html>"
        out = dashboard.embed_plotlyjs(body)
        # 1. 体量：完整库本体 > 1MB，切片版只有约 170KB
        self.assertGreater(len(out), 1_000_000)
        # 2. 库本体独有的内部标识，调用文本里不会出现
        self.assertIn("Plotly.register", out)
        self.assertIn("plotly.js v", out)
        # 3. 确实注入到 <head> 内（在 </head> 之前）
        self.assertIn("</head>", out)
        self.assertLess(out.index("Plotly.register"), out.index("</head>"))


if __name__ == "__main__":
    unittest.main()

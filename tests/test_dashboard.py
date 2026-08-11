"""仪表盘可测核心的单元测试：字体回退、数据缺失降级、HTML 组装。

绘图本身（Plotly figure 的视觉）不在单测覆盖范围；这里锁定的是"数据缺失不崩"
"HTML 含预期区块""字体探测失败能回退"这些可断言的契约。
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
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
        self.assertIn("终值/退市现金证据闸门", html)

    def test_paper_section_handles_empty(self):
        html = dashboard._paper_section_html({})
        self.assertIn("暂无数据", html)

    def test_optimization_section_handles_none(self):
        html = dashboard._optimization_section_html(None)
        self.assertIn("暂无数据", html)

    def test_strategy_terminal_failure_is_disclosed_not_silently_dropped(self):
        idx = pd.date_range("2024-01-01", periods=3, freq="D")
        section = dashboard._backtest_section_html({
            "nav": pd.Series([1.0, 1.01, 1.02], index=idx),
            "benchmark": None,
            "metrics": {
                "cagr_pct": 1.0,
                "max_drawdown_pct": -1.0,
                "sharpe": 0.5,
                "annual_turnover_pct": 10.0,
                "by_year_pct": {},
            },
            "rp_three_error": "严格终值证据尚未覆盖2只历史持仓券",
        })

        self.assertIn("三腿固定逆波动率组合历史曲线暂不可用", section)
        self.assertIn("尚未覆盖2只", section)
        self.assertNotIn("三条曲线统一", section)

    def test_terminal_failure_summary_counts_unique_bonds(self):
        reason = dashboard._strategy_backtest_error(RuntimeError(
            "终值证据闸门未通过，拒绝输出历史净值："
            "110001:long_missing, 110001:formal_exit, 110002:long_missing"
        ))

        self.assertIn("2只历史持仓券", reason)
        self.assertIn("110001、110002", reason)


class TestAssembleHtml(unittest.TestCase):
    def test_assemble_contains_expected_blocks(self):
        # 即使三类数据全空，也要生成结构完整、含中文区块标题的 HTML
        html = dashboard.assemble_html(
            backtest=None, optimization=None, paper={}, data_date="2026-06-24"
        )
        self.assertIn("可转债策略", html)
        self.assertIn("净值", html)
        self.assertIn("单券追踪止损实验", html)
        self.assertIn("模拟盘", html)
        self.assertIn("2026-06-24", html)
        self.assertNotIn("策略风险收益对比", html)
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
        self.assertIn("溢价率覆盖", line)
        self.assertIn("双低主策略", line)
        self.assertIn("三腿固定逆波动率组合", line)
        self.assertNotIn("baseline_buffer", line)
        self.assertNotIn("rp_three", line)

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


class TestBacktestSharedEligibility(unittest.TestCase):
    def test_all_three_curves_receive_the_same_main_strategy_mask(self):
        idx = pd.date_range("2024-01-01", periods=3, freq="D")
        score = pd.DataFrame({"110001": [100.0, 99.0, 98.0]}, index=idx)
        eligible = pd.DataFrame({"110001": [True, False, True]}, index=idx)
        result = SimpleNamespace(
            nav=pd.Series([1.0, 1.01, 1.02], index=idx),
            turnover=pd.Series([0.0, 0.1, 0.0], index=idx),
        )
        corporate_actions = pd.DataFrame()
        account_recovery = pd.DataFrame()
        last_trade_dates = {"110001": pd.Timestamp("2024-01-03")}
        with (
            patch("src.backtest.loader.aligned_wides", return_value=(score, score, score)),
            patch("src.strategy.signals.make_score", return_value=score),
            patch("src.strategy.filters.main_strategy_eligible", return_value=eligible),
            patch("src.backtest.runner.run_cb_backtest", return_value=result) as run_bt,
            patch("src.backtest.benchmark.load_cbond_index", return_value=None),
            patch("src.backtest.metrics.compute_metrics", return_value={}),
            patch.object(
                dashboard, "_load_complete_corporate_actions",
                return_value=corporate_actions,
            ),
            patch.object(
                dashboard, "_load_verified_last_trade_dates",
                return_value=last_trade_dates,
            ),
            patch.object(
                dashboard, "_load_account_dependent_recovery",
                return_value=account_recovery,
            ),
            patch.object(dashboard, "_collect_rp_three", return_value=None) as collect_rp,
            patch.object(dashboard, "_collect_dl_dv_blend", return_value=None) as collect_dldv,
            patch.object(
                dashboard, "_collect_stoploss_comparison", return_value=None,
            ) as collect_stoploss,
        ):
            dashboard.collect_backtest()

        self.assertIs(collect_rp.call_args.args[3], eligible)
        self.assertIs(collect_dldv.call_args.args[3], eligible)
        self.assertIs(collect_rp.call_args.args[4], corporate_actions)
        self.assertIs(collect_dldv.call_args.args[4], corporate_actions)
        self.assertIs(collect_rp.call_args.args[5], last_trade_dates)
        self.assertIs(collect_dldv.call_args.args[5], last_trade_dates)
        self.assertIs(collect_rp.call_args.args[6], account_recovery)
        self.assertIs(collect_dldv.call_args.args[6], account_recovery)
        self.assertIs(collect_stoploss.call_args.args[5], corporate_actions)
        self.assertIs(collect_stoploss.call_args.args[6], last_trade_dates)
        self.assertIs(collect_stoploss.call_args.args[7], account_recovery)
        main_kwargs = run_bt.call_args.kwargs
        self.assertTrue(main_kwargs["freeze_targets"])
        self.assertTrue(callable(main_kwargs["target_weight_builder"]))
        self.assertEqual(main_kwargs["terminal_evidence_mode"], "strict")
        self.assertIs(main_kwargs["corporate_actions"], corporate_actions)
        self.assertIs(
            main_kwargs["account_dependent_recovery"], account_recovery
        )
        self.assertEqual(main_kwargs["terminal_account_capital_cny"], 100_000)
        self.assertIs(main_kwargs["last_trade_date"], last_trade_dates)


class TestBacktestEvidenceLoaders(unittest.TestCase):
    def test_last_trade_loader_keeps_only_officially_verified_dates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "redemption" / "redemption_guard_latest.csv"
            path.parent.mkdir(parents=True)
            pd.DataFrame([
                {
                    "bond_code": "110001",
                    "last_trade_date": "2024-01-09",
                    "verification_state": "OFFICIAL",
                },
                {
                    "bond_code": "110002",
                    "last_trade_date": "2024-01-10",
                    "verification_state": "UNVERIFIED",
                },
            ]).to_csv(path, index=False)
            with patch.object(dashboard, "DATA_DIR", root):
                result = dashboard._load_verified_last_trade_dates()

        self.assertEqual(result, {"110001": pd.Timestamp("2024-01-09")})


class TestYearFigureWithRp(unittest.TestCase):
    def test_second_series_adds_grouped_trace(self):
        fig = dashboard._year_figure({2024: 5.0, 2025: 8.0},
                                     rp_by_year={2024: 6.0, 2025: 9.0})
        self.assertEqual(len(fig.data), 2)

    def test_single_series_keeps_one_trace(self):
        fig = dashboard._year_figure({2024: 5.0, 2025: 8.0})
        self.assertEqual(len(fig.data), 1)

    def test_dldv_adds_grouped_trace(self):
        fig = dashboard._year_figure(
            {2024: 5.0, 2025: 8.0},
            dldv_by_year={2024: 4.0, 2025: 7.0},
        )
        self.assertEqual(len(fig.data), 2)
        self.assertEqual(fig.data[1].name, "双低深度价值组合")


class TestNavFigure(unittest.TestCase):
    def test_nav_figure_from_series(self):
        # 给一段净值序列，应能产出一个 plotly Figure（有 data trace）
        idx = pd.date_range("2024-01-01", periods=10, freq="D")
        nav = pd.Series(range(100, 110), index=idx, dtype=float)
        fig = dashboard._nav_figure(nav, benchmark=None)
        self.assertEqual(len(fig.data), 1)

    def test_dldv_nav_adds_named_trace(self):
        idx = pd.date_range("2024-01-01", periods=10, freq="D")
        nav = pd.Series(range(100, 110), index=idx, dtype=float)
        dldv = pd.Series(range(100, 120, 2), index=idx, dtype=float)
        fig = dashboard._nav_figure(nav, benchmark=None, dldv_nav=dldv)
        self.assertEqual(len(fig.data), 2)
        self.assertEqual(fig.data[1].name, "双低深度价值组合")


class TestWeeklyPaperDisplay(unittest.TestCase):
    def test_daily_nav_is_sampled_to_one_point_per_week(self):
        idx = pd.bdate_range("2026-06-01", periods=10)
        nav = pd.Series(range(1, 11), index=idx, dtype=float)
        weekly = dashboard._weekly_display_series(nav)
        self.assertEqual(list(weekly.index), [pd.Timestamp("2026-06-05"),
                                              pd.Timestamp("2026-06-12")])
        self.assertEqual(list(weekly.values), [5.0, 10.0])

    def test_paper_figures_and_section_name_the_weekly_scope(self):
        idx = pd.bdate_range("2026-06-01", periods=10)
        nav = pd.Series(range(1, 11), index=idx, dtype=float)
        actual = dashboard._actual_paper_nav_figure({"baseline_buffer": nav})
        self.assertEqual(len(actual.data[0].x), 2)
        self.assertIn("周度", actual.layout.title.text)
        html = dashboard._paper_section_html({
            "signal_date": "2026-06-12",
            "actual_nav": {"baseline_buffer": nav},
        })
        self.assertIn("底层每日盯市记账", html)
        self.assertIn("只按周度展示", html)
        self.assertNotIn("旧目标权重周度净值", html)

    def test_pre_migration_reconstruction_is_chained_to_actual_ledger(self):
        reconstructed_idx = pd.to_datetime([
            "2026-06-15", "2026-06-18", "2026-06-26", "2026-07-03", "2026-07-09",
        ])
        actual_idx = pd.to_datetime(["2026-07-09", "2026-07-10", "2026-07-15"])
        reconstructed = pd.Series([1.0, 1.01, 1.02, 1.03, 1.04], index=reconstructed_idx)
        actual = pd.Series([100000.0, 101000.0, 102000.0], index=actual_idx)
        combined, sources, migration = dashboard._stitched_weekly_nav(actual, reconstructed)
        self.assertEqual(combined.index.min(), pd.Timestamp("2026-06-18"))
        self.assertAlmostEqual(combined.iloc[0], 1.0)
        self.assertAlmostEqual(
            combined.loc[pd.Timestamp("2026-07-15")], (1.04 / 1.01) * 1.02,
        )
        self.assertEqual(migration, pd.Timestamp("2026-07-09"))
        self.assertIn("迁移前规则重建", sources)
        self.assertIn("迁移后实际账本", sources)
        self.assertFalse(combined.index.to_period("W").duplicated().any())

    def test_paper_section_discloses_reconstruction_and_removes_legacy_chart(self):
        idx = pd.to_datetime(["2026-06-18", "2026-06-26", "2026-07-03"])
        html = dashboard._paper_section_html({
            "signal_date": "2026-07-10",
            "reconstructed_nav": {"baseline_buffer": pd.Series([1.0, 1.01, 1.02], index=idx)},
        })
        self.assertIn("6月15日至7月8日", html)
        self.assertIn("不是历史券商成交回报", html)
        self.assertNotIn("旧目标权重周度净值", html)


class TestStoplossComparison(unittest.TestCase):
    @staticmethod
    def _comparison():
        idx = pd.date_range("2024-01-01", periods=4, freq="D")
        metrics = {"cagr_pct": 10.0, "max_drawdown_pct": -5.0,
                   "sharpe": 1.0, "annual_turnover_pct": 800.0}
        return {"variants": [
            {"key": "baseline", "label": "主策略（同口径无止损）", "stop_loss_pct": None,
             "nav": pd.Series([1.0, 1.01, 1.02, 1.03], index=idx), "metrics": metrics,
             "stop_triggers": 0, "stop_executions": 0},
            {"key": "stop_8", "label": "8%追踪止损", "stop_loss_pct": 0.08,
             "nav": pd.Series([1.0, 1.0, 1.01, 1.02], index=idx), "metrics": metrics,
             "stop_triggers": 8, "stop_executions": 7},
            {"key": "stop_10", "label": "10%追踪止损", "stop_loss_pct": 0.10,
             "nav": pd.Series([1.0, 1.0, 1.02, 1.01], index=idx), "metrics": metrics,
             "stop_triggers": 5, "stop_executions": 4},
            {"key": "stop_15", "label": "15%追踪止损", "stop_loss_pct": 0.15,
             "nav": pd.Series([1.0, 1.01, 1.01, 1.02], index=idx), "metrics": metrics,
             "stop_triggers": 2, "stop_executions": 2},
        ]}

    def test_figure_contains_baseline_and_all_three_stop_levels(self):
        fig = dashboard._stoploss_nav_figure(self._comparison())
        self.assertEqual(len(fig.data), 4)
        self.assertEqual(
            [trace.name for trace in fig.data],
            ["主策略（同口径无止损）", "8%追踪止损", "10%追踪止损", "15%追踪止损"],
        )

    def test_section_is_separate_and_marks_variants_as_research_only(self):
        html = dashboard._stoploss_section_html(self._comparison())
        self.assertIn("主策略（同口径无止损）", html)
        self.assertIn("8%追踪止损", html)
        self.assertIn("10%追踪止损", html)
        self.assertIn("15%追踪止损", html)
        self.assertIn("未纳入当前主策略或纸面账户", html)
        self.assertIn("高水位以买入日开盘价初始化", html)
        self.assertIn("可能与上方沿用历史简化执行口径", html)

    def test_collector_runs_four_variants_with_identical_execution_inputs(self):
        idx = pd.date_range("2024-01-01", periods=3, freq="D")
        wide = pd.DataFrame({"110001": [100.0, 99.0, 98.0]}, index=idx)
        eligible = pd.DataFrame(True, index=idx, columns=wide.columns)
        result = SimpleNamespace(
            nav=pd.Series([1.0, 1.01, 1.02], index=idx),
            turnover=pd.Series([0.0, 0.1, 0.0], index=idx),
            risk_log=[],
        )
        corporate_actions = pd.DataFrame()
        account_recovery = pd.DataFrame()
        last_trade_dates = {"110001": pd.Timestamp("2024-01-03")}
        with (
            patch("src.backtest.realistic.execution_wides",
                  return_value=(wide, wide, wide)),
            patch("src.backtest.runner.run_cb_backtest", return_value=result) as run_bt,
            patch("src.backtest.metrics.compute_metrics", return_value={}),
        ):
            comparison = dashboard._collect_stoploss_comparison(
                wide, wide, wide, eligible, benchmark=None,
                corporate_actions=corporate_actions,
                last_trade_dates=last_trade_dates,
                account_recovery=account_recovery,
            )

        self.assertIsNotNone(comparison)
        self.assertEqual(len(comparison["variants"]), 4)
        self.assertEqual(
            [call.kwargs["stop_loss_pct"] for call in run_bt.call_args_list],
            [None, 0.08, 0.10, 0.15],
        )
        self.assertTrue(all(call.kwargs["eligible_wide"] is eligible
                            for call in run_bt.call_args_list))
        self.assertTrue(all(call.kwargs["limit_up_wide"] is wide
                            for call in run_bt.call_args_list))
        self.assertTrue(all(call.kwargs["limit_down_wide"] is wide
                            for call in run_bt.call_args_list))
        self.assertTrue(all(call.kwargs["rules"] is not None
                            for call in run_bt.call_args_list))
        self.assertTrue(all(call.kwargs["freeze_targets"]
                            for call in run_bt.call_args_list))
        self.assertTrue(all(callable(call.kwargs["target_weight_builder"])
                            for call in run_bt.call_args_list))
        self.assertTrue(all(call.kwargs["terminal_evidence_mode"] == "strict"
                            for call in run_bt.call_args_list))
        self.assertTrue(all(call.kwargs["corporate_actions"] is corporate_actions
                            for call in run_bt.call_args_list))
        self.assertTrue(all(
            call.kwargs["account_dependent_recovery"] is account_recovery
            for call in run_bt.call_args_list
        ))
        self.assertTrue(all(
            call.kwargs["terminal_account_capital_cny"] == 100_000
            for call in run_bt.call_args_list
        ))
        self.assertTrue(all(call.kwargs["last_trade_date"] is last_trade_dates
                            for call in run_bt.call_args_list))


class TestBacktestSectionScope(unittest.TestCase):
    def test_backtest_section_discloses_conditional_cash_tier_policy(self):
        idx = pd.date_range("2024-01-01", periods=2, freq="D")
        nav = pd.Series([1.0, 1.01], index=idx)
        metrics = {
            "cagr_pct": 10.0,
            "max_drawdown_pct": -2.0,
            "sharpe": 1.2,
            "annual_turnover_pct": 100.0,
            "by_year_pct": {2024: 1.0},
        }
        rendered = dashboard._backtest_section_html({
            "nav": nav,
            "benchmark": None,
            "metrics": metrics,
            "terminal_account_recovery": [
                {"bond": "113578"}, {"bond": "128114"},
            ],
        })
        self.assertIn("10万元独立模拟债权人", rendered)
        self.assertIn("超过现金档时本页会停止生成", rendered)

    def test_backtest_section_uses_concise_boss_facing_scope(self):
        idx = pd.date_range("2024-01-01", periods=4, freq="D")
        nav = pd.Series([1.0, 1.01, 1.02, 1.03], index=idx)
        metrics = {"cagr_pct": 10.0, "max_drawdown_pct": -2.0, "sharpe": 1.2,
                   "annual_turnover_pct": 100.0, "by_year_pct": {2024: 3.0}}
        html = dashboard._backtest_section_html({
            "nav": nav,
            "benchmark": None,
            "metrics": metrics,
            "dl_dv_blend_nav": nav,
            "dl_dv_blend_metrics": metrics,
        })
        self.assertNotIn("10%止损", html)
        self.assertNotIn("研究回测（非可执行账户）", html)
        self.assertNotIn("frozen-target", html)
        self.assertNotIn("whole-lot", html)
        self.assertIn("现实执行结果见下方纸面账户", html)
        self.assertIn("双低深度价值组合", html)
        self.assertIn("双低占50%，深度价值占50%", html)
        self.assertIn("年化收益率", html)
        self.assertNotIn("dl_dv_blend", html)
        self.assertNotIn("Deep Value", html)
        self.assertNotIn("CAGR", html)
        self.assertNotIn("layered_vol18_floor70", html)

    def test_nav_figure_is_labeled_as_research_backtest(self):
        idx = pd.date_range("2024-01-01", periods=4, freq="D")
        nav = pd.Series([1.0, 1.01, 1.02, 1.03], index=idx)
        fig = dashboard._nav_figure(nav, benchmark=None)
        self.assertIn("研究回测", fig.layout.title.text)
        self.assertIn("研究回测", fig.data[0].name)


class TestDashboardStrategyScope(unittest.TestCase):
    def test_layered_is_filtered_from_every_paper_surface(self):
        idx = pd.date_range("2026-07-09", periods=2, freq="D")
        keep = "baseline_buffer"
        retired = "layered_vol18_floor70"
        holding = pd.DataFrame([{
            "bond_code": "110001", "bond_name": "测试转债", "target_weight": 0.05,
        }])
        actual_holding = pd.DataFrame([{
            "bond_code": "110001", "bond_name": "测试转债", "current_weight": 0.05,
            "shares": 10,
        }])
        paper = {
            "signal_date": "2026-07-10",
            "holdings": {keep: holding, retired: holding},
            "nav": {
                keep: pd.Series([1.0, 1.01], index=idx),
                retired: pd.Series([1.0, 0.99], index=idx),
            },
            "periods": {keep: [], retired: []},
            "reconstructed_nav": {
                keep: pd.Series([1.0, 1.01], index=idx),
                retired: pd.Series([1.0, 0.99], index=idx),
            },
            "actual_accounts": {
                keep: {"nav": 100000.0, "cash": 1000.0, "cash_pct": 1.0},
                retired: {"nav": 99000.0, "cash": 2000.0, "cash_pct": 2.0},
            },
            "actual_holdings": {keep: actual_holding, retired: actual_holding},
            "actual_nav": {
                keep: pd.Series([100000.0, 101000.0], index=idx),
                retired: pd.Series([100000.0, 99000.0], index=idx),
            },
            "actual_account_audit": {
                keep: {"status": "OK", "warnings": []},
                retired: {"status": "DEGRADED", "warnings": ["gap"]},
            },
            "actual_pending": pd.DataFrame([
                {"strategy": keep, "status": "PLANNED", "action": "BUY",
                 "bond_code": "110001", "order_id": "keep-1"},
                {"strategy": retired, "status": "PLANNED", "action": "SELL",
                 "bond_code": "110002", "order_id": "retired-1"},
            ]),
            "redemption_alerts": pd.DataFrame([
                {"strategy": keep, "bond_code": "110001"},
                {"strategy": retired, "bond_code": "110002"},
            ]),
        }

        filtered = dashboard._dashboard_paper_only(paper)
        for key in ("holdings", "nav", "periods", "reconstructed_nav", "actual_accounts",
                    "actual_holdings", "actual_nav", "actual_account_audit"):
            self.assertIn(keep, filtered[key])
            self.assertNotIn(retired, filtered[key])
        for key in ("actual_pending", "redemption_alerts"):
            self.assertEqual(set(filtered[key]["strategy"]), {keep})

        html = dashboard._paper_section_html(paper)
        self.assertIn("双低主策略", html)
        self.assertIn("买入", html)
        self.assertIn("常规调仓", html)
        self.assertNotIn(keep, html)
        self.assertNotIn("BUY", html)
        self.assertNotIn(retired, html)

    def test_degraded_account_is_warned_and_not_shown_as_valid_nav(self):
        idx = pd.to_datetime(["2026-07-31", "2026-08-04"])
        paper = {
            "signal_date": "2026-07-31",
            "actual_accounts": {},
            "actual_holdings": {
                "rp_three": pd.DataFrame([{
                    "bond_code": "110001", "bond_name": "测试转债",
                    "shares": 10, "current_weight": 0.01,
                }]),
            },
            "actual_nav": {},
            "reconstructed_nav": {},
            "periods": {},
            "actual_account_audit": {
                "rp_three": {
                    "status": "DEGRADED",
                    "warnings": ["cash residual 5590.80"],
                },
            },
        }

        rendered = dashboard._paper_section_html(paper)

        self.assertIn("账户账本失败关闭", rendered)
        self.assertIn("三腿固定逆波动率组合", rendered)
        self.assertIn("5590.80", rendered)
        self.assertIn("现金残差", rendered)
        self.assertNotIn("可执行纸面账户（真实张数/现金/费用）", rendered)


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

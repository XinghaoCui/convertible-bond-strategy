"""2026-07-05 全仓库逐行审查修复的回归测试。

每个测试锁定一条本轮确认并修复的缺陷契约，防止退回旧行为：
  - 引擎权重模式：显式权重不被"当日分数缺失"静默清仓
  - 口径 A 区间收益：留现金的策略不被归一化放大成满仓口径
  - review_daily 默认日期：跳过 data/paper 下的非日期目录（weekly）
  - 基准指数缓存：有新鲜度下限，不再一次写入永久冻结
  - value/adj 缓存：抓取失败不落盘污染缓存（历史券永久口径下会永久留洞）
  - topn_weights 护栏：稀疏日无论有无上期持仓都不进基线、不选券
  - 下修事件研究：自定义窗口越界不许负索引环绕取到未来价格
  - make_score：未知 kind 显式报错，不静默回退
  - 择时曝险：均线预热期中性满仓，不当成跌破均线
  - combine_weights：腿数与配比数不一致显式报错
  - risk_parity_coeffs：波动不可得时显式报错，不产出 NaN 配比
  - trade_metrics：部分减仓不清空持仓成本台账
  - save_daily：原子写，不留半截文件
"""
from __future__ import annotations

import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

WEEK = ["2024-01-01", "2024-01-02", "2024-01-08", "2024-01-09", "2024-01-15"]


def _frame(index, data):
    return pd.DataFrame(data, index=pd.to_datetime(index), dtype=float)


class EngineWeightModeScoreGapTest(unittest.TestCase):
    def test_explicit_weight_not_sold_when_score_missing(self):
        """权重模式下，持仓券当日分数缺失不构成卖出理由。

        旧实现把权重行 reindex 到"可交易且分数非 NaN"的候选上，分数缺失的券
        被静默从目标里剔除、按 0 权重卖出。而 topn_weights 的塌缩护栏日恰恰
        会给分数缺失的券保留权重（维持上期持仓），两者叠加=护栏被引擎击穿。
        权重模式只应受"可交易"约束，不应受分数约束。
        """
        from src.backtest.engine import run_backtest

        score = _frame(WEEK, {"A": [1, 1, 1, float("nan"), 1]})
        open_w = _frame(WEEK, {"A": [100] * 5})
        close_w = _frame(WEEK, {"A": [100, 100, 100, 100, 200]})
        nan = float("nan")
        # 01-02 建仓 A；01-09（第二个信号日）A 分数缺失但权重显式保留 1.0
        weights = _frame(WEEK, {"A": [nan, 1.0, nan, 1.0, nan]})
        r = run_backtest(score, open_w, close_w, n_hold=1, freq="W", cost_bps=0,
                         target_weight_wide=weights)
        # 被误卖则错过 100→200，nav=1.0；正确保留则 nav=2.0
        self.assertAlmostEqual(float(r.nav.iloc[-1]), 2.0)
        self.assertAlmostEqual(float(r.turnover.loc[pd.Timestamp("2024-01-15")]), 0.0)


class PeriodReturnCashAwareTest(unittest.TestCase):
    def test_cash_position_not_inflated(self):
        """口径 A：权重和 0.9（留 1 成现金）的组合，收益不能被归一化成满仓。"""
        from src.paper_trading.pnl import _period_return

        weights = {"A": 0.45, "B": 0.45}
        start_px = {"A": 100.0, "B": 100.0}
        end_px = {"A": 110.0, "B": 100.0}
        ret, skipped = _period_return(weights, start_px, end_px)
        self.assertAlmostEqual(ret, 4.5, places=4)  # 0.45×10%，旧实现会错报 5.0
        self.assertEqual(skipped, 0)

    def test_missing_price_renormalizes_within_invested_part(self):
        """缺价券跳过后，其权重按投入部分等比例分给可用券，现金占比不变。"""
        from src.paper_trading.pnl import _period_return

        weights = {"A": 0.45, "B": 0.45}
        start_px = {"A": 100.0}
        end_px = {"A": 110.0}
        ret, skipped = _period_return(weights, start_px, end_px)
        # 可用部分收益 10%，放大回投入占比 0.9 → 9.0%
        self.assertAlmostEqual(ret, 9.0, places=4)
        self.assertEqual(skipped, 1)


class ReviewDailyChooseDateTest(unittest.TestCase):
    def test_non_date_dirs_ignored(self):
        """data/paper 下有 weekly 目录时，默认日期仍应取最近的日期目录。"""
        from src.paper_trading import review_daily

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / "2026-06-03").mkdir()
            (base / "2026-06-24").mkdir()
            (base / "weekly").mkdir()
            with mock.patch.object(review_daily, "PAPER_DIR", base):
                chosen = review_daily._choose_date(None)
        self.assertEqual(chosen, "2026-06-24")


class BenchmarkFreshnessTest(unittest.TestCase):
    def _write_cache(self, dirpath: Path, last_date: str) -> Path:
        path = dirpath / "benchmark_cbond_index.csv"
        pd.DataFrame({"date": ["2024-01-02", last_date],
                      "close": [400.0, 410.0]}).to_csv(path, index=False)
        return path

    def test_fresh_mtime_cache_used_without_network(self):
        from src.backtest import benchmark

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            self._write_cache(base, "2026-07-01")  # mtime = 现在，够新
            with mock.patch.object(benchmark, "DATA_DIR", base), \
                 mock.patch.object(benchmark, "_via_tx",
                                   side_effect=AssertionError("不该联网")):
                s = benchmark.load_cbond_index()
        self.assertIsNotNone(s)

    def test_stale_cache_triggers_refetch(self):
        """缓存 mtime 过期必须重抓，旧实现文件存在就永久直读，基准冻结在写入日。"""
        import os
        import time

        from src.backtest import benchmark

        today = pd.Timestamp.today().normalize()
        stale_last = today - pd.Timedelta(days=60)
        fresh = pd.Series([500.0, 501.0],
                          index=pd.to_datetime([
                              today - pd.Timedelta(days=1),
                              today,
                          ]))
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            path = self._write_cache(base, str(stale_last.date()))
            old = time.time() - 30 * 86400
            os.utime(path, (old, old))
            with mock.patch.object(benchmark, "DATA_DIR", base), \
                 mock.patch.object(benchmark, "_via_tx", return_value=fresh) as fetch:
                s = benchmark.load_cbond_index()
        self.assertEqual(str(s.index.max().date()), str(today.date()))
        self.assertEqual(
            fetch.call_args.kwargs["start_date"],
            (stale_last - pd.Timedelta(days=14)).strftime("%Y%m%d"),
        )
        self.assertIn(pd.Timestamp("2024-01-02"), s.index)

    def test_refetch_failure_falls_back_to_stale_cache(self):
        import os
        import time

        from src.backtest import benchmark

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            path = self._write_cache(base, "2026-06-04")
            old = time.time() - 30 * 86400
            os.utime(path, (old, old))
            with mock.patch.object(benchmark, "DATA_DIR", base), \
                 mock.patch.object(benchmark, "_via_tx", return_value=None), \
                 mock.patch.object(benchmark, "_via_stock_index", return_value=None):
                s = benchmark.load_cbond_index()
        # 重抓失败退回旧缓存（旧总比没有强），不返回 None
        self.assertIsNotNone(s)
        self.assertEqual(str(s.index.max().date()), "2026-06-04")

    def test_tx_source_retries_transient_failure(self):
        from src.backtest import benchmark

        frame = pd.DataFrame({
            "date": ["2026-07-30", "2026-07-31"],
            "close": [496.18, 499.68],
        })
        with mock.patch.object(
            benchmark.ak,
            "stock_zh_index_daily_tx",
            side_effect=[RuntimeError("chunk timeout"), frame],
        ) as fetch, mock.patch.object(benchmark.time, "sleep") as sleep:
            result = benchmark._via_tx()

        self.assertEqual(fetch.call_count, 2)
        fetch.assert_called_with(symbol="sh000832", start_date="")
        sleep.assert_called_once_with(2.0)
        self.assertEqual(str(result.index.max().date()), "2026-07-31")

    def test_tx_source_does_not_accept_empty_response(self):
        from src.backtest import benchmark

        with mock.patch.object(
            benchmark.ak,
            "stock_zh_index_daily_tx",
            return_value=pd.DataFrame(),
        ) as fetch, mock.patch.object(benchmark.time, "sleep"):
            result = benchmark._via_tx()

        self.assertIsNone(result)
        self.assertEqual(fetch.call_count, 3)


class ValueCacheFailureNotPoisonedTest(unittest.TestCase):
    def test_fetch_failure_does_not_write_cache(self):
        """抓取失败不许写空缓存：历史券走永久缓存口径，空文件=该券永久无数据。"""
        from src.data import double_low

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            with mock.patch.object(double_low, "VALUE_ANALYSIS_DIR", base), \
                 mock.patch.object(double_low.ak, "bond_zh_cov_value_analysis",
                                   side_effect=RuntimeError("网络抖动")), \
                 mock.patch.object(double_low, "REQUEST_SLEEP_SEC", 0.0):
                df = double_low.fetch_value_analysis("110099", min_last_date=None)
            self.assertTrue(df.empty)
            self.assertFalse((base / "110099.csv").exists(),
                             "失败不该落盘，否则断点续跑永远不再重试这只券")

    def test_adj_failure_keeps_existing_cache(self):
        """adj 缓存过期后重抓失败：保留旧缓存内容，不许用空表覆盖真实下修记录。"""
        import os
        import time

        from src.data import double_low

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            path = base / "110099.csv"
            pd.DataFrame({"eff_date": ["2025-01-01"], "price_before": [10.0],
                          "price_after": [8.0]}).to_csv(path, index=False)
            old = time.time() - 30 * 86400
            os.utime(path, (old, old))
            with mock.patch.object(double_low, "ADJ_LOGS_DIR", base), \
                 mock.patch.object(double_low.ak, "bond_cb_adj_logs_jsl",
                                   side_effect=RuntimeError("网络抖动")), \
                 mock.patch.object(double_low, "REQUEST_SLEEP_SEC", 0.0):
                df = double_low.fetch_adj_logs("110099")
            self.assertEqual(len(df), 1, "重抓失败应退回旧缓存，不是空表")
            again = pd.read_csv(path)
            self.assertEqual(len(again), 1, "旧缓存文件不该被空表覆盖")


class TopnGuardBaselinePurityTest(unittest.TestCase):
    def test_collapse_days_maintain_prev_and_never_concentrate(self):
        """塌缩日（含全 NaN 的极端日）维持上期持仓，绝不把权重砸进仅存的几只券，
        且稀疏计数不进常态基线（连续塌缩多日后护栏仍有效）。"""
        from src.backtest.portfolio import topn_weights

        idx = pd.date_range("2024-01-01", periods=16, freq="B")
        cols = [f"1100{i:02d}" for i in range(10)]
        score = pd.DataFrame(np.random.RandomState(5).rand(16, 10), index=idx, columns=cols)
        # 第 11~12 天全 NaN（极端塌缩），第 13~16 天只剩 2 只券（持续塌缩）
        score.iloc[10:12, :] = np.nan
        score.iloc[12:, 2:] = np.nan
        w = topn_weights(score, None, n=5, buffer_mult=2.0)
        normal_last = w.iloc[9]
        for i in range(10, 16):
            row = w.iloc[i]
            pd.testing.assert_series_equal(row, normal_last, check_names=False)
        # 无护栏的旧路径会在survivor两只券上各配 0.5：确认没有发生
        self.assertLess(float(w.iloc[-1].max()), 0.5)


class TopnRebalanceFrequencyTest(unittest.TestCase):
    def test_weekly_buffer_uses_last_weekly_target_not_midweek_phantom_target(self):
        """周频缓冲带只能以上次周频目标为基准，周中从未成交的排名不能改写 prev。"""
        from src.backtest.portfolio import topn_weights

        idx = pd.bdate_range("2024-01-01", periods=10)
        score = pd.DataFrame(
            {
                # 第一周周五 A 第一；第二周周一至周四 A 跌出缓冲带；
                # 第二周周五 A 回到第二名，仍在 top(2*N) 内，应保留 A。
                "A": [1, 1, 1, 1, 1, 9, 9, 9, 9, 2],
                "B": [2, 2, 2, 2, 2, 1, 1, 1, 1, 1],
                "C": [3, 3, 3, 3, 3, 2, 2, 2, 2, 3],
            },
            index=idx,
        )
        weekly = topn_weights(
            score, None, n=1, buffer_mult=2.0, coverage_floor=0,
            rebalance_freq="W",
        )
        daily = topn_weights(
            score, None, n=1, buffer_mult=2.0, coverage_floor=0,
        )

        self.assertEqual(float(weekly.loc[idx[-1], "A"]), 1.0)
        self.assertEqual(float(daily.loc[idx[-1], "B"]), 1.0)
        pd.testing.assert_series_equal(
            weekly.loc[idx[4]], weekly.loc[idx[5]], check_names=False,
        )

    def test_weekly_buffer_uses_filled_holdings_not_unfilled_target(self):
        """上周目标次日停牌未买到，不能在本周缓冲带里冒充真实老持仓。"""
        from src.backtest.portfolio import topn_weights

        idx = pd.bdate_range("2024-01-01", periods=10)
        score = pd.DataFrame(
            {
                "A": [1.0] * 9 + [2.0],
                "B": [2.0] * 9 + [1.0],
            },
            index=idx,
        )
        opens = pd.DataFrame(100.0, index=idx, columns=score.columns)
        opens.loc[idx[5], "A"] = np.nan

        ideal = topn_weights(
            score, None, n=1, buffer_mult=2.0, coverage_floor=0,
            rebalance_freq="W",
        )
        filled = topn_weights(
            score, None, n=1, buffer_mult=2.0, coverage_floor=0,
            rebalance_freq="W", execution_open_wide=opens,
        )

        self.assertEqual(float(ideal.loc[idx[-1], "A"]), 1.0)
        self.assertEqual(float(filled.loc[idx[-1], "B"]), 1.0)

    def test_collapse_guard_never_carries_hard_ineligible_bond(self):
        """字段塌缩可维持合格旧仓，但到期/正股质量等硬过滤必须先执行。"""
        from src.backtest.portfolio import topn_weights

        idx = pd.bdate_range("2024-01-01", periods=10)
        cols = [f"B{i:02d}" for i in range(10)]
        score = pd.DataFrame(
            np.tile(np.arange(1.0, 11.0), (len(idx), 1)),
            index=idx,
            columns=cols,
        )
        eligible = pd.DataFrame(True, index=idx, columns=cols)
        score.loc[idx[-1], :] = np.nan
        score.loc[idx[-1], "B09"] = 1.0
        eligible.loc[idx[-1], "B00"] = False

        weights = topn_weights(
            score, eligible, n=2, buffer_mult=2.0,
            rebalance_freq="W",
        )

        self.assertEqual(float(weights.loc[idx[-1], "B00"]), 0.0)
        self.assertEqual(float(weights.loc[idx[-1], "B01"]), 1.0)

    def test_multi_leg_buffer_does_not_borrow_other_legs_holding(self):
        """合并账户里的 B 不能被第一条腿误认为自己的缓冲带老仓。"""
        from src.backtest.portfolio import (
            combine_target_builders,
            topn_target_builder,
        )

        dates = pd.to_datetime(["2024-01-05", "2024-01-12"])
        leg_one = pd.DataFrame(
            {"A": [1.0, 2.0], "B": [2.0, 1.0]},
            index=dates,
        )
        leg_two = pd.DataFrame(
            {"A": [2.0, 2.0], "B": [1.0, 1.0]},
            index=dates,
        )
        builder = combine_target_builders(
            [
                topn_target_builder(leg_one, None, 1, 2.0),
                topn_target_builder(leg_two, None, 1, 2.0),
            ],
            [0.5, 0.5],
        )

        first = builder(dates[0], pd.Series({"A": 0.0, "B": 0.0}))
        second = builder(dates[1], pd.Series({"A": 1.0, "B": 1.0}))

        self.assertAlmostEqual(float(first["A"]), 0.5)
        self.assertAlmostEqual(float(first["B"]), 0.5)
        self.assertAlmostEqual(float(second["A"]), 0.5)
        self.assertAlmostEqual(float(second["B"]), 0.5)


class LegacyOptimizationWeeklyStateTest(unittest.TestCase):
    def test_weight_guard_carries_last_weekly_target_on_collapse(self):
        """旧优化脚本的塌缩兜底也必须引用上一周真实权重，不能变成全现金。"""
        from src.backtest.run_optimizations import _topn_weight

        idx = pd.bdate_range("2024-01-01", periods=10)
        cols = [f"B{i:02d}" for i in range(10)]
        score = pd.DataFrame(
            np.tile(np.arange(1.0, 11.0), (len(idx), 1)),
            index=idx,
            columns=cols,
        )
        # 第二周周五只有一只有值，远低于此前 10 只的常态，应保持第一周 B00。
        score.loc[idx[-1], :] = np.nan
        score.loc[idx[-1], "B09"] = 1.0
        eligible = pd.DataFrame(True, index=idx, columns=cols)
        raw_weight = pd.DataFrame(1.0, index=idx, columns=cols)

        weights = _topn_weight(
            score, eligible, raw_weight, n=1, rebalance_freq="W",
        )

        self.assertEqual(float(weights.loc[idx[4], "B00"]), 1.0)
        self.assertEqual(float(weights.loc[idx[-1], "B00"]), 1.0)
        self.assertEqual(float(weights.loc[idx[-1]].sum()), 1.0)


class DownwardWindowGuardTest(unittest.TestCase):
    def test_custom_wide_window_skips_instead_of_wrapping(self):
        """自定义宽窗口越界时必须跳过事件，负索引会环绕到序列末尾取未来价格。"""
        from src.strategy import downward

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            adj_dir = base / "adj"
            cb_dir = base / "daily" / "cb"
            adj_dir.mkdir(parents=True)
            cb_dir.mkdir(parents=True)
            dates = pd.bdate_range("2024-01-01", periods=60)
            pd.DataFrame({"date": dates, "close": np.linspace(100, 130, 60)}).to_csv(
                cb_dir / "110001.csv", index=False)
            pd.DataFrame({"eff_date": [str(dates[35].date())],
                          "price_before": [10.0], "price_after": [8.0]}).to_csv(
                adj_dir / "110001.csv", index=False)
            with mock.patch.object(downward, "ADJ_LOGS_DIR", adj_dir), \
                 mock.patch.object(downward, "DATA_DIR", base):
                out = downward.event_study(anchor="eff_date",
                                           windows=((-60, -1),))
        # pos=35，pos-60=-25 越界：该事件必须被跳过，不许环绕取 iloc[-25]
        self.assertFalse(out.get("windows"),
                         "越界事件被负索引环绕计入了收益（用到未来价格）")


class MakeScoreUnknownKindTest(unittest.TestCase):
    def test_unknown_kind_raises(self):
        from src.strategy.signals import make_score

        with self.assertRaises(ValueError):
            make_score("rawww")


class TimingWarmupNeutralTest(unittest.TestCase):
    def test_ma_warmup_days_stay_full_exposure(self):
        """均线预热期（ma=NaN）应视为中性满仓，不当成'跌破均线'降仓。"""
        from src.strategy.timing import exposure_from_trend

        idx = pd.date_range("2024-01-01", periods=10, freq="B")
        bench = pd.Series(np.linspace(100, 105, 10), index=idx)
        exp = exposure_from_trend(bench, idx, ma_window=100, low_exposure=0.5)
        self.assertTrue((exp == 1.0).all(),
                        "预热期被误判为跌破均线降仓")


class CombineWeightsLengthTest(unittest.TestCase):
    def test_mismatched_coeffs_raise(self):
        from src.backtest.portfolio import combine_weights

        idx = pd.to_datetime(["2024-01-01"])
        w = pd.DataFrame({"A": [1.0]}, index=idx)
        with self.assertRaises(ValueError):
            combine_weights([w, w], [1.0])


class RiskParityGuardTest(unittest.TestCase):
    def test_unavailable_vol_raises(self):
        from src.strategy.multi_leg import risk_parity_coeffs

        idx = pd.date_range("2021-01-01", periods=3, freq="B")  # 不足 5 周
        nav = pd.Series([1.0, 1.01, 1.02], index=idx)
        navs = {"low_premium": nav, "cb_lowvol": nav, "debt_floor": nav}
        with self.assertRaises(ValueError):
            risk_parity_coeffs(navs)


class TradeMetricsPartialSellTest(unittest.TestCase):
    def test_partial_sell_keeps_remaining_cost_basis(self):
        from src.backtest.metrics import trade_metrics

        trades = [
            {"date": "2024-01-02", "bond": "A", "side": "buy", "shares": 100.0,
             "exec_price": 100.0, "fee": 0.0, "slippage_cost": 0.0},
            {"date": "2024-01-09", "bond": "A", "side": "sell", "shares": -40.0,
             "exec_price": 110.0, "fee": 0.0, "slippage_cost": 0.0},
            {"date": "2024-01-16", "bond": "A", "side": "sell", "shares": -60.0,
             "exec_price": 110.0, "fee": 0.0, "slippage_cost": 0.0},
        ]
        result = types.SimpleNamespace(trades=trades, exec_log=[])
        m = trade_metrics(result)
        # 旧实现第一笔卖出清空台账，第二笔卖出被静默丢弃（只剩 1 笔已实现）
        self.assertEqual(m["n_realized_round_trips"], 2)


class SaveDailyAtomicTest(unittest.TestCase):
    def test_no_tmp_left_and_content_written(self):
        from src.data import storage

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            with mock.patch.object(storage, "CB_DAILY_DIR", base), \
                 mock.patch.object(storage, "ensure_dirs", lambda: None):
                storage.save_daily("cb", "110001", pd.DataFrame(
                    {"date": ["2026-07-03"], "close": [100.0]}))
            self.assertTrue((base / "110001.csv").exists())
            leftovers = list(base.glob("*.tmp"))
            self.assertFalse(leftovers, "原子写不该留 .tmp 半截文件")


class OrdersEmptyFrameTest(unittest.TestCase):
    def test_empty_target_and_current_returns_empty_frame(self):
        from src.paper_trading.generate_signals import _orders

        panel = pd.DataFrame(columns=["bond_code"]).set_index("bond_code")
        out = _orders(pd.Series(dtype=float), pd.Series(dtype=float), panel,
                      100000.0, "baseline_buffer", pd.Timestamp("2026-07-03"))
        self.assertEqual(len(out), 0)
        self.assertIn("action", out.columns)


class PaperLatestPanelFallbackTest(unittest.TestCase):
    def test_latest_panel_keeps_last_known_row_for_missing_holding(self):
        from src.paper_trading import generate_signals

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            daily = base / "daily"
            daily.mkdir()
            pd.DataFrame([
                {"date": "2026-07-03", "bond_code": "113644", "bond_price": 147.219,
                 "premium_em_pct": -2.1, "conv_value_em": 150.4, "bond_floor": 100.4},
                {"date": "2026-07-06", "bond_code": "110001", "bond_price": 101.0,
                 "premium_em_pct": 10.0, "conv_value_em": 92.0, "bond_floor": 99.0},
            ]).to_csv(daily / "double_low_panel.csv", index=False, encoding="utf-8-sig")

            with mock.patch.object(generate_signals, "DATA_DIR", base):
                panel = generate_signals._latest_panel(pd.Timestamp("2026-07-06"))

        self.assertIn("113644", panel.index)
        self.assertAlmostEqual(float(panel.loc["113644", "bond_price"]), 147.219)


class OrdersMissingSignalDayPriceFallbackTest(unittest.TestCase):
    def test_sell_order_uses_fallback_panel_price(self):
        from src.paper_trading.generate_signals import _orders

        panel = pd.DataFrame([
            {"bond_code": "113644", "bond_price": 147.219},
        ]).set_index("bond_code")
        out = _orders(pd.Series(dtype=float), pd.Series({"113644": 0.05}), panel,
                      100000.0, "baseline_buffer", pd.Timestamp("2026-07-06"))
        self.assertEqual(out.iloc[0]["action"], "SELL")
        self.assertAlmostEqual(float(out.iloc[0]["planned_price"]), 147.219)
if __name__ == "__main__":
    unittest.main()

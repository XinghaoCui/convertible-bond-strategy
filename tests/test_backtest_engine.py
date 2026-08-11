"""统一可转债回测引擎的真实性测试。

覆盖提示词第八节要求：
    - 当日收盘信号不能当日成交（t+1 开盘执行）
    - 可转债 T+0 当日买卖、份额法盯市
    - 手续费按分项正确扣除（佣金/经手/监管；可转债免印花税）
    - 滑点买高卖低正确生效
    - 成交量不足时只能部分成交，并记未成交原因
    - 停牌时不能成交
    - 涨跌停时不能以非法价格成交
    - 最小交易单位（10 张/手）取整
    - 固定输入下结果可复现
    - 转股价值 / 转股溢价率 / 双低值计算正确
    - 已摘牌转债仍能进入历史样本
    - 未支持的回测模式显式报错（不静默用简化假设）
"""
import unittest

import numpy as np
import pandas as pd

from src.backtest.engine import run_backtest
from src.backtest.portfolio import combine_weights, topn_weights
from src.backtest.runner import assert_supported, run_cb_backtest, summarize
from src.backtest.trading_rules import DEFAULT_CB_RULES, ZERO_COST_RULES, CBTradingRules


def _frame(index, data):
    return pd.DataFrame(data, index=pd.to_datetime(index), dtype=float)


def _corporate_event(**overrides):
    row = {
        "event_id": "event-1",
        "announcement_id": "announcement-1",
        "bond_code": "110001",
        "event_type": "OFFICIAL_REDEEM",
        "event_stage": "DECISION",
        "action": "EXIT_BLOCK_BUY",
        "known_at": "2024-01-08",
        "effective_date": "",
        "cash_per_bond": "",
        "match_state": "MATCHED",
        "status": "ACTIVE",
    }
    row.update(overrides)
    return pd.DataFrame([row])


# 一周一调仓：信号日取每周最后交易日，下一交易日开盘成交
WEEK = ["2024-01-01", "2024-01-02", "2024-01-08", "2024-01-09", "2024-01-15"]


class EngineBaselineTest(unittest.TestCase):
    """保留原有 4 个无泄漏口径测试，确保加固后基线行为不变。"""

    def test_rebalance_sizes_positions_with_execution_open_not_close(self):
        score = _frame(WEEK, {"A": [1, 1, 1, 1, 1]})
        open_w = _frame(WEEK, {"A": [100, 100, 100, 100, 100]})
        close_w = _frame(WEEK, {"A": [100, 100, 100, 100, 200]})
        result = run_backtest(score, open_w, close_w, n_hold=1, freq="W", cost_bps=0)
        self.assertAlmostEqual(result.nav.loc[pd.Timestamp("2024-01-15")], 2.0)
        self.assertAlmostEqual(result.turnover.loc[pd.Timestamp("2024-01-15")], 0.0)

    def test_eligibility_uses_signal_day_not_execution_day(self):
        dates = ["2024-01-01", "2024-01-02", "2024-01-08"]
        score = _frame(dates, {"A": [1, 1, 1], "B": [2, 2, 2]})
        open_w = _frame(dates, {"A": [100, 100, 100], "B": [100, 100, 100]})
        close_w = _frame(dates, {"A": [100, 100, 110], "B": [100, 100, 90]})
        eligible = pd.DataFrame({"A": [True, True, False], "B": [True, True, True]},
                                index=pd.to_datetime(dates))
        result = run_backtest(score, open_w, close_w, n_hold=1, freq="W", cost_bps=0,
                              eligible_wide=eligible)
        self.assertAlmostEqual(result.nav.loc[pd.Timestamp("2024-01-08")], 1.1)

    def test_suspended_holding_is_not_used_to_fund_new_buys(self):
        score = _frame(WEEK, {"A": [1, 1, 1, 3, 3], "B": [2, 2, 2, 1, 1]})
        open_w = _frame(WEEK, {"A": [100, 100, 100, 100, float("nan")],
                               "B": [100, 100, 100, 100, 100]})
        close_w = _frame(WEEK, {"A": [100, 100, 100, 100, float("nan")],
                                "B": [100, 100, 100, 100, 100]})
        result = run_backtest(score, open_w, close_w, n_hold=1, freq="W", cost_bps=0)
        self.assertAlmostEqual(result.nav.loc[pd.Timestamp("2024-01-15")], 1.0)
        self.assertAlmostEqual(result.turnover.loc[pd.Timestamp("2024-01-15")], 0.0)

    def test_custom_weight_below_one_keeps_cash(self):
        dates = ["2024-01-01", "2024-01-02", "2024-01-08"]
        score = _frame(dates, {"A": [1, 1, 1]})
        open_w = _frame(dates, {"A": [100, 100, 100]})
        close_w = _frame(dates, {"A": [100, 100, 100]})
        weights = _frame(dates, {"A": [0.5, 0.5, 0.5]})
        result = run_backtest(score, open_w, close_w, n_hold=1, freq="W", cost_bps=0,
                              target_weight_wide=weights)
        self.assertAlmostEqual(result.nav.loc[pd.Timestamp("2024-01-08")], 1.0)
        self.assertAlmostEqual(result.turnover.loc[pd.Timestamp("2024-01-08")], 0.5)


class NoLookAheadTest(unittest.TestCase):
    def test_close_signal_cannot_fill_at_same_close(self):
        """信号日收盘后才知道的价格，不能用来在信号日当天成交。

        A 在信号日(01-02)收盘暴涨，但建仓在 01-08 开盘价(100)，
        所以 01-02 当天净值仍是 1.0，不能蹭到信号日的收盘涨幅。
        """
        score = _frame(WEEK, {"A": [1, 1, 1, 1, 1]})
        open_w = _frame(WEEK, {"A": [100, 100, 100, 100, 100]})
        close_w = _frame(WEEK, {"A": [100, 999, 100, 100, 100]})  # 信号日收盘异常高
        result = run_backtest(score, open_w, close_w, n_hold=1, freq="W", cost_bps=0)
        # 02 是第一个周内信号日，执行在 08 开盘，02 当日不应持有 A
        self.assertAlmostEqual(result.nav.loc[pd.Timestamp("2024-01-02")], 1.0)


class FrozenSignalTargetTest(unittest.TestCase):
    def test_suspended_held_target_does_not_dilute_other_targets(self):
        dates = pd.bdate_range("2024-01-01", periods=11)
        score = pd.DataFrame({"A": 1.0, "B": 2.0}, index=dates)
        open_w = pd.DataFrame(100.0, index=dates, columns=score.columns)
        close_w = open_w.copy()
        weights = pd.DataFrame(0.5, index=dates, columns=score.columns)

        # Both names were bought at the first weekly execution.  At the next
        # execution A remains a 50% target but is suspended.
        open_w.loc[dates[-1], "A"] = np.nan
        close_w.loc[dates[-1], "A"] = np.nan

        result = run_backtest(
            score,
            open_w,
            close_w,
            n_hold=2,
            freq="W",
            target_weight_wide=weights,
            freeze_targets=True,
            rules=ZERO_COST_RULES,
            initial_capital=100_000,
        )

        execution_day = dates[-1]
        second_day_trades = [
            row for row in result.trades
            if pd.Timestamp(row["date"]) == execution_day
        ]
        self.assertEqual(second_day_trades, [])
        self.assertAlmostEqual(float(result.turnover.loc[execution_day]), 0.0)
        self.assertAlmostEqual(float(result.cash_ledger.loc[execution_day]), 0.0)
        self.assertAlmostEqual(float(result.nav.loc[execution_day]), 1.0)

    def test_suspended_frozen_target_does_not_buy_next_ranked_candidate(self):
        dates = pd.bdate_range("2024-01-01", periods=6)
        score = pd.DataFrame(
            {"A": [1.0] * len(dates), "B": [2.0] * len(dates)},
            index=dates,
        )
        open_w = pd.DataFrame(100.0, index=dates, columns=score.columns)
        close_w = open_w.copy()
        open_w.loc[dates[-1], "A"] = np.nan
        close_w.loc[dates[-1], "A"] = np.nan
        close_w.loc[dates[-1], "B"] = 200.0

        from src.backtest.portfolio import topn_target_builder

        builder = topn_target_builder(
            score, None, n=1, buffer_mult=1.0, coverage_floor=0,
        )
        result = run_backtest(
            score, open_w, close_w, n_hold=1, freq="W", cost_bps=0,
            target_weight_builder=builder, freeze_targets=True,
            rules=ZERO_COST_RULES, initial_capital=100_000,
        )

        self.assertFalse(result.trades, "冻结目标 A 停牌时不得临时改买候补 B")

    def test_score_mode_also_freezes_signal_day_target(self):
        """普通分数模式也不能用次日开盘可交易性换入候补券。"""
        dates = pd.bdate_range("2024-01-01", periods=6)
        score = pd.DataFrame(
            {"A": 1.0, "B": 2.0}, index=dates,
        )
        open_w = pd.DataFrame(100.0, index=dates, columns=score.columns)
        close_w = open_w.copy()
        open_w.loc[dates[-1], "A"] = np.nan
        close_w.loc[dates[-1], "A"] = np.nan
        close_w.loc[dates[-1], "B"] = 200.0

        result = run_backtest(
            score, open_w, close_w, n_hold=1, freq="W", cost_bps=0,
        )

        execution_day = dates[-1]
        self.assertEqual(int(result.target_count.loc[execution_day]), 1)
        self.assertEqual(int(result.holdings_count.loc[execution_day]), 0)
        self.assertEqual(float(result.turnover.loc[execution_day]), 0.0)
        self.assertAlmostEqual(float(result.nav.iloc[-1]), 1.0)

    def test_next_open_suspension_is_visible_in_execution_log(self):
        dates = pd.bdate_range("2024-01-01", periods=6)
        score = pd.DataFrame({"A": 1.0}, index=dates)
        open_w = pd.DataFrame({"A": 100.0}, index=dates)
        close_w = open_w.copy()
        open_w.loc[dates[-1], "A"] = np.nan
        close_w.loc[dates[-1], "A"] = np.nan

        from src.backtest.portfolio import topn_target_builder

        result = run_backtest(
            score, open_w, close_w, n_hold=1, freq="W", cost_bps=0,
            target_weight_builder=topn_target_builder(
                score, None, n=1, coverage_floor=0,
            ),
            freeze_targets=True, rules=ZERO_COST_RULES,
            initial_capital=100_000,
        )

        self.assertIn("suspended", {item["reason"] for item in result.exec_log})


class StopLossTest(unittest.TestCase):
    def test_stop_loss_triggers_after_close_and_sells_next_open(self):
        """单券止损不能偷看盘中：收盘确认，下一交易日开盘卖出。"""
        dates = ["2024-01-01", "2024-01-02", "2024-01-08",
                 "2024-01-09", "2024-01-10", "2024-01-15"]
        score = _frame(dates, {"A": [1, 1, 1, 1, 1, 1]})
        open_w = _frame(dates, {"A": [100, 100, 100, 100, 80, 100]})
        close_w = _frame(dates, {"A": [100, 100, 100, 89, 80, 200]})
        result = run_backtest(score, open_w, close_w, n_hold=1, freq="W", cost_bps=0,
                              stop_loss_pct=0.10)
        # 01-09 收盘从 100 高水位跌到 89，01-10 开盘按 80 卖出，收盘净值为现金 0.8。
        self.assertAlmostEqual(result.nav.loc[pd.Timestamp("2024-01-10")], 0.8)
        self.assertGreater(result.turnover.loc[pd.Timestamp("2024-01-10")], 0.0)
        events = [e["event"] for e in result.risk_log]
        self.assertIn("stop_loss_triggered", events)
        self.assertIn("stop_loss_executed", events)

    def test_stop_executed_on_regular_rebalance_is_counted(self):
        dates = ["2024-01-01", "2024-01-02", "2024-01-08",
                 "2024-01-09", "2024-01-12", "2024-01-15"]
        score = _frame(dates, {"A": [1] * len(dates)})
        open_w = _frame(dates, {"A": [100, 100, 100, 100, 100, 80]})
        close_w = _frame(dates, {"A": [100, 100, 100, 100, 89, 80]})

        result = run_backtest(
            score, open_w, close_w, n_hold=1, freq="W", cost_bps=0,
            stop_loss_pct=0.10,
        )

        executed = [e for e in result.risk_log
                    if e.get("event") == "stop_loss_executed"]
        self.assertEqual(len(executed), 1)
        self.assertEqual(executed[0].get("via"), "regular_rebalance")

class TPlusZeroTest(unittest.TestCase):
    def test_cb_t_plus_zero_full_round_trip_within_engine(self):
        """可转债 T+0：调仓日可在同一执行日完成卖旧买新，不受 T+1 限制。

        信号从持有 A 切换到 B，引擎在执行日开盘一次性卖 A 买 B，
        说明不存在"今日买入次日才能卖"的 T+1 约束。
        """
        score = _frame(WEEK, {"A": [1, 1, 1, 9, 9], "B": [9, 9, 9, 1, 1]})
        px = _frame(WEEK, {"A": [100, 100, 100, 100, 100], "B": [100, 100, 100, 100, 100]})
        result = run_backtest(score, px, px, n_hold=1, freq="W", cost_bps=0,
                              rules=ZERO_COST_RULES, initial_capital=1_000_000)
        # 第二个调仓(01-09 信号 -> 01-15 执行)应换成 B，turnover>0 即发生了卖A买B
        self.assertTrue(DEFAULT_CB_RULES.t_plus_zero)
        self.assertGreater(result.turnover.loc[pd.Timestamp("2024-01-15")], 0.0)

    def test_rules_t_plus_zero_flag_documents_stock_is_t_plus_1(self):
        """规则对象显式区分：可转债 T+0，正股转股所得 T+1（不套用此项）。"""
        self.assertTrue(CBTradingRules().t_plus_zero)


class FeeAndSlippageTest(unittest.TestCase):
    def test_fees_split_into_components_no_stamp_tax(self):
        """费用按佣金/经手/监管分项扣除，可转债免印花税。"""
        rules = CBTradingRules(commission_rate=0.0002, exchange_fee_rate=0.00004,
                               regulatory_fee_rate=0.00002, stamp_tax_rate=0.0,
                               slippage_bps=0.0, min_lot=1)
        parts = rules.fee_on(1_000_000)
        self.assertAlmostEqual(parts["commission"], 200.0)
        self.assertAlmostEqual(parts["exchange_fee"], 40.0)
        self.assertAlmostEqual(parts["regulatory_fee"], 20.0)
        self.assertAlmostEqual(parts["stamp_tax"], 0.0)  # 可转债免印花税

    def test_fee_deducted_from_nav(self):
        """建仓有费用时净值应低于无费用基线。"""
        score = _frame(WEEK, {"A": [1, 1, 1, 1, 1]})
        px = _frame(WEEK, {"A": [100, 100, 100, 100, 100]})
        free = run_backtest(score, px, px, n_hold=1, freq="W", cost_bps=0,
                            rules=ZERO_COST_RULES, initial_capital=1_000_000)
        paid = run_backtest(score, px, px, n_hold=1, freq="W", cost_bps=0,
                            rules=CBTradingRules(slippage_bps=0.0, min_lot=1),
                            initial_capital=1_000_000)
        self.assertLess(paid.nav.iloc[-1], free.nav.iloc[-1])
        self.assertGreater(paid.cost.sum(), 0.0)

    def test_slippage_raises_buy_price_and_is_recorded(self):
        """滑点：买入成交价高于公平开盘价，且记入 trades 的 slippage_cost。"""
        score = _frame(WEEK, {"A": [1, 1, 1, 1, 1]})
        px = _frame(WEEK, {"A": [100, 100, 100, 100, 100]})
        rules = CBTradingRules(commission_rate=0, exchange_fee_rate=0, regulatory_fee_rate=0,
                               stamp_tax_rate=0, slippage_bps=50.0, min_lot=1)  # 50bp 滑点
        result = run_backtest(score, px, px, n_hold=1, freq="W", cost_bps=0,
                              rules=rules, initial_capital=1_000_000)
        buys = [t for t in result.trades if t["side"] == "buy"]
        self.assertTrue(buys)
        self.assertGreater(buys[0]["exec_price"], buys[0]["fair_price"])
        self.assertGreater(buys[0]["slippage_cost"], 0.0)


class VolumeCapTest(unittest.TestCase):
    def test_volume_cap_limits_partial_fill_and_logs_reason(self):
        """单券单日成交受 volume_cap_pct × 当日成交量约束，超出部分记为部分成交。"""
        score = _frame(WEEK, {"A": [1, 1, 1, 1, 1]})
        px = _frame(WEEK, {"A": [100, 100, 100, 100, 100]})
        # 当日成交量 1000 张，cap 5% => 最多成交 50 张；100万资金/100元想买 10000 张，远超
        vol = _frame(WEEK, {"A": [1000, 1000, 1000, 1000, 1000]})
        rules = CBTradingRules(commission_rate=0, exchange_fee_rate=0, regulatory_fee_rate=0,
                               stamp_tax_rate=0, slippage_bps=0, min_lot=10, volume_cap_pct=0.05)
        result = run_backtest(score, px, px, n_hold=1, freq="W", cost_bps=0,
                              rules=rules, volume_wide=vol, initial_capital=1_000_000)
        partial = [e for e in result.exec_log if e["reason"] == "volume_cap_partial_fill"]
        self.assertTrue(partial, "应记录容量部分成交")
        # 实际成交张数不超过上限 50
        buys = [t for t in result.trades if t["side"] == "buy"]
        filled_real = buys[0]["shares"] * 1_000_000
        self.assertLessEqual(filled_real, 50 + 1e-6)

    def test_missing_volume_blocks_fill_instead_of_assuming_unlimited_liquidity(self):
        score = _frame(WEEK, {"A": [1, 1, 1, 1, 1]})
        px = _frame(WEEK, {"A": [100, 100, 100, 100, 100]})
        vol = _frame(WEEK, {"A": [np.nan] * len(WEEK)})
        rules = CBTradingRules(
            commission_rate=0, exchange_fee_rate=0, regulatory_fee_rate=0,
            stamp_tax_rate=0, slippage_bps=0, min_lot=10, volume_cap_pct=0.05,
        )

        result = run_backtest(
            score, px, px, n_hold=1, freq="W", cost_bps=0,
            rules=rules, volume_wide=vol, initial_capital=1_000_000,
        )

        self.assertFalse(result.trades)
        self.assertIn("volume_unavailable", {e["reason"] for e in result.exec_log})


class SuspensionAndLimitTest(unittest.TestCase):
    def test_suspended_bond_cannot_be_bought(self):
        """停牌（执行日无开盘价）时不能买入。"""
        score = _frame(WEEK, {"A": [1, 1, 1, 1, 1]})
        open_w = _frame(WEEK, {"A": [100, 100, float("nan"), 100, 100]})  # 首个执行日 01-08 停牌
        close_w = _frame(WEEK, {"A": [100, 100, float("nan"), 100, 100]})
        result = run_backtest(score, open_w, close_w, n_hold=1, freq="W", cost_bps=0,
                              rules=ZERO_COST_RULES, initial_capital=1_000_000)
        # 01-08 停牌买不进，净值保持 1.0（未建仓）
        self.assertAlmostEqual(result.nav.loc[pd.Timestamp("2024-01-08")], 1.0)

    def test_actual_holdings_count_includes_stuck_old_position(self):
        score = _frame(WEEK, {
            "A": [1, 1, 1, 9, 9],
            "B": [9, 9, 9, 1, 1],
        })
        open_w = _frame(WEEK, {
            "A": [100, 100, 100, 100, float("nan")],
            "B": [100, 100, 100, 100, 100],
        })
        close_w = open_w.copy()
        weights = _frame(WEEK, {
            "A": [0.5, 0.5, 0.5, 0.0, 0.0],
            "B": [0.0, 0.0, 0.0, 1.0, 1.0],
        })

        result = run_backtest(
            score,
            open_w,
            close_w,
            n_hold=1,
            freq="W",
            cost_bps=0,
            target_weight_wide=weights,
        )

        second = pd.Timestamp("2024-01-15")
        self.assertEqual(int(result.target_count.loc[second]), 1)
        self.assertEqual(int(result.holdings_count.loc[second]), 2)

    def test_limit_up_blocks_buy(self):
        """开盘涨停封板时买不进，记 price_limit 原因。"""
        score = _frame(WEEK, {"A": [1, 1, 1, 1, 1]})
        px = _frame(WEEK, {"A": [100, 100, 100, 100, 100]})
        # 执行日开盘价 = 涨停价，封板买不到
        lim_up = _frame(WEEK, {"A": [100, 100, 100, 100, 100]})
        rules = CBTradingRules(slippage_bps=0, min_lot=1)
        result = run_backtest(score, px, px, n_hold=1, freq="W", cost_bps=0,
                              rules=rules, limit_up_wide=lim_up, initial_capital=1_000_000)
        blocked = [e for e in result.exec_log if e["reason"] == "price_limit"]
        self.assertTrue(blocked, "涨停封板应记 price_limit 且不成交")


class MinLotTest(unittest.TestCase):
    def test_shares_round_to_min_lot(self):
        """下单数量按最小交易单位（10 张/手）取整，不出现非法零碎张数。"""
        score = _frame(WEEK, {"A": [1, 1, 1, 1, 1]})
        # 开盘价 137 元，100万资金 => 想买 7299.27 张，取整到 7290 张（729 手）
        px = _frame(WEEK, {"A": [137, 137, 137, 137, 137]})
        rules = CBTradingRules(commission_rate=0, exchange_fee_rate=0, regulatory_fee_rate=0,
                               stamp_tax_rate=0, slippage_bps=0, min_lot=10)
        result = run_backtest(score, px, px, n_hold=1, freq="W", cost_bps=0,
                              rules=rules, initial_capital=1_000_000)
        buys = [t for t in result.trades if t["side"] == "buy"]
        real_shares = buys[0]["shares"] * 1_000_000
        self.assertAlmostEqual(real_shares % 10, 0.0, places=4)


class ReproducibilityTest(unittest.TestCase):
    def test_same_input_same_nav(self):
        score = _frame(WEEK, {"A": [1, 1, 1, 1, 1], "B": [2, 2, 2, 2, 2]})
        px = _frame(WEEK, {"A": [100, 101, 102, 103, 104], "B": [100, 100, 100, 100, 100]})
        r1 = run_backtest(score, px, px, n_hold=1, freq="W", cost_bps=10,
                          rules=DEFAULT_CB_RULES, initial_capital=1_000_000)
        r2 = run_backtest(score, px, px, n_hold=1, freq="W", cost_bps=10,
                          rules=DEFAULT_CB_RULES, initial_capital=1_000_000)
        pd.testing.assert_series_equal(r1.nav, r2.nav)


class DelistingTest(unittest.TestCase):
    def test_long_missing_quote_freezes_position_without_manufacturing_cash(self):
        """长期缺价仍占用资本；没有现金事件时不能按旧价清算并买入替代券。

        日历要足够长让 STALE_DAYS(10 个交易日) 真正触发清算，旧版日历太短，
        风险分支根本不会发生，断言 isfinite 恒真，测试锁不住任何行为。
        """
        dates = list(pd.bdate_range("2024-01-01", periods=30).strftime("%Y-%m-%d"))
        n = len(dates)
        # A 前 6 个交易日有价（覆盖首个执行日、确保真被买入），之后摘牌（全 NaN）
        a_close = [100.0] * 6 + [float("nan")] * (n - 6)
        score = _frame(dates, {"A": [1] * n, "B": [2] * n})
        b_price = [100.0] * 27 + [200.0] * (n - 27)
        open_w = _frame(dates, {"A": a_close, "B": b_price})
        close_w = _frame(dates, {"A": a_close, "B": b_price})
        result = run_backtest(score, open_w, close_w, n_hold=1, freq="W", cost_bps=0)
        frozen = [e for e in result.risk_log if e["event"] == "stale_position_frozen"
                  and e["bond"] == "A"]
        self.assertTrue(frozen, "长期无价持仓应冻结并披露，而不是静默消失")
        self.assertFalse(any(e["event"] == "delisting_settled" for e in result.risk_log))
        self.assertTrue(np.isfinite(result.nav.iloc[-1]))
        # 若凭空清算并买入 B，末值会接近 2；冻结 A 则仍按最后价盯市为 1。
        self.assertAlmostEqual(float(result.nav.iloc[-1]), 1.0, places=6)
        self.assertEqual(result.params["terminal_evidence_status"], "degraded")
        self.assertIn("A", result.params["unresolved_terminal_positions"])

    def test_future_resumption_keeps_frozen_holding_and_receives_later_price(self):
        """未知是否复牌时冻结；若后来复牌，原份额仍在，不能提前卖没。"""
        dates = pd.bdate_range("2024-01-01", periods=35)
        n = len(dates)
        a_price = [100.0] * 6 + [float("nan")] * 18 + [200.0] * (n - 24)
        score = pd.DataFrame({"A": [1.0] * n, "B": [2.0] * n}, index=dates)
        open_w = pd.DataFrame({"A": a_price, "B": [100.0] * n}, index=dates)
        close_w = open_w.copy()

        result = run_backtest(
            score, open_w, close_w, n_hold=1, freq="W", cost_bps=0,
        )
        frozen = [
            e for e in result.risk_log
            if e["event"] == "stale_position_frozen" and e["bond"] == "A"
        ]
        self.assertTrue(frozen)
        self.assertLess(
            pd.Timestamp(frozen[0]["date"]), dates[24],
            "冻结风险应在复牌前已经按当时已知信息披露",
        )
        self.assertAlmostEqual(float(result.nav.iloc[-1]), 2.0, places=6)

    def test_stale_mark_to_cash_is_explicit_research_proxy(self):
        dates = pd.bdate_range("2024-01-01", periods=30)
        n = len(dates)
        a_close = [100.0] * 6 + [float("nan")] * (n - 6)
        score = pd.DataFrame({"A": [1.0] * n, "B": [2.0] * n}, index=dates)
        b_price = [100.0] * 27 + [200.0] * (n - 27)
        open_w = pd.DataFrame({"A": a_close, "B": b_price}, index=dates)
        close_w = open_w.copy()

        result = run_backtest(
            score,
            open_w,
            close_w,
            n_hold=1,
            freq="W",
            cost_bps=0,
            terminal_value_policy="stale_mark_to_cash",
        )

        proxy = [
            event for event in result.risk_log
            if event["event"] == "stale_mark_to_cash_proxy"
        ]
        self.assertEqual(len(proxy), 1)
        self.assertAlmostEqual(float(proxy[0]["settlement_price"]), 100.0)
        self.assertAlmostEqual(float(result.nav.iloc[-1]), 2.0, places=6)


class TerminalEvidenceTest(unittest.TestCase):
    @staticmethod
    def _held_frames(periods=10):
        dates = pd.bdate_range("2024-01-01", periods=periods)
        score = pd.DataFrame({"110001": 1.0}, index=dates)
        open_w = pd.DataFrame({"110001": 100.0}, index=dates)
        close_w = open_w.copy()
        weights = pd.DataFrame(np.nan, index=dates, columns=score.columns)
        weights.loc[pd.Timestamp("2024-01-05"), "110001"] = 1.0
        return dates, score, open_w, close_w, weights

    def test_reliable_maturity_cash_evidence_settles_at_known_effective_boundary(self):
        dates, score, open_w, close_w, weights = self._held_frames()
        action = _corporate_event(
            action="CASH_SETTLE",
            event_type="OFFICIAL_MATURITY_REDEMPTION",
            known_at="2024-01-08",
            effective_date="2024-01-10",
            cash_per_bond="108.0",
        )

        result = run_backtest(
            score, open_w, close_w, freq="W", target_weight_wide=weights,
            freeze_targets=True, rules=ZERO_COST_RULES, initial_capital=100_000,
            corporate_actions=action, terminal_evidence_mode="strict",
        )

        settled = [
            event for event in result.risk_log
            if event.get("event") == "corporate_action_cash_settled"
        ]
        self.assertEqual(settled[0]["date"], "2024-01-10")
        self.assertAlmostEqual(float(result.nav.iloc[-1]), 1.08, places=6)
        self.assertEqual(
            result.params["terminal_evidence_status"],
            "verified_for_supplied_data",
        )

    def test_cash_amount_is_not_backdated_before_announcement_is_usable(self):
        _dates, score, open_w, close_w, weights = self._held_frames()
        action = _corporate_event(
            action="CASH_SETTLE",
            event_type="OFFICIAL_MATURITY_REDEMPTION",
            known_at="2024-01-10",
            effective_date="2024-01-09",
            cash_per_bond="108.0",
        )

        result = run_backtest(
            score, open_w, close_w, freq="W", target_weight_wide=weights,
            freeze_targets=True, rules=ZERO_COST_RULES, initial_capital=100_000,
            corporate_actions=action, terminal_evidence_mode="strict",
        )

        settled = [
            event for event in result.risk_log
            if event.get("event") == "corporate_action_cash_settled"
        ]
        self.assertEqual(settled[0]["date"], "2024-01-11")

    def test_formal_redemption_exits_next_trading_day_not_announcement_day(self):
        _dates, score, open_w, close_w, weights = self._held_frames()
        action = _corporate_event(known_at="2024-01-08")
        open_w.loc[pd.Timestamp("2024-01-09"), "110001"] = 95.0

        result = run_backtest(
            score, open_w, close_w, freq="W", target_weight_wide=weights,
            freeze_targets=True, rules=ZERO_COST_RULES, initial_capital=100_000,
            corporate_actions=action, terminal_evidence_mode="strict",
        )

        sells = [trade for trade in result.trades if trade["side"] == "sell"]
        self.assertEqual(sells[0]["date"], "2024-01-09")
        self.assertAlmostEqual(sells[0]["fair_price"], 95.0)

    def test_unresolved_formal_exit_without_cash_evidence_fails_closed(self):
        _dates, score, open_w, close_w, weights = self._held_frames()
        action = _corporate_event(known_at="2024-01-08")
        open_w.loc[pd.Timestamp("2024-01-09"):, "110001"] = np.nan
        close_w.loc[pd.Timestamp("2024-01-09"):, "110001"] = np.nan

        with self.assertRaisesRegex(
            RuntimeError, "110001:formal_exit_unresolved",
        ):
            run_backtest(
                score, open_w, close_w, freq="W", target_weight_wide=weights,
                freeze_targets=True, rules=ZERO_COST_RULES,
                initial_capital=100_000, corporate_actions=action,
                terminal_evidence_mode="strict",
            )

    def test_past_last_trade_date_without_settlement_fails_closed(self):
        _dates, score, open_w, close_w, weights = self._held_frames()

        with self.assertRaisesRegex(
            RuntimeError, "past_last_trade_date_without_cash_evidence",
        ):
            run_backtest(
                score, open_w, close_w, freq="W", target_weight_wide=weights,
                freeze_targets=True, corporate_actions=pd.DataFrame(),
                last_trade_date={"110001": "2024-01-09"},
                terminal_evidence_mode="strict",
            )

    def test_prices_after_last_trade_date_cannot_manufacture_market_exit(self):
        _dates, score, open_w, close_w, weights = self._held_frames(periods=11)
        weights.loc[pd.Timestamp("2024-01-12"), "110001"] = 0.0
        open_w.loc[pd.Timestamp("2024-01-10"):, "110001"] = 999.0
        close_w.loc[pd.Timestamp("2024-01-10"):, "110001"] = 999.0

        result = run_backtest(
            score, open_w, close_w, freq="W", target_weight_wide=weights,
            freeze_targets=True, rules=ZERO_COST_RULES, initial_capital=100_000,
            corporate_actions=pd.DataFrame(),
            last_trade_date={"110001": "2024-01-09"},
            terminal_evidence_mode="degrade",
        )

        sells = [trade for trade in result.trades if trade["side"] == "sell"]
        self.assertFalse(sells)
        self.assertAlmostEqual(float(result.nav.iloc[-1]), 1.0)
        self.assertIn(
            "past_last_trade_date_without_cash_evidence",
            result.params["unresolved_terminal_positions"]["110001"],
        )


class DynamicTargetBuilderTest(unittest.TestCase):
    def test_unfilled_target_does_not_become_next_week_buffered_holding(self):
        from src.backtest.portfolio import topn_target_builder

        dates = pd.bdate_range("2024-01-01", periods=15)
        score = pd.DataFrame(
            {
                "A": [1.0] * 9 + [2.0] * 6,
                "B": [2.0] * 9 + [1.0] * 6,
            },
            index=dates,
        )
        open_w = pd.DataFrame(100.0, index=dates, columns=score.columns)
        close_w = open_w.copy()
        # 第一周目标 A，但执行日停牌，实际仍为空仓。
        open_w.loc[dates[5], "A"] = np.nan
        close_w.loc[dates[5], "A"] = np.nan
        # 第二周 B 排名第一；实际空仓应买 B，而不是把未成交 A 当老仓保留。
        close_w.loc[dates[10]:, "B"] = 120.0
        builder = topn_target_builder(
            score, None, n=1, buffer_mult=2.0, coverage_floor=0,
        )

        result = run_backtest(
            score, open_w, close_w, n_hold=1, freq="W", cost_bps=0,
            target_weight_builder=builder, freeze_targets=True,
        )

        self.assertAlmostEqual(float(result.nav.iloc[-1]), 1.2, places=6)
        self.assertTrue(result.params["dynamic_weight_builder"])


class FormulaTest(unittest.TestCase):
    """转股价值 / 转股溢价率 / 双低值公式校验，必须调用仓库真实实现。

    旧版三个测试全是本地算术的同义反复（不 import 任何 src 代码，数学恒真），
    公式实现改错时套件照样全绿（2026-07-05 审查发现的假测试）。
    """

    def test_double_low_from_merge_layer(self):
        # merge 层：双低分 = 现价 + 转股溢价率（conv_premium_rate 已是百分数）
        from src.data.merge import _compute_double_low

        df = pd.DataFrame({"bond_price": [130.0], "conv_premium_rate": [8.33]})
        self.assertAlmostEqual(float(_compute_double_low(df).iloc[0]), 138.33, places=2)

    def test_premium_and_double_low_from_reconstruction(self):
        # 重算层：转股价值 = 100/转股价×正股价；溢价率% = 价/转股价值-1；双低 = 价+溢价率%
        from unittest import mock

        from src.data import double_low as dl_mod

        dates = pd.to_datetime(["2024-01-02"])
        cb = pd.DataFrame({"date": dates, "close": [130.0], "bond_code": ["110001"]})
        stk = pd.DataFrame({"date": dates, "close": [6.0], "stock_code": ["600001"]})

        def fake_load_daily(kind, code):
            return cb if kind == "cb" else stk

        with mock.patch.object(dl_mod, "load_daily", side_effect=fake_load_daily):
            out = dl_mod.reconstruct_bond("110001", "600001", 5.0, pd.DataFrame())
        row = out.iloc[0]
        self.assertAlmostEqual(float(row["conv_value"]), 120.0)                 # 100/5×6
        self.assertAlmostEqual(float(row["premium_pct"]), (130 / 120 - 1) * 100)  # 8.33%
        self.assertAlmostEqual(float(row["double_low"]),
                               130.0 + (130 / 120 - 1) * 100)                    # 价+溢价率%


class WeightModeNoFallbackTest(unittest.TestCase):
    """权重模式（target_weight_wide）下，引擎绝不回退到按分数选 top-N。

    背景：旧实现里，调仓日的权重行若无正权重（整行 NaN 或全 0），target_weights
    保持 None，代码落入 ranked[:n_hold] 的分数排序回退。而调用方普遍把权重表
    自身当 score_wide 传，回退时会选出毫无意义的券（假信号）。正确语义：
      - 整行 NaN（无指令）→ 保持现有持仓不动
      - 显式全 0（清仓指令）→ 卖出到现金
    """

    def test_nan_weight_row_holds_positions_not_score_fallback(self):
        # 第一个调仓日买入 A；第二个调仓日权重行全 NaN → 应继续持有 A，
        # 不得回退到分数排序买入 B（B 分数更优且随后暴跌，可区分两种行为）。
        score = _frame(WEEK, {"A": [2, 2, 2, 2, 2], "B": [1, 1, 1, 1, 1]})
        open_w = _frame(WEEK, {"A": [100] * 5, "B": [100] * 5})
        close_w = _frame(WEEK, {"A": [100] * 5, "B": [100, 100, 100, 100, 50]})
        nan = float("nan")
        weights = _frame(WEEK, {"A": [nan, 1.0, nan, nan, nan],
                                "B": [nan] * 5})
        result = run_backtest(score, open_w, close_w, n_hold=1, freq="W", cost_bps=0,
                              target_weight_wide=weights)
        # 若回退买了 B：B 从 100 跌到 50，nav=0.5；正确持有 A 则 nav=1.0
        self.assertAlmostEqual(result.nav.loc[pd.Timestamp("2024-01-15")], 1.0)
        self.assertAlmostEqual(result.turnover.loc[pd.Timestamp("2024-01-15")], 0.0)

    def test_explicit_zero_weight_row_liquidates_to_cash(self):
        # 第一个调仓日买入 A；第二个调仓日权重显式为 0（清仓指令）→ 卖出到现金。
        # 旧回退行为会重新按分数选回 A、继续吃 A 的上涨，可区分。
        score = _frame(WEEK, {"A": [1, 1, 1, 1, 1]})
        open_w = _frame(WEEK, {"A": [100] * 5})
        close_w = _frame(WEEK, {"A": [100, 100, 100, 100, 200]})
        nan = float("nan")
        weights = _frame(WEEK, {"A": [nan, 1.0, nan, 0.0, nan]})
        result = run_backtest(score, open_w, close_w, n_hold=1, freq="W", cost_bps=0,
                              target_weight_wide=weights)
        # 清仓后现金 1.0，不再跟随 A 涨到 200（旧回退行为 nav=2.0）
        self.assertAlmostEqual(result.nav.loc[pd.Timestamp("2024-01-15")], 1.0)
        self.assertAlmostEqual(result.turnover.loc[pd.Timestamp("2024-01-15")], 1.0)

    def test_round_to_lot_guards_zero_capital(self):
        # initial_capital=0 是病态输入：取整应退化为不取整，不得除零/产出 NaN
        from src.backtest.engine import _round_to_lot
        out = _round_to_lot(0.5, 100.0, DEFAULT_CB_RULES, 0)
        self.assertAlmostEqual(out, 0.5)


class PortfolioCombineTest(unittest.TestCase):
    def test_combine_weights_no_leverage(self):
        """多腿合并权重逐日归一化到 ≤1，不产生杠杆。"""
        idx = pd.to_datetime(["2024-01-01", "2024-01-02"])
        w1 = pd.DataFrame({"A": [1.0, 1.0], "B": [0.0, 0.0]}, index=idx)
        w2 = pd.DataFrame({"A": [0.0, 0.0], "B": [1.0, 1.0]}, index=idx)
        combo = combine_weights([w1, w2], [0.5, 0.5])
        self.assertLessEqual(combo.iloc[0].sum(), 1.0 + 1e-9)
        self.assertAlmostEqual(combo.iloc[0]["A"], 0.5)
        self.assertAlmostEqual(combo.iloc[0]["B"], 0.5)


class TopnFieldCollapseGuardTest(unittest.TestCase):
    """字段覆盖度塌缩护栏：某腿依赖的字段某日大面积缺失（如东财价值序列滞后，
    只剩个别新券有值）时，topn_weights 不能把整层权重塌缩到那一两只券上，
    而应维持上期持仓。参见 double_low_panel 中 premium/floor 字段的两周滞后。"""

    def test_field_collapse_day_holds_previous_instead_of_single_bond(self):
        # 10 只券、10 天：前 8 天字段完整，后 2 天只有新券 NEW 有值（模拟字段塌缩）
        idx = pd.date_range("2024-01-01", periods=10, freq="B")
        cols = [f"1100{i:02d}" for i in range(9)] + ["NEW"]
        rng = np.random.RandomState(7)
        score = pd.DataFrame(rng.rand(10, 10), index=idx, columns=cols)
        # 后 2 天：除 NEW 外全部置 NaN（字段塌缩）
        score.iloc[-2:, :9] = np.nan
        w = topn_weights(score, None, n=5, buffer_mult=2.0)
        last = w.iloc[-1]
        held = last[last > 0]
        # 塌缩日不应把权重全砸到 NEW 一只券上
        self.assertGreater(len(held), 1,
                            "字段塌缩日权重塌缩到单券，护栏失效")
        self.assertLess(float(held.max()), 0.5,
                        f"塌缩日最大单券权重 {float(held.max()):.3f} 过高，疑似超配")


class LayeredFieldCollapseGuardTest(unittest.TestCase):
    """三层组合护栏：def 层（依赖 premium/floor）、aggr 层（依赖 premium/conv_value）
    在字段塌缩日不能塌缩到单券。复现 layered_vol18_floor70 的 123271 单券 37% bug。"""

    def test_layered_def_aggr_dont_collapse_to_single_bond(self):
        from src.backtest.run_drawdown_optimizations import _layered_weights_buffered
        idx = pd.date_range("2024-01-01", periods=12, freq="B")
        cols = [f"1100{i:02d}" for i in range(14)] + ["NEW"]
        rng = np.random.RandomState(11)
        raw = pd.DataFrame(rng.rand(12, 15), index=idx, columns=cols)
        eligible = pd.DataFrame(True, index=idx, columns=cols)
        # 字段完整前 10 天，后 2 天 premium/floor/conv_value 只剩 NEW 有值
        field = {c: pd.DataFrame(rng.rand(12, 15) + 100, index=idx, columns=cols)
                 for c in ["bond_price", "premium_em_pct", "conv_value_em", "bond_floor"]}
        for c in ["premium_em_pct", "conv_value_em", "bond_floor"]:
            field[c].iloc[-2:, :14] = np.nan  # 除 NEW 外全 NaN
        w = _layered_weights_buffered(raw, eligible, field)
        last = w.iloc[-1]
        held = last[last > 0]
        self.assertLess(float(held.max()), 0.30,
                        f"塌缩日最大单券权重 {float(held.max()):.3f} 过高，layered 护栏失效")
        self.assertNotAlmostEqual(float(last.get("NEW", 0.0)), 0.40, places=2,
                                  msg="NEW 券吃到 def+aggr 两层全部权重，护栏失效")


class UnifiedEntryTest(unittest.TestCase):
    def test_runner_routes_to_engine(self):
        score = _frame(WEEK, {"A": [1, 1, 1, 1, 1]})
        px = _frame(WEEK, {"A": [100, 100, 100, 100, 100]})
        result = run_cb_backtest(score, px, px, n_hold=1, freq="W", cost_bps=0)
        self.assertIn("realistic_rules", result.params)

    def test_unsupported_mode_raises_not_silent(self):
        """当前数据不支持的模式必须显式报错，不能静默用简化假设。"""
        for mode in ("intraday_minute", "orderbook", "t0_intraday",
                     "conversion_arbitrage", "redemption_timeline", "rating_timeline"):
            with self.assertRaises(NotImplementedError):
                assert_supported(mode)

    def test_summarize_marks_missing_trade_data(self):
        """未启用真实成交模型时，成交层面指标应标注不可得，而非伪造。"""
        score = _frame(WEEK, {"A": [1, 1, 1, 1, 1]})
        px = _frame(WEEK, {"A": [100, 100, 100, 100, 100]})
        result = run_cb_backtest(score, px, px, n_hold=1, freq="W", cost_bps=0)
        summary = summarize(result)
        self.assertIsNone(summary["trade_metrics"]["total_fee"])
        self.assertIn("note", summary["trade_metrics"])


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np
import pandas as pd

from src.strategy.microstructure_pattern_factors import (
    LABEL_CONFIRMED_TERMINAL,
    LABEL_DATA_TAIL_IMMATURE,
    LABEL_TEMPORARY_RESOLVED,
    LABEL_UNRESOLVED_TERMINAL,
    UnresolvedTerminalLabelsError,
    build_kline_forward_labels,
    candle_pattern_codes,
    causal_kline_pattern_score,
    stock_amihud_score,
)


class MicrostructurePatternFactorTest(unittest.TestCase):
    def test_amihud_favors_more_illiquid_stock(self):
        index = pd.date_range("2026-01-01", periods=8, freq="D")
        close = pd.DataFrame(
            {
                "liquid": [100, 101, 100, 102, 101, 103, 102, 104],
                "illiquid": [100, 101, 100, 102, 101, 103, 102, 104],
            },
            index=index,
        )
        amount = pd.DataFrame(
            {"liquid": 1_000_000.0, "illiquid": 100_000.0},
            index=index,
        )
        score = stock_amihud_score(
            close,
            amount,
            window=5,
            min_periods=4,
        )
        self.assertLess(score.iloc[-1]["illiquid"], score.iloc[-1]["liquid"])

    def test_amihud_does_not_treat_resumption_gap_as_one_day_return(self):
        index = pd.bdate_range("2026-01-01", periods=6)
        close = pd.DataFrame(
            {"x": [100.0, 101.0, np.nan, np.nan, 110.0, 111.0]},
            index=index,
        )
        amount = pd.DataFrame({"x": 1_000_000.0}, index=index)
        score = stock_amihud_score(
            close, amount, window=3, min_periods=3,
        )

        # Valid daily Amihud observations are only day 2 and day 6.  The
        # resumption day is excluded, so three observations are not yet available.
        self.assertTrue(np.isnan(score.loc[index[-1], "x"]))

    def test_candle_encoding_uses_all_four_flags(self):
        index = pd.date_range("2026-01-01", periods=2, freq="D")
        open_wide = pd.DataFrame({"x": [100.0, 100.0]}, index=index)
        high = pd.DataFrame({"x": [101.0, 105.0]}, index=index)
        low = pd.DataFrame({"x": [99.0, 98.0]}, index=index)
        close = pd.DataFrame({"x": [100.0, 103.0]}, index=index)
        pattern = candle_pattern_codes(open_wide, high, low, close)
        self.assertEqual(pattern.loc[index[1], "x"], 15.0)

    def test_kline_training_does_not_use_unfinished_future_labels(self):
        index = pd.date_range("2026-01-01", periods=16, freq="D")
        columns = ["a", "b"]
        pattern = pd.DataFrame(
            np.tile(np.arange(16)[:, None] % 2, (1, 2)),
            index=index,
            columns=columns,
            dtype=float,
        )
        close = pd.DataFrame(
            {
                "a": np.linspace(100.0, 116.0, 16),
                "b": np.linspace(100.0, 92.0, 16),
            },
            index=index,
        )
        benchmark = pd.Series(np.linspace(100.0, 103.0, 16), index=index)
        signal = index[10]

        def build(close_frame):
            return causal_kline_pattern_score(
                pattern,
                close_frame,
                benchmark,
                signal_dates=pd.Index([signal]),
                train_days=6,
                horizon=2,
                recent_days=3,
                half_life=2.0,
                min_pattern_obs=2,
                min_recent_obs=2,
            )

        before = build(close)
        changed = close.copy()
        changed.loc[index[11]:, "a"] *= 10.0
        after = build(changed)
        pd.testing.assert_series_equal(
            before.loc[signal],
            after.loc[signal],
            check_names=False,
        )

    def test_delisted_loss_uses_confirmed_terminal_cash(self):
        index = pd.bdate_range("2026-01-01", periods=12)
        close = pd.DataFrame(
            {"123001": [100.0, 98.0] + [np.nan] * 10},
            index=index,
        )
        benchmark = pd.Series(100.0, index=index)
        actions = pd.DataFrame(
            [{
                "event_id": "official-terminal-123001",
                "announcement_id": "announcement-1",
                "bond_code": "123001",
                "event_type": "OFFICIAL_REDEEM",
                "known_at": index[2],
                "effective_date": index[2],
                "cash_per_bond": 20.0,
                "cash_basis": "OFFICIAL_PER_BOND",
                "match_state": "MATCHED",
                "status": "ACTIVE",
            }],
        )

        labels = build_kline_forward_labels(
            close,
            benchmark,
            horizon=2,
            max_temporary_gap=2,
            corporate_actions=actions,
        )

        self.assertEqual(
            labels.label_status.loc[index[0], "123001"],
            LABEL_CONFIRMED_TERMINAL,
        )
        self.assertAlmostEqual(
            labels.excess_return.loc[index[0], "123001"],
            -0.80,
        )
        self.assertEqual(
            labels.evidence_id.loc[index[0], "123001"],
            "official-terminal-123001",
        )

    def test_unresolved_delisting_is_explicit_and_blocks_research(self):
        index = pd.bdate_range("2026-01-01", periods=12)
        close = pd.DataFrame(
            {"123001": [100.0, 98.0] + [np.nan] * 10},
            index=index,
        )
        benchmark = pd.Series(100.0, index=index)
        pattern = pd.DataFrame({"123001": 1.0}, index=index)
        labels = build_kline_forward_labels(
            close,
            benchmark,
            horizon=2,
            max_temporary_gap=2,
            corporate_actions=pd.DataFrame(),
        )

        self.assertEqual(
            labels.label_status.loc[index[0], "123001"],
            LABEL_UNRESOLVED_TERMINAL,
        )
        self.assertTrue(
            np.isnan(labels.excess_return.loc[index[0], "123001"]),
        )
        with self.assertRaises(UnresolvedTerminalLabelsError) as caught:
            causal_kline_pattern_score(
                pattern,
                close,
                benchmark,
                signal_dates=pd.Index([index[6]]),
                train_days=1,
                horizon=2,
                recent_days=2,
                half_life=2.0,
                min_pattern_obs=1,
                min_recent_obs=1,
                max_temporary_gap=2,
                corporate_actions=pd.DataFrame(),
            )
        self.assertGreaterEqual(caught.exception.count, 1)
        self.assertIn("123001", " ".join(caught.exception.samples))

    def test_temporary_missing_uses_first_resumed_executable_price(self):
        index = pd.bdate_range("2026-01-01", periods=8)
        close = pd.DataFrame(
            {"123001": [100.0, 99.0, np.nan, 80.0, 81.0, 82.0, 83.0, 84.0]},
            index=index,
        )
        benchmark = pd.Series(100.0, index=index)

        labels = build_kline_forward_labels(
            close,
            benchmark,
            horizon=2,
            max_temporary_gap=2,
            corporate_actions=pd.DataFrame(),
        )

        self.assertEqual(
            labels.label_status.loc[index[0], "123001"],
            LABEL_TEMPORARY_RESOLVED,
        )
        self.assertAlmostEqual(
            labels.excess_return.loc[index[0], "123001"],
            -0.20,
        )
        self.assertEqual(
            labels.label_end_date.loc[index[0], "123001"],
            index[3],
        )
        self.assertEqual(
            labels.label_available_at.loc[index[0], "123001"],
            index[3],
        )

    def test_data_tail_is_immature_not_terminal(self):
        index = pd.bdate_range("2026-01-01", periods=8)
        close = pd.DataFrame(
            {"123001": [100.0, 101.0, 102.0, 103.0, 104.0, np.nan, np.nan, np.nan]},
            index=index,
        )
        benchmark = pd.Series(100.0, index=index)

        labels = build_kline_forward_labels(
            close,
            benchmark,
            horizon=2,
            max_temporary_gap=3,
            corporate_actions=pd.DataFrame(),
        )

        self.assertEqual(
            labels.label_status.loc[index[3], "123001"],
            LABEL_DATA_TAIL_IMMATURE,
        )
        self.assertNotEqual(
            labels.label_status.loc[index[3], "123001"],
            LABEL_UNRESOLVED_TERMINAL,
        )
        self.assertEqual(
            labels.label_status.loc[index[4], "123001"],
            LABEL_DATA_TAIL_IMMATURE,
        )


if __name__ == "__main__":
    unittest.main()

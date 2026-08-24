import inspect
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.backtest.calendar import rebalance_dates
from src.backtest.run_convexity_factor_data_audit import (
    _build_neighbors,
    audit_frames,
)
from src.strategy.external_alpha import stock_cb_gap_signal
from src.strategy.literature_ohlc_factors import amplitude_gap_score
from src.strategy.option_linkage_factors import (
    build_option_linkage_signals,
    cb_stock_correlation_score,
)
from src.strategy.recent_factors import (
    build_recent_factor_signals,
    realized_volatility,
    simple_returns,
)


NEW_NEIGHBORS = (
    "bs_return_gamma",
    "cb_stock_corr_20",
    "stock_minus_cb_amplitude_20",
    "stock_cb_gap_10_premium_neutral",
    "cb_rsj_40",
    "cb_lowvol_60",
)


def _inputs(*, frozen=False, missing_factor=False):
    dates = pd.bdate_range("2024-09-02", periods=85)
    codes = pd.Index([f"11{number:04d}" for number in range(25)])
    position = np.arange(len(codes), dtype=float)
    day = np.arange(len(dates), dtype=float)[:, None]
    floor = pd.DataFrame(
        90.0 + position * 0.05 + day * 0.002,
        index=dates,
        columns=codes,
    )
    price = floor + 18.0
    raw = price + 20.0
    premium = pd.DataFrame(
        8.0 + position * 0.2 + day * 0.001,
        index=dates,
        columns=codes,
    )
    conversion = pd.DataFrame(
        96.0 + position * 0.25 + day * 0.003,
        index=dates,
        columns=codes,
    )
    if frozen:
        conversion.loc[:, :] = 100.0 + position
    if missing_factor:
        conversion.iloc[-1, 0] = np.nan
    cb_close = pd.DataFrame(
        105.0
        + position * 0.4
        + 1.8 * np.sin(day / 2.7 + position / 5.0)
        + day * (0.004 + position / 100000.0),
        index=dates,
        columns=codes,
    )
    stock_close = pd.DataFrame(
        20.0
        + position * 0.2
        + 1.2 * np.sin(day / 2.5 + position / 4.0)
        + day * (0.003 + position / 200000.0),
        index=dates,
        columns=codes,
    )
    cb_amplitude = 0.012 + position * 0.0001 + (day % 5) * 0.0002
    stock_amplitude = 0.020 + position * 0.0002 + (day % 7) * 0.0002
    cb_high = cb_close * (1.0 + cb_amplitude / 2.0)
    cb_low = cb_close * (1.0 - cb_amplitude / 2.0)
    stock_high = stock_close * (1.0 + stock_amplitude / 2.0)
    stock_low = stock_close * (1.0 - stock_amplitude / 2.0)
    maturity = pd.Series(pd.Timestamp("2031-12-31"), index=codes)
    rate = pd.Series(
        [0.018, 0.019, 0.020],
        index=[dates[0] - pd.Timedelta(days=10), dates[30], dates[60]],
    )
    eligible = pd.DataFrame(True, index=dates, columns=codes)
    return {
        "raw_double_low": raw,
        "cb_close": cb_close,
        "stock_close": stock_close,
        "bond_price": price,
        "premium": premium,
        "conversion_value": conversion,
        "bond_floor": floor,
        "base_eligible": eligible,
        "cb_high": cb_high,
        "cb_low": cb_low,
        "stock_high": stock_high,
        "stock_low": stock_low,
        "maturity_date": maturity,
        "risk_free_rate": rate,
    }


def _neighbor_signals(inputs):
    dates = inputs["raw_double_low"].index
    return _build_neighbors(
        inputs["raw_double_low"],
        inputs["cb_close"],
        inputs["stock_close"],
        inputs["bond_price"],
        inputs["premium"],
        inputs["conversion_value"],
        inputs["bond_floor"],
        cb_high=inputs.get("cb_high"),
        cb_low=inputs.get("cb_low"),
        stock_high=inputs.get("stock_high"),
        stock_low=inputs.get("stock_low"),
        maturity_date=inputs.get("maturity_date"),
        risk_free_rate=inputs.get("risk_free_rate"),
        signal_dates=pd.DatetimeIndex(rebalance_dates(dates, "W")),
    )


def _with_future_rows(inputs, *, periods=8):
    cutoff = inputs["raw_double_low"].index[-1]
    future_dates = pd.bdate_range(cutoff + pd.Timedelta(days=1), periods=periods)
    changed = {}
    for name, value in inputs.items():
        if isinstance(value, pd.DataFrame):
            extension = pd.DataFrame(9999.0, index=future_dates, columns=value.columns)
            if name == "base_eligible":
                extension = extension.astype(bool)
            changed[name] = pd.concat([value, extension])
        elif name == "risk_free_rate":
            extension = pd.Series(0.5, index=future_dates)
            changed[name] = pd.concat([value, extension])
        else:
            changed[name] = value.copy()
    return changed


class ConvexityFactorDataAuditTest(unittest.TestCase):
    def test_future_rows_do_not_change_audited_history(self):
        inputs = _inputs()
        cutoff = inputs["raw_double_low"].index[-1]
        before = audit_frames(**inputs, through=cutoff)
        changed = _with_future_rows(inputs)
        after = audit_frames(**changed, through=cutoff)
        self.assertEqual(before["factors"], after["factors"])

    def test_six_frozen_neighbor_adapters_call_strategy_implementations(self):
        inputs = _inputs()
        module = "src.backtest.run_convexity_factor_data_audit"
        with (
            patch(
                f"{module}.build_option_linkage_signals",
                wraps=build_option_linkage_signals,
            ) as option_builder,
            patch(
                f"{module}.cb_stock_correlation_score",
                wraps=cb_stock_correlation_score,
            ) as correlation_builder,
            patch(
                f"{module}.amplitude_gap_score",
                wraps=amplitude_gap_score,
            ) as amplitude_builder,
            patch(
                f"{module}.stock_cb_gap_signal",
                wraps=stock_cb_gap_signal,
            ) as gap_builder,
            patch(
                f"{module}.build_recent_factor_signals",
                wraps=build_recent_factor_signals,
            ) as recent_builder,
            patch(
                f"{module}.simple_returns",
                wraps=simple_returns,
            ) as return_builder,
            patch(
                f"{module}.realized_volatility",
                wraps=realized_volatility,
            ) as volatility_builder,
        ):
            signals, errors = _neighbor_signals(inputs)

        for builder in (
            option_builder,
            correlation_builder,
            amplitude_builder,
            gap_builder,
            recent_builder,
            return_builder,
            volatility_builder,
        ):
            builder.assert_called_once()
        self.assertFalse(set(NEW_NEIGHBORS) & set(errors), errors)
        for name in NEW_NEIGHBORS:
            self.assertIn(name, signals)
            self.assertTrue(np.isfinite(signals[name].to_numpy()).any(), name)

    def test_future_rows_do_not_change_any_new_neighbor_signal(self):
        inputs = _inputs()
        before, before_errors = _neighbor_signals(inputs)
        after, after_errors = _neighbor_signals(_with_future_rows(inputs))

        self.assertFalse(set(NEW_NEIGHBORS) & set(before_errors), before_errors)
        self.assertFalse(set(NEW_NEIGHBORS) & set(after_errors), after_errors)
        for name in NEW_NEIGHBORS:
            pd.testing.assert_frame_equal(
                before[name],
                after[name].reindex(index=before[name].index),
            )

    def test_coverage_denominator_does_not_shrink_for_missing_factor(self):
        inputs = _inputs(missing_factor=True)
        result = audit_frames(**inputs)
        coverage = result["factors"]["parity_floor_balance_distance"]["coverage"]
        validation = coverage["historical_validation_2023_2024"]
        self.assertEqual(validation["eligibility_rows"], validation["signal_weeks"] * 25)
        self.assertLess(validation["finite_factor_rows"], validation["eligibility_rows"])

    def test_frozen_valuation_field_blocks_balance_candidate(self):
        result = audit_frames(**_inputs(frozen=True))
        factor = result["factors"]["parity_floor_balance_distance"]
        self.assertEqual(factor["status"], "BLOCKED_DATA_GATE")
        self.assertTrue(factor["valuation_input_audit"]["frozen_field_block"])

    def test_duplicate_neighbor_is_reported_without_dropping_fixed_list(self):
        result = audit_frames(**_inputs())
        redundancy = result["factors"]["parity_floor_balance_distance"]["redundancy"]
        debt_floor = redundancy["neighbors"]["debt_floor_ratio"]
        self.assertEqual(debt_floor["status"], "DUPLICATE")
        self.assertEqual(set(redundancy["neighbors"]), {
            "double_low", "low_premium", "deep_value", "debt_floor_ratio",
            "parity_floor_zscore_126", "hard_value_residual",
            "bs_return_gamma", "cb_stock_corr_20",
            "stock_minus_cb_amplitude_20",
            "stock_cb_gap_10_premium_neutral", "cb_rsj_40", "cb_lowvol_60",
        })

    def test_missing_required_neighbor_input_is_explicitly_blocked(self):
        cases = {
            "maturity_date": "bs_return_gamma",
            "risk_free_rate": "bs_return_gamma",
            "cb_high": "stock_minus_cb_amplitude_20",
            "cb_low": "stock_minus_cb_amplitude_20",
            "stock_high": "stock_minus_cb_amplitude_20",
            "stock_low": "stock_minus_cb_amplitude_20",
        }
        for input_name, neighbor in cases.items():
            with self.subTest(input_name=input_name, neighbor=neighbor):
                inputs = _inputs()
                inputs[input_name] = None
                result = audit_frames(**inputs)
                factor = result["factors"]["parity_floor_balance_distance"]
                errors = factor["neighbor_construction_errors"]
                self.assertIn(neighbor, errors)
                self.assertIn("required input", errors[neighbor])
                blocked = factor["redundancy"]["neighbors"][neighbor]
                self.assertEqual(blocked["status"], "BLOCKED")
                self.assertEqual(blocked["reason"], errors[neighbor])

    def test_retired_bond_tail_does_not_create_false_staleness(self):
        inputs = _inputs()
        code = inputs["conversion_value"].columns[0]
        inputs["conversion_value"].loc[inputs["conversion_value"].index[-10]:, code] = np.nan
        inputs["base_eligible"].loc[inputs["base_eligible"].index[-10]:, code] = False

        result = audit_frames(**inputs)
        quality = result["factors"]["parity_floor_balance_distance"][
            "valuation_input_audit"
        ]["fields"]["conv_value_em"]["per_bond"][code]

        self.assertEqual(quality["tail_stale_trading_days"], 0)

    def test_audit_never_calls_return_or_account_function(self):
        source = inspect.getsource(__import__("src.backtest.run_convexity_factor_data_audit", fromlist=["*"]))
        self.assertNotIn("run_cb_backtest", source)
        self.assertNotIn("run_backtest", source)
        with patch("src.backtest.runner.run_cb_backtest", side_effect=AssertionError("must not run")):
            result = audit_frames(**_inputs())
        self.assertTrue(result["RETURN_NOT_READ"])
        self.assertTrue(result["IC_NOT_RUN"])
        self.assertTrue(result["ACCOUNT_NOT_RUN"])
        convexity = result["factors"]["realized_convexity_asymmetry_60"]
        self.assertEqual(convexity["status"], "WAIT_STOCK_ADJUSTMENT_DATA")
        self.assertEqual(
            convexity["redundancy"]["status"],
            "NOT_RUN_WAIT_STOCK_ADJUSTMENT_DATA",
        )


if __name__ == "__main__":
    unittest.main()

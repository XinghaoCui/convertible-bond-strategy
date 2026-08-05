"""Regression coverage for signal-date target freezing in factor studies."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.backtest import run_literature_factor_scan as literature
from src.backtest import run_recent_factor_mining as recent


DATES = pd.to_datetime(["2024-01-01", "2024-01-05", "2024-01-08"])


def _inputs(first_open: float, second_open: float):
    score = pd.DataFrame(
        {"FIRST": [1.0, 1.0, 1.0], "SECOND": [2.0, 2.0, 2.0]},
        index=DATES,
    )
    open_wide = pd.DataFrame(
        {
            "FIRST": [100.0, 100.0, first_open],
            "SECOND": [100.0, 100.0, second_open],
        },
        index=DATES,
    )
    close_wide = pd.DataFrame(
        {"FIRST": [100.0, 100.0, 200.0], "SECOND": [100.0, 100.0, 50.0]},
        index=DATES,
    )
    eligible = pd.DataFrame(True, index=DATES, columns=score.columns)
    return score, open_wide, close_wide, eligible


class FactorRunnerTargetFreezeTest(unittest.TestCase):
    RUNNERS = {
        "recent_factor_mining": recent._run,
        "literature_factor_scan": literature._run,
    }

    def _run_each(self, first_open: float, second_open: float):
        score, open_wide, close_wide, eligible = _inputs(
            first_open, second_open,
        )
        outputs = {}
        with (
            patch.object(recent, "N_HOLD", 1),
            patch.object(recent, "BUFFER", 1.0),
            patch.object(recent, "COVERAGE_FLOOR", 0.0),
        ):
            for name, runner in self.RUNNERS.items():
                outputs[name] = runner(
                    score, open_wide, close_wide, eligible, cost=0.0,
                )
        return outputs

    def test_first_rank_without_next_open_does_not_buy_second_rank(self):
        for name, result in self._run_each(np.nan, 100.0).items():
            with self.subTest(runner=name):
                execution_day = DATES[-1]
                self.assertEqual(int(result.target_count.loc[execution_day]), 1)
                self.assertEqual(int(result.holdings_count.loc[execution_day]), 0)
                self.assertEqual(float(result.turnover.loc[execution_day]), 0.0)
                self.assertEqual(float(result.nav.loc[execution_day]), 1.0)

    def test_execution_open_availability_does_not_change_frozen_target(self):
        suspended = self._run_each(np.nan, 100.0)
        tradable = self._run_each(100.0, np.nan)

        for name in self.RUNNERS:
            with self.subTest(runner=name):
                execution_day = DATES[-1]
                self.assertEqual(
                    int(suspended[name].target_count.loc[execution_day]),
                    int(tradable[name].target_count.loc[execution_day]),
                )
                self.assertEqual(
                    suspended[name].params["freeze_targets"],
                    tradable[name].params["freeze_targets"],
                )
                self.assertTrue(suspended[name].params["freeze_targets"])
                self.assertEqual(
                    int(suspended[name].holdings_count.loc[execution_day]), 0,
                )
                self.assertEqual(
                    int(tradable[name].holdings_count.loc[execution_day]), 1,
                )
                self.assertEqual(float(suspended[name].nav.iloc[-1]), 1.0)
                self.assertEqual(float(tradable[name].nav.iloc[-1]), 2.0)


if __name__ == "__main__":
    unittest.main()

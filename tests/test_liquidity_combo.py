import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.backtest.run_liquidity_combo import (
    GATE_LABELS,
    TERMINAL_POLICY,
    _inverse_vol_coeffs_from_navs,
    _mean_signal_rank_correlation,
    _passes_gate,
    _terminal_event_summary,
    _terminal_policy_payload,
    _terminal_policy_report_text,
    _write_report,
)


def _segment(sharpe, cagr=10.0, drawdown=-10.0):
    return {
        "sharpe": sharpe,
        "cagr_pct": cagr,
        "max_drawdown_pct": drawdown,
    }


def _terminal_events(total=0):
    by_event = {
        event_name: 0
        for event_name in sorted(TERMINAL_POLICY.unresolved_event_types)
    }
    if total:
        by_event["stale_position_frozen"] = total
    return {"total": total, "by_event": by_event}


class LiquidityComboTest(unittest.TestCase):
    def test_inverse_volatility_uses_only_named_navs_and_normalizes(self):
        index = pd.bdate_range("2020-01-01", "2022-12-30")
        steps = np.arange(len(index), dtype=float)
        navs = {
            "steady": pd.Series(1.0 + 0.0002 * steps, index=index),
            "volatile": pd.Series(
                1.0 + 0.0002 * steps + np.power(-1.0, steps) * 0.01,
                index=index,
            ),
        }
        coeffs = _inverse_vol_coeffs_from_navs(
            navs,
            ("steady", "volatile"),
        )
        self.assertAlmostEqual(sum(coeffs), 1.0)
        self.assertGreater(coeffs[0], coeffs[1])

    def test_signal_rank_correlation_uses_weekly_eligible_cross_sections(self):
        index = pd.bdate_range("2025-01-01", periods=15)
        columns = [f"{value:06d}" for value in range(20)]
        left = pd.DataFrame(
            [np.arange(20, dtype=float)] * len(index),
            index=index,
            columns=columns,
        )
        right = -left
        eligible = pd.DataFrame(True, index=index, columns=columns)
        result = _mean_signal_rank_correlation(
            left,
            right,
            eligible,
            start=index[0],
        )
        self.assertGreater(result["weeks"], 0)
        self.assertEqual(result["mean"], -1.0)

    def test_gate_is_conjunctive(self):
        baseline = {
            "terminal_events_20bp": _terminal_events(),
            "terminal_events_50bp": _terminal_events(),
            "cost20": {
                "full": _segment(1.0, cagr=10.0, drawdown=-15.0),
                "years_2023_2024": _segment(0.8),
                "from_2025": _segment(0.7),
            },
            "cost50": {"from_2023": _segment(0.6)},
        }
        candidate = {
            "terminal_events_20bp": _terminal_events(),
            "terminal_events_50bp": _terminal_events(),
            "cost20": {
                "full": _segment(1.2, cagr=9.0, drawdown=-12.0),
                "years_2023_2024": _segment(0.9),
                "from_2025": _segment(0.8),
            },
            "cost50": {"from_2023": _segment(0.7)},
        }
        gate = _passes_gate(candidate, baseline)
        self.assertTrue(gate["passed"])
        json.dumps(gate, allow_nan=False)
        self.assertEqual(set(gate["checks"]), set(GATE_LABELS))
        candidate["cost20"]["from_2025"]["sharpe"] = 0.6
        self.assertFalse(_passes_gate(candidate, baseline)["passed"])

    def test_gate_fails_when_terminal_cash_is_unconfirmed(self):
        baseline = {
            "terminal_events_20bp": _terminal_events(),
            "terminal_events_50bp": _terminal_events(),
            "cost20": {
                "full": _segment(1.0, cagr=10.0, drawdown=-15.0),
                "years_2023_2024": _segment(0.8),
                "from_2025": _segment(0.7),
            },
            "cost50": {"from_2023": _segment(0.6)},
        }
        candidate = {
            "terminal_events_20bp": _terminal_events(1),
            "terminal_events_50bp": _terminal_events(),
            "cost20": {
                "full": _segment(1.2, cagr=10.0, drawdown=-12.0),
                "years_2023_2024": _segment(0.9),
                "from_2025": _segment(0.8),
            },
            "cost50": {"from_2023": _segment(0.7)},
        }

        gate = _passes_gate(candidate, baseline)

        self.assertFalse(gate["passed"])
        self.assertFalse(gate["checks"]["no_unconfirmed_terminal_events"])
        self.assertEqual(
            gate["terminal_event_counts"]["candidate"],
            {"20bp": 1, "50bp": 0},
        )

    def test_gate_fails_when_baseline_has_unresolved_terminal_event(self):
        baseline = {
            "terminal_events_20bp": _terminal_events(),
            "terminal_events_50bp": _terminal_events(1),
            "cost20": {
                "full": _segment(1.0, cagr=10.0, drawdown=-15.0),
                "years_2023_2024": _segment(0.8),
                "from_2025": _segment(0.7),
            },
            "cost50": {"from_2023": _segment(0.6)},
        }
        candidate = {
            "terminal_events_20bp": _terminal_events(),
            "terminal_events_50bp": _terminal_events(),
            "cost20": {
                "full": _segment(1.2, cagr=10.0, drawdown=-12.0),
                "years_2023_2024": _segment(0.9),
                "from_2025": _segment(0.8),
            },
            "cost50": {"from_2023": _segment(0.7)},
        }

        gate = _passes_gate(candidate, baseline)

        self.assertFalse(gate["passed"])
        self.assertFalse(gate["checks"]["no_unconfirmed_terminal_events"])
        self.assertEqual(
            gate["terminal_event_counts"]["baseline"],
            {"20bp": 0, "50bp": 1},
        )

    def test_terminal_policy_drives_protocol_event_counts_and_report_text(self):
        protocol = _terminal_policy_payload()
        summary = _terminal_event_summary([
            {"event": "stale_position_frozen"},
            {"event": "corporate_action_stale_wait"},
            {"event": "unrelated_event"},
        ])
        report_text = _terminal_policy_report_text(protocol)

        self.assertEqual(protocol["name"], TERMINAL_POLICY.engine_value)
        self.assertEqual(
            set(protocol["unresolved_event_types"]),
            set(TERMINAL_POLICY.unresolved_event_types),
        )
        self.assertEqual(summary["total"], 2)
        self.assertEqual(
            set(summary["by_event"]),
            set(TERMINAL_POLICY.unresolved_event_types),
        )
        self.assertIn("`freeze`", report_text)
        self.assertIn(TERMINAL_POLICY.description_zh, report_text)
        self.assertNotIn("stale_mark_to_cash", report_text)

    def test_written_json_and_markdown_share_terminal_policy_and_counts(self):
        terminal_20bp = _terminal_events(2)
        terminal_50bp = _terminal_events(1)
        payload = {
            "data_cutoff": "2026-07-28",
            "protocol": {
                "terminal_value_policy": _terminal_policy_payload(),
            },
            "variants": [{
                "label": "测试方案",
                "cost20": {
                    "full": {
                        **_segment(1.0),
                        "annual_turnover_pct": 100.0,
                    },
                    "years_2023_2024": _segment(0.8),
                    "from_2025": _segment(0.7),
                    "from_2023": _segment(0.75),
                },
                "cost50": {"from_2023": _segment(0.6)},
                "holdings_20bp": {"average": 20.0, "maximum": 20},
                "terminal_events_20bp": terminal_20bp,
                "terminal_events_50bp": terminal_50bp,
                "gate": None,
            }],
            "inverse_volatility_coeffs": {},
            "weekly_return_correlation": {"from_2023": {}},
            "signal_rank_correlation": {"from_2023": {}},
            "passes": [],
        }

        with tempfile.TemporaryDirectory() as directory:
            report_dir = Path(directory)
            with patch(
                "src.backtest.run_liquidity_combo.REPORTS_DIR",
                report_dir,
            ):
                _write_report(payload)
            json_path = next(report_dir.glob("liquidity_combo_*.json"))
            md_path = next(report_dir.glob("liquidity_combo_*.md"))
            written_json = json.loads(json_path.read_text(encoding="utf-8"))
            markdown = md_path.read_text(encoding="utf-8")

        self.assertEqual(
            written_json["protocol"]["terminal_value_policy"],
            _terminal_policy_payload(),
        )
        self.assertIn(_terminal_policy_report_text(_terminal_policy_payload()), markdown)
        self.assertIn("| 2/1 |", markdown)
        self.assertNotIn("长期缺价使用不可执行的研究代理", markdown)

    def test_gate_uses_unrounded_metrics(self):
        baseline = {
            "terminal_events_20bp": _terminal_events(),
            "terminal_events_50bp": _terminal_events(),
            "cost20": {
                "full": {
                    **_segment(1.0, cagr=10.0, drawdown=-15.0),
                    "_gate_raw": {
                        "sharpe": 1.004,
                        "cagr_pct": 10.004,
                        "max_drawdown_pct": -15.004,
                    },
                },
                "years_2023_2024": {
                    **_segment(0.8),
                    "_gate_raw": {"sharpe": 0.804},
                },
                "from_2025": {
                    **_segment(0.7),
                    "_gate_raw": {"sharpe": 0.704},
                },
            },
            "cost50": {
                "from_2023": {
                    **_segment(0.6),
                    "_gate_raw": {"sharpe": 0.604},
                },
            },
        }
        candidate = {
            "terminal_events_20bp": _terminal_events(),
            "terminal_events_50bp": _terminal_events(),
            "cost20": {
                "full": {
                    **_segment(1.0, cagr=8.1, drawdown=-15.0),
                    "_gate_raw": {
                        "sharpe": 1.005,
                        "cagr_pct": 8.01,
                        "max_drawdown_pct": -15.003,
                    },
                },
                "years_2023_2024": {
                    **_segment(0.8),
                    "_gate_raw": {"sharpe": 0.805},
                },
                "from_2025": {
                    **_segment(0.7),
                    "_gate_raw": {"sharpe": 0.705},
                },
            },
            "cost50": {
                "from_2023": {
                    **_segment(0.6),
                    "_gate_raw": {"sharpe": 0.605},
                },
            },
        }
        self.assertTrue(_passes_gate(candidate, baseline)["passed"])


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.backtest.run_amihud_cost_comparison import (
    _atomic_write_csv,
    _atomic_write_text,
    _normalise_nav,
    redemption_filter_audit,
)


class AmihudCostComparisonTest(unittest.TestCase):
    def test_normalise_nav_uses_first_valid_value(self) -> None:
        nav = pd.Series(
            [100.0, 105.0, 99.0],
            index=pd.date_range("2026-01-01", periods=3),
        )
        result = _normalise_nav(nav)
        self.assertEqual(result.iloc[0], 1.0)
        self.assertAlmostEqual(result.iloc[1], 1.05)
        self.assertAlmostEqual(result.iloc[2], 0.99)

    def test_normalise_nav_rejects_nonpositive_start(self) -> None:
        with self.assertRaises(ValueError):
            _normalise_nav(pd.Series([0.0, 1.0]))

    def test_redemption_audit_does_not_claim_historical_official_filter(self) -> None:
        rows = {row["rule"]: row for row in redemption_filter_audit()}
        self.assertEqual(rows["逐时点官方强赎公告禁买/退出"]["included"], "否")
        self.assertEqual(
            rows["接近强赎触发线的约10%缓冲过滤"]["included"],
            "否",
        )
        self.assertEqual(rows["强赎、到期等终止现金"]["included"], "部分")
        self.assertEqual(rows["长期缺价处理"]["included"], "研究代理")

    def test_atomic_helpers_replace_complete_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            text_path = root / "payload.json"
            csv_path = root / "nav.csv"
            text_path.write_text("old", encoding="utf-8")
            _atomic_write_text(text_path, "new")
            _atomic_write_csv(csv_path, pd.DataFrame({"value": [1.0, 2.0]}))
            self.assertEqual(text_path.read_text(encoding="utf-8"), "new")
            loaded = pd.read_csv(csv_path)
            self.assertEqual(loaded["value"].tolist(), [1.0, 2.0])
            self.assertFalse((root / "payload.json.tmp").exists())
            self.assertFalse((root / "nav.csv.tmp").exists())


if __name__ == "__main__":
    unittest.main()

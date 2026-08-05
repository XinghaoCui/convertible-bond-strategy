from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.backtest.run_research_factor_curves import (
    FACTOR_SELECTION,
    _write_visualization_fragment,
)


class ResearchFactorCurvesTest(unittest.TestCase):
    def test_selection_contains_only_unique_active_factor_names(self) -> None:
        self.assertEqual(len(FACTOR_SELECTION), 8)
        self.assertIn("double_low", FACTOR_SELECTION)
        self.assertIn("cb_amihud_120", FACTOR_SELECTION)
        self.assertNotIn("balance_shock_20", FACTOR_SELECTION)
        self.assertNotIn("cb_reversal_5", FACTOR_SELECTION)
        self.assertNotIn("stock_price_to_high_60", FACTOR_SELECTION)

    def test_visualization_is_an_html_fragment_with_wait_data_boundary(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            png = root / "chart.png"
            png.write_bytes(b"\x89PNG\r\n\x1a\n")
            output = root / "chart.html"
            _write_visualization_fragment(png, output)
            text = output.read_text(encoding="utf-8")

        self.assertIn("data:image/png;base64,", text)
        self.assertIn("八个值得继续研究", text)
        self.assertNotIn("<html", text.lower())
        self.assertNotIn("<body", text.lower())


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.data import macro


class MacroDataTest(unittest.TestCase):
    def test_chunk_ranges_are_gap_free_and_under_endpoint_limit(self):
        ranges = macro._chunk_ranges(pd.Timestamp("2018-09-04"), pd.Timestamp("2021-03-01"))
        self.assertGreater(len(ranges), 1)
        self.assertEqual(ranges[0][0], pd.Timestamp("2018-09-04"))
        self.assertEqual(ranges[-1][1], pd.Timestamp("2021-03-01"))
        for index, (left, right) in enumerate(ranges):
            self.assertLess((right - left).days, 365)
            if index:
                self.assertEqual(left, ranges[index - 1][1] + pd.Timedelta(days=1))

    def test_parse_cgb_selects_exact_government_curve(self):
        raw = pd.DataFrame({
            "曲线名称": ["中债国债收益率曲线", "中债中短期票据收益率曲线(AAA)"],
            "日期": ["2026-07-15", "2026-07-15"],
            "10年": [1.7406, 2.1083],
        })
        result = macro._parse_cgb_10y(raw)
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(float(result.iloc[0]), 1.7406)

    def test_cgb_loader_writes_validated_cache(self):
        def fake_fetcher(start_date, end_date):
            return pd.DataFrame({
                "曲线名称": ["中债国债收益率曲线", "中债国债收益率曲线"],
                "日期": ["2025-01-02", "2025-01-09"],
                "10年": [1.6, 1.7],
            })

        with tempfile.TemporaryDirectory() as tmp, patch.object(macro, "DATA_DIR", Path(tmp)):
            result = macro.load_cgb_10y_yield(
                "2025-01-01", "2025-01-10", refresh=True, fetcher=fake_fetcher,
            )
            self.assertEqual(len(result), 2)
            self.assertTrue((Path(tmp) / macro.CGB_CACHE).exists())

    def test_csi300_loader_validates_and_caches(self):
        dates = pd.date_range(pd.Timestamp.today().normalize() - pd.Timedelta(days=5), periods=3)

        def fake_fetcher(symbol):
            self.assertEqual(symbol, "sh000300")
            return pd.DataFrame({"date": dates, "close": [4000.0, 4020.0, 4010.0]})

        with tempfile.TemporaryDirectory() as tmp, patch.object(macro, "DATA_DIR", Path(tmp)):
            result = macro.load_csi300_index(refresh=True, fetcher=fake_fetcher)
            self.assertEqual(result.name, "csi300_close")
            self.assertEqual(len(result), 3)
            self.assertTrue((Path(tmp) / macro.CSI300_CACHE).exists())

    def test_csi300_loader_refreshes_cache_older_than_seven_days(self):
        today = pd.Timestamp.today().normalize()
        stale_date = today - pd.Timedelta(
            days=macro.MARKET_DATA_MAX_AGE_DAYS + 1,
        )
        fresh_date = today - pd.Timedelta(days=1)
        calls = []

        def fake_fetcher(symbol):
            calls.append(symbol)
            return pd.DataFrame(
                {"date": [stale_date, fresh_date], "close": [4000.0, 4100.0]}
            )

        with tempfile.TemporaryDirectory() as tmp, patch.object(macro, "DATA_DIR", Path(tmp)):
            cache = Path(tmp) / macro.CSI300_CACHE
            pd.DataFrame(
                {"date": [stale_date], "close": [4000.0]}
            ).to_csv(cache, index=False)

            result = macro.load_csi300_index(fetcher=fake_fetcher)

            self.assertEqual(calls, ["sh000300"])
            self.assertEqual(result.index.max(), fresh_date)
            cached = pd.read_csv(cache, parse_dates=["date"])
            self.assertEqual(cached["date"].max(), fresh_date)


if __name__ == "__main__":
    unittest.main()

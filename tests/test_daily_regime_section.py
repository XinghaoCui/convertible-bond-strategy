"""纸面盘日报 regime 小节渲染纯函数测试。

_render_regime_section 把"当前灯色快照 dict → markdown 小节字符串"剥离成纯函数，
可精确断言：绿灯/红灯各给对应解读，快照缺失时优雅退化为说明文字、不抛错。
"""
from __future__ import annotations

import unittest

from src.paper_trading.run_daily import _render_regime_section


class TestRenderRegimeSection(unittest.TestCase):
    def test_red_light_section(self):
        snap = {"date": "2026-06-24", "prem_median": 62.82, "prem_baseline": 37.7,
                "mkt_vol_ann_pct": 17.19, "factor_mom_pct": 28.4, "light": "红灯"}
        md = _render_regime_section(snap)
        self.assertIn("Regime", md)
        self.assertIn("红灯", md)
        self.assertIn("2026-06-24", md)
        self.assertIn("62.82", md)       # 中位溢价率出现
        self.assertIn("37.7", md)        # 基线出现
        # 2026-07-05 起信号灯降级为仅记录：不许再输出顺/逆风解读
        self.assertIn("仅记录", md)
        self.assertNotIn("逆风：", md)

    def test_green_light_section(self):
        snap = {"date": "2025-08-01", "prem_median": 30.0, "prem_baseline": 40.0,
                "mkt_vol_ann_pct": 12.0, "factor_mom_pct": 5.0, "light": "绿灯"}
        md = _render_regime_section(snap)
        self.assertIn("绿灯", md)
        self.assertIn("仅记录", md)
        self.assertNotIn("顺风：", md)

    def test_none_snapshot_degrades(self):
        # 数据不足返回 None：小节应优雅退化为说明文字，不抛错、不留空
        md = _render_regime_section(None)
        self.assertIn("Regime", md)
        self.assertIn("数据不足", md)


if __name__ == "__main__":
    unittest.main()

"""引擎跨进程可复现性测试（2026-07-03 发现的浮点尘埃持仓 bug 回归防护）。

根因：卖出按 delta = -(shares*open)/open 计算，除法舍入可能留下 ±1e-20 级浮点尘埃；
引擎用 shares != 0 判定持仓，尘埃被当成真实持仓进入缓冲带保留逻辑，组合从此分岔。
尘埃的正负取决于现金按 set 顺序累加的浮点噪音，而 set 顺序随 PYTHONHASHSEED 变，
于是同一份代码和数据在不同进程里跑出不同回测结果（实测 8 年基线净值差 0.65%）。

既有 ReproducibilityTest 只覆盖同一进程内两次调用，抓不到这个问题。
这里用子进程固定不同的 PYTHONHASHSEED 跑同一个合成回测，断言净值逐位一致。
"""
from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

_SCRIPT = r"""
import numpy as np
import pandas as pd
from src.backtest.engine import run_backtest

rng = np.random.RandomState(7)
idx = pd.bdate_range("2024-01-01", periods=120)
cols = [f"11{i:04d}" for i in range(30)]
close = pd.DataFrame(100 + rng.normal(0, 3, (120, 30)).cumsum(axis=0), index=idx, columns=cols)
close = close.clip(lower=60.0)
open_w = close * (1 + rng.normal(0, 0.002, (120, 30)))
score = pd.DataFrame(rng.normal(130, 20, (120, 30)), index=idx, columns=cols)
r = run_backtest(score, open_w, close, n_hold=5, freq="W", cost_bps=20.0, buffer_mult=2.0)
print("%.15f" % r.nav.iloc[-1])
"""


def _run_with_seed(seed: str) -> str:
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = seed
    env["PYTHONPATH"] = str(REPO)
    out = subprocess.run([sys.executable, "-c", _SCRIPT], capture_output=True,
                         text=True, env=env, cwd=str(REPO), timeout=300)
    if out.returncode != 0:
        raise AssertionError(f"subprocess failed: {out.stderr[-500:]}")
    return out.stdout.strip().splitlines()[-1]


class EngineCrossProcessDeterminismTest(unittest.TestCase):
    def test_nav_identical_across_hash_seeds(self):
        nav_a = _run_with_seed("0")
        nav_b = _run_with_seed("1")
        nav_c = _run_with_seed("12345")
        self.assertEqual(nav_a, nav_b)
        self.assertEqual(nav_a, nav_c)


class SellDustNotAPositionTest(unittest.TestCase):
    def test_dust_after_full_sell_does_not_reenter_buffer(self):
        """卖出留下的浮点尘埃不得被缓冲带当成老持仓保留。

        价格对 (买 100.0, 卖 100.74) 使 -(s*open)/open 与 -s 差 1 ulp，
        卖光后 shares 残留 -1.7e-18。若引擎把它当持仓，第三周缓冲带会把
        已清仓的 A 误认为老持仓并买回，随后 A 暴跌，净值 ≈0.5；
        正确行为是持有 C，净值 ≈1.0。
        """
        import pandas as pd

        from src.backtest.engine import run_backtest

        dates = ["2024-01-01", "2024-01-02", "2024-01-08", "2024-01-09",
                 "2024-01-15", "2024-01-16", "2024-01-22"]

        def _f(vals):
            return pd.DataFrame(vals, index=pd.to_datetime(dates), dtype=float)

        open_w = _f({
            "A": [100.0, 100.0, 100.0, 100.0, 100.74, 100.74, 100.74],
            "B": [100.0] * 7,
            "C": [100.0] * 7,
        })
        close_w = _f({
            "A": [100.0, 100.0, 100.0, 100.0, 100.74, 100.74, 50.0],
            "B": [100.0] * 7,
            "C": [100.0] * 7,
        })
        score = _f({
            # 信号日：01-02 A 最优；01-09 B 最优且 A 掉到带外(第3)；01-16 A 回到带内(第2)
            "A": [1, 1, 3, 3, 2, 2, 2],
            "B": [2, 2, 1, 1, 3, 3, 3],
            "C": [3, 3, 2, 2, 1, 1, 1],
        })
        r = run_backtest(score, open_w, close_w, n_hold=1, freq="W", cost_bps=0.0,
                         buffer_mult=2.0)
        # 干净路径：01-22 持有 C（100→100），净值≈1.0；
        # 尘埃路径：缓冲带保留"幽灵 A"→ 买回 A → A 收盘暴跌至 50，净值≈0.5
        self.assertGreater(float(r.nav.iloc[-1]), 0.9)


if __name__ == "__main__":
    unittest.main()

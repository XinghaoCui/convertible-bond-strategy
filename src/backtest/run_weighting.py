"""双低分配比扫描：score = 价格 + k×溢价率，扫 k 并样本内外验证。

回答「调整溢价率与价格的配比能否提高夏普」。k=1 是标准双低；k=0 纯低价；k 大偏纯低溢价。
口径固定：N=20、周度、20bp、到期≥1 年过滤，差异纯来自配比。

用法（仓库根）：
    python -m src.backtest.run_weighting
"""
from __future__ import annotations

import datetime as dt
import json

from src.backtest.engine import run_backtest
from src.backtest.loader import aligned_wides
from src.backtest.metrics import compute_metrics
from src.config import REPORTS_DIR, ensure_dirs
from src.strategy.filters import build_filter_masks, combine
from src.strategy.signals import weighted_double_low

BASE = {"n_hold": 20, "freq": "W", "cost_bps": 20.0}
IS_END, OOS_START = "2022-12-31", "2023-01-01"
KS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]


def run() -> dict:
    ensure_dirs()
    dl, open_w, close_w = aligned_wides()
    idx, cols = close_w.index, close_w.columns
    maturity = combine(build_filter_masks(dl), ["maturity"])
    today = dt.date.today().isoformat()

    rows = []
    for k in KS:
        score = weighted_double_low(k).reindex(index=idx, columns=cols)
        r = run_backtest(score, open_w, close_w, eligible_wide=maturity, **BASE)
        full = compute_metrics(r.nav, r.turnover)
        is_m = compute_metrics(r.nav.loc[:IS_END])
        oos_m = compute_metrics(r.nav.loc[OOS_START:])
        rows.append({"k": k, "full": full, "is": is_m, "oos": oos_m})
        print(f"    k={k:<4} 全 CAGR {full['cagr_pct']:>6}% 夏普{full['sharpe']:>5} | "
              f"IS 夏普{is_m['sharpe']:>5} | OOS 夏普{oos_m['sharpe']:>5}"
              .encode("ascii", "replace").decode())

    res = {"params": BASE, "ks": KS, "rows": rows}
    _write_report(res, today)
    print(f"\n[run_weighting] 报告：{REPORTS_DIR / f'weighting_{today}.md'}")
    return res


def _row(m):
    return f"{m['cagr_pct']} | {m['max_drawdown_pct']} | {m['sharpe']}"


def _write_report(res, today):
    L = ["# 双低分配比扫描 — score = 价格 + k×溢价率\n"]
    L.append(f"口径 {res['params']} + 到期≥1年；k=1 标准双低，k=0 纯低价，k 大偏纯低溢价。"
             f"样本内 ≤{IS_END}，样本外 ≥{OOS_START}。每格 `CAGR% | 回撤% | 夏普`。\n")
    L.append("| k（溢价率权重） | 全样本 | 样本内 IS | 样本外 OOS |")
    L.append("| --- | --- | --- | --- |")
    for r in res["rows"]:
        L.append(f"| {r['k']} | {_row(r['full'])} | {_row(r['is'])} | {_row(r['oos'])} |")
    # 找全样本与样本外夏普最高的 k
    best_full = max(res["rows"], key=lambda r: r["full"]["sharpe"])
    best_oos = max(res["rows"], key=lambda r: r["oos"]["sharpe"])
    L.append(f"\n- 全样本夏普最高：k={best_full['k']}（{best_full['full']['sharpe']}）")
    L.append(f"- 样本外夏普最高：k={best_oos['k']}（{best_oos['oos']['sharpe']}）")
    L.append("\n> 若最优 k 在样本内外一致且不在边界，才是稳健配比；只在某一段最优则慎用，"
             "k=1 的标准双低是经过实战检验的默认值。")
    report = "\n".join(L)
    (REPORTS_DIR / f"weighting_{today}.md").write_text(report, encoding="utf-8")
    (REPORTS_DIR / f"weighting_{today}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    run()

"""主策略单券止损实验。

用法（仓库根）：
    py -3.14 -B -m src.backtest.run_stoploss

实验规则：baseline_buffer 口径不变，只额外测试单券追踪止损。
止损在收盘后确认，下一交易日开盘卖出，卖出后保留现金到下一次周度调仓。
"""
from __future__ import annotations

import datetime as dt
import json

from src.backtest.benchmark import load_cbond_index
from src.backtest.loader import aligned_wides
from src.backtest.metrics import compute_metrics
from src.backtest.realistic import execution_wides
from src.backtest.runner import run_cb_backtest
from src.backtest.trading_rules import CBTradingRules
from src.config import REPORTS_DIR, ensure_dirs
from src.strategy.filters import main_strategy_eligible
from src.strategy.signals import make_score

IS_END = "2022-12-31"
OOS_START = "2023-01-01"
STOP_LEVELS = [0.08, 0.10, 0.15]
BASE = {"n_hold": 20, "freq": "W", "cost_bps": 10.0, "buffer_mult": 2.0}
STOPLOSS_RULES = CBTradingRules(
    commission_rate=0.001,
    exchange_fee_rate=0.0,
    regulatory_fee_rate=0.0,
    stamp_tax_rate=0.0,
    slippage_bps=0.0,
    min_lot=1,
    volume_cap_pct=None,
)


def run() -> dict:
    ensure_dirs()
    today = dt.date.today().isoformat()
    _, open_w, close_w = aligned_wides()
    raw = make_score("raw").reindex(index=close_w.index, columns=close_w.columns)
    eligible = main_strategy_eligible(raw)
    bench = load_cbond_index()
    _, limit_up, limit_down = execution_wides(open_w, close_w)

    specs = [("baseline_buffer", "主策略，无止损", None)]
    specs.extend((f"baseline_stop_{int(level * 100)}", f"主策略 + 单券{int(level * 100)}%止损", level)
                 for level in STOP_LEVELS)

    rows = []
    navs = {}
    print("[stoploss] running baseline stop-loss experiment...")
    for key, label, stop in specs:
        result = run_cb_backtest(raw, open_w, close_w, eligible_wide=eligible,
                                 stop_loss_pct=stop, rules=STOPLOSS_RULES,
                                 limit_up_wide=limit_up, limit_down_wide=limit_down,
                                 **BASE)
        row = _pack(key, label, stop, result, bench)
        rows.append(row)
        navs[key] = result.nav
        m = row["full"]
        print(f"    {label}: CAGR {m['cagr_pct']}% MDD {m['max_drawdown_pct']}% "
              f"Sharpe {m['sharpe']} turn {m.get('annual_turnover_pct')}%")

    res = {
        "params": {**BASE, "oos_start": OOS_START, "stop_levels": STOP_LEVELS,
                   "rule": "single-bond trailing close stop, next-open execution, cash until next weekly rebalance",
                   "execution": "10bp explicit fee; known daily price-limit blocks; no volume cap"},
        "rows": rows,
        "verdict": _verdict(rows),
    }
    _write_report(res, today)
    (REPORTS_DIR / f"stoploss_{today}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[stoploss] 报告：{REPORTS_DIR / f'stoploss_{today}.md'}")
    return res


def _pack(key: str, label: str, stop: float | None, result, benchmark) -> dict:
    triggers = [e for e in result.risk_log if e.get("event") == "stop_loss_triggered"]
    executed = [e for e in result.risk_log if e.get("event") == "stop_loss_executed"]
    return {
        "key": key,
        "label": label,
        "stop_loss_pct": stop,
        "full": compute_metrics(result.nav, result.turnover, benchmark),
        "is": compute_metrics(result.nav.loc[:IS_END], result.turnover.loc[:IS_END]),
        "oos": compute_metrics(result.nav.loc[OOS_START:], result.turnover.loc[OOS_START:]),
        "stop_triggers": len(triggers),
        "stop_executions": len(executed),
    }


def _verdict(rows: list[dict]) -> list[str]:
    base = rows[0]
    out = []
    for row in rows[1:]:
        full = row["full"]
        oos = row["oos"]
        bfull = base["full"]
        boos = base["oos"]
        out.append(
            f"{row['label']}：全样本 CAGR {full['cagr_pct']}% 对 {bfull['cagr_pct']}%，"
            f"回撤 {full['max_drawdown_pct']}% 对 {bfull['max_drawdown_pct']}%，"
            f"夏普 {full['sharpe']} 对 {bfull['sharpe']}；"
            f"OOS 夏普 {oos['sharpe']} 对 {boos['sharpe']}，"
            f"触发 {row['stop_triggers']} 次，执行 {row['stop_executions']} 次。"
        )
    best = max(rows[1:], key=lambda r: (r["full"]["sharpe"], r["oos"]["sharpe"], r["full"]["cagr_pct"]))
    base_full = base["full"]
    best_full = best["full"]
    if best_full["sharpe"] > base_full["sharpe"] and best_full["max_drawdown_pct"] > base_full["max_drawdown_pct"]:
        out.append(f"暂定最好的是 {best['label']}，但仍需看它牺牲了多少年化和增加了多少换手。")
    else:
        out.append("本轮止损没有同时改善夏普和回撤，不建议直接并入主策略。")
    return out


def _write_report(res: dict, today: str) -> None:
    lines = ["# 主策略单券止损实验\n"]
    lines.append("口径：baseline_buffer，N=20，周度调仓，缓冲带x2，正股质量筛，10bp 成本。")
    lines.append("止损规则：持仓后最高有效收盘价回撤达到阈值，收盘确认，下一交易日开盘卖出，卖出后保留现金到下一次正常周度调仓。执行层使用显式单边10bp费用和已有日线涨跌停近似；停牌、跌停不虚构成交，但仍不含盘中排队和成交量约束。\n")
    lines.append("| 策略 | 全样本 CAGR% | 全样本回撤% | 全样本夏普 | 年换手% | OOS CAGR% | OOS 回撤% | OOS 夏普 | 触发 | 执行 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in res["rows"]:
        f = row["full"]
        o = row["oos"]
        lines.append(f"| {row['label']} | {f['cagr_pct']} | {f['max_drawdown_pct']} | {f['sharpe']} | "
                     f"{f.get('annual_turnover_pct')} | {o['cagr_pct']} | {o['max_drawdown_pct']} | "
                     f"{o['sharpe']} | {row['stop_triggers']} | {row['stop_executions']} |")
    lines.append("\n## 判断")
    for line in res.get("verdict") or []:
        lines.append(f"- {line}")
    lines.append("\n## 解释")
    lines.append("这个实验只检验价格止损。它不能解决停牌、跳空和流动性塌陷，也不替代正股质量筛。")
    lines.append("如果止损降低回撤但明显增加换手或压低 CAGR，就只能作为防御滑块，不能直接算作主策略增强。")
    (REPORTS_DIR / f"stoploss_{today}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    run()

"""生成模拟盘候选池和调仓建议。

用法（仓库根）：
    python -m src.paper_trading.generate_signals --strategy baseline_buffer
    python -m src.paper_trading.generate_signals --strategy layered_ma60

当前只输出纸面信号，不连接券商、不真实下单。
"""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import pandas as pd

from src.backtest.benchmark import load_cbond_index
from src.backtest.loader import aligned_wides
from src.backtest.run_drawdown_optimizations import _layered_weights_buffered
from src.config import DATA_DIR, REPORTS_DIR, ensure_dirs
from src.strategy.filters import build_filter_masks, combine
from src.strategy.signals import make_score
from src.strategy.timing import exposure_from_trend

PAPER_DIR = DATA_DIR / "paper"


def run(strategy: str = "baseline_buffer", capital: float = 100_000.0, date: str | None = None) -> dict[str, Path]:
    ensure_dirs()
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    score_wide, _, close_wide = aligned_wides()
    raw_score = make_score("raw").reindex(index=score_wide.index, columns=score_wide.columns)
    masks = build_filter_masks(raw_score)
    eligible = combine(masks, ["maturity"])

    signal_date = _choose_date(raw_score, close_wide, date)
    panel = _latest_panel(signal_date)
    current = _load_positions(strategy)

    if strategy == "baseline_buffer":
        target = _baseline_target(raw_score, eligible, signal_date, current, n_hold=20, buffer_mult=2.0)
        cash_weight = 0.0
        strategy_note = "双低 + 到期过滤 + 缓冲带x2，当前稳健主线。"
    elif strategy == "layered_ma60":
        target = _layered_target(raw_score, eligible, signal_date)
        exposure = _trend_exposure(signal_date)
        target = target * exposure
        cash_weight = 1.0 - float(target.sum())
        strategy_note = "三层组合 + 层内缓冲 + 市场温度MA60降至70%，回撤改良候选。"
    else:
        raise ValueError(f"未知策略：{strategy}")

    orders = _orders(target, current, panel, capital)
    candidates = _candidates(raw_score, eligible, signal_date, panel)
    out_dir = PAPER_DIR / signal_date.strftime("%Y-%m-%d") / strategy
    out_dir.mkdir(parents=True, exist_ok=True)
    orders_path = out_dir / "orders.csv"
    candidates_path = out_dir / "candidates.csv"
    md_path = out_dir / "summary.md"
    orders.to_csv(orders_path, index=False, encoding="utf-8-sig")
    candidates.to_csv(candidates_path, index=False, encoding="utf-8-sig")
    _write_summary(md_path, strategy, strategy_note, signal_date, cash_weight, orders, candidates)
    print(f"[paper] strategy={strategy} signal_date={signal_date.date()}")
    print(f"[paper] orders: {orders_path}")
    print(f"[paper] candidates: {candidates_path}")
    return {"orders": orders_path, "candidates": candidates_path, "summary": md_path}


def _choose_date(score: pd.DataFrame, close: pd.DataFrame, date: str | None) -> pd.Timestamp:
    if date:
        d = pd.Timestamp(date)
        if d not in score.index:
            raise ValueError(f"指定日期不在面板中：{date}")
        return d
    ok = score.notna().any(axis=1) & close.notna().any(axis=1)
    return pd.Timestamp(score.index[ok][-1])


def _latest_panel(signal_date: pd.Timestamp) -> pd.DataFrame:
    panel = pd.read_csv(DATA_DIR / "daily" / "double_low_panel.csv", dtype={"bond_code": str}, parse_dates=["date"])
    day = panel[panel["date"] == signal_date].copy()
    uni_path = DATA_DIR / "cb_universe" / "cb_universe_latest.csv"
    if uni_path.exists():
        uni = pd.read_csv(uni_path, dtype={"bond_code": str, "stock_code": str})
        cols = [c for c in ["bond_code", "bond_name", "stock_code", "stock_name", "rating", "maturity_date"] if c in uni.columns]
        day = day.merge(uni[cols].drop_duplicates("bond_code"), on="bond_code", how="left")
    return day.set_index("bond_code", drop=False)


def _load_positions(strategy: str) -> pd.Series:
    path = PAPER_DIR / "positions.csv"
    if not path.exists():
        return pd.Series(dtype=float)
    df = pd.read_csv(path, dtype={"bond_code": str})
    if "strategy" in df.columns:
        df = df[df["strategy"] == strategy]
    weight_col = "current_weight" if "current_weight" in df.columns else "target_weight"
    if weight_col not in df.columns:
        return pd.Series(dtype=float)
    return df.set_index("bond_code")[weight_col].astype(float)


def _baseline_target(raw_score, eligible, d: pd.Timestamp, current: pd.Series, n_hold: int, buffer_mult: float) -> pd.Series:
    ok = eligible.loc[d].fillna(False).astype(bool)
    ranked = list(raw_score.loc[d][ok].dropna().sort_values().index)
    band = set(ranked[:int(round(n_hold * buffer_mult))])
    held = [c for c in current.index if c in band]
    target = held[:n_hold]
    for c in ranked:
        if len(target) >= n_hold:
            break
        if c not in target:
            target.append(c)
    return pd.Series(1.0 / len(target), index=target) if target else pd.Series(dtype=float)


def _layered_target(raw_score, eligible, d: pd.Timestamp) -> pd.Series:
    panel = pd.read_csv(DATA_DIR / "daily" / "double_low_panel.csv", dtype={"bond_code": str}, parse_dates=["date"])
    idx, cols = raw_score.index, raw_score.columns
    field = {
        c: panel.pivot_table(index="date", columns="bond_code", values=c).reindex(index=idx, columns=cols)
        for c in ["bond_price", "premium_em_pct", "conv_value_em", "bond_floor"]
    }
    weights = _layered_weights_buffered(raw_score, eligible, field)
    return weights.loc[d][weights.loc[d] > 0].sort_values(ascending=False)


def _trend_exposure(d: pd.Timestamp) -> float:
    bench = load_cbond_index()
    if bench is None:
        return 1.0
    calendar = bench.index[bench.index <= d]
    if len(calendar) == 0:
        return 1.0
    exp = exposure_from_trend(bench, calendar, ma_window=60, low_exposure=0.70)
    return float(exp.iloc[-1])


def _orders(target: pd.Series, current: pd.Series, panel: pd.DataFrame, capital: float) -> pd.DataFrame:
    idx = sorted(set(target.index) | set(current.index))
    rows = []
    for code in idx:
        tw = float(target.get(code, 0.0))
        cw = float(current.get(code, 0.0))
        diff = tw - cw
        row = _describe(code, panel)
        row.update({
            "current_weight": round(cw, 6),
            "target_weight": round(tw, 6),
            "trade_weight": round(diff, 6),
            "trade_amount": round(diff * capital, 2),
            "action": "BUY" if diff > 0.002 else "SELL" if diff < -0.002 else "HOLD",
        })
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["action", "trade_weight"], ascending=[True, False])


def _candidates(raw_score, eligible, d: pd.Timestamp, panel: pd.DataFrame, n: int = 50) -> pd.DataFrame:
    ok = eligible.loc[d].fillna(False).astype(bool)
    ranked = raw_score.loc[d][ok].dropna().sort_values().head(n)
    rows = []
    for rank, (code, score) in enumerate(ranked.items(), 1):
        row = _describe(code, panel)
        row.update({"rank": rank, "double_low": round(float(score), 4)})
        rows.append(row)
    return pd.DataFrame(rows)


def _describe(code: str, panel: pd.DataFrame) -> dict:
    if code in panel.index:
        r = panel.loc[code]
        return {
            "bond_code": code,
            "bond_name": r.get("bond_name", ""),
            "price": r.get("bond_price", ""),
            "premium_pct": r.get("premium_em_pct", ""),
            "conv_value": r.get("conv_value_em", ""),
            "rating": r.get("rating", ""),
            "maturity_date": r.get("maturity_date", ""),
        }
    return {"bond_code": code, "bond_name": "", "price": "", "premium_pct": "", "conv_value": "",
            "rating": "", "maturity_date": ""}


def _write_summary(path: Path, strategy: str, note: str, signal_date: pd.Timestamp,
                   cash_weight: float, orders: pd.DataFrame, candidates: pd.DataFrame) -> None:
    lines = [f"# 模拟盘信号：{strategy}\n"]
    lines.append(f"信号日期：{signal_date.date()}")
    lines.append(f"策略说明：{note}")
    lines.append(f"目标现金仓位：{cash_weight:.2%}\n")
    lines.append("## 调仓摘要")
    lines.append(f"- 买入/加仓：{int((orders['action'] == 'BUY').sum())} 条")
    lines.append(f"- 卖出/减仓：{int((orders['action'] == 'SELL').sum())} 条")
    lines.append(f"- 保持：{int((orders['action'] == 'HOLD').sum())} 条\n")
    lines.append("## 前十候选")
    lines.append(candidates.head(10).to_markdown(index=False))
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", default="baseline_buffer", choices=["baseline_buffer", "layered_ma60"])
    parser.add_argument("--capital", default=100_000.0, type=float)
    parser.add_argument("--date", default=None)
    args = parser.parse_args()
    run(strategy=args.strategy, capital=args.capital, date=args.date)


if __name__ == "__main__":
    main()

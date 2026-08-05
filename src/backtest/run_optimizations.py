"""策略优化实验：风险加权、信号平滑、分层组合、强赎分层、低相关 sleeve、执行约束。

用法（仓库根）：
    python -m src.backtest.run_optimizations

说明：
    本脚本不是为了挑一个样本内最漂亮的参数，而是把用户提出的几个优化方向放到同一口径下
    做可复现对比。主对照是阶段 5 推荐版本：双低 + 到期过滤 + 缓冲带x2。
"""
from __future__ import annotations

import datetime as dt
import json

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.backtest.engine import run_backtest  # noqa: E402
from src.backtest.calendar import rebalance_dates  # noqa: E402
from src.backtest.loader import aligned_wides  # noqa: E402
from src.backtest.metrics import compute_metrics  # noqa: E402
from src.backtest.portfolio import CoverageGuard  # noqa: E402
from src.config import DATA_DIR, REPORTS_DIR, ensure_dirs  # noqa: E402
from src.strategy.downward import candidate_signal  # noqa: E402
from src.strategy.filters import build_filter_masks, combine  # noqa: E402
from src.strategy.signals import make_score  # noqa: E402

BASE = {"n_hold": 20, "freq": "W", "cost_bps": 20.0}
IS_END = "2022-12-31"
OOS_START = "2023-01-01"


def run() -> dict:
    ensure_dirs()
    today = dt.date.today().isoformat()
    raw_score, open_w, close_w = aligned_wides()
    idx, cols = close_w.index, close_w.columns
    raw_score = make_score("raw").reindex(index=idx, columns=cols)
    masks = build_filter_masks(raw_score)
    maturity = combine(masks, ["maturity"])
    liquidity = combine(masks, ["liquidity"])
    maturity_liq = maturity & liquidity

    panel = _panel()
    field = {c: _wide(panel, c, idx, cols) for c in
             ["bond_price", "premium_em_pct", "conv_value_em", "bond_floor"]}

    experiments = []
    navs = {}

    def add(label, result, group, note):
        row = _metrics_row(label, result, group, note)
        experiments.append(row)
        navs[label] = result.nav
        _print(row)

    # 0) 当前推荐版本。
    print("[optimizations] running experiments...")
    base = run_backtest(raw_score, open_w, close_w, eligible_wide=maturity, buffer_mult=2.0, **BASE)
    add("推荐基线：双低+到期+缓冲x2", base, "baseline", "当前推荐模拟盘版本。")

    # 1) 风险加权/反波动。
    vol60 = close_w.pct_change().rolling(60, min_periods=20).std()
    inv_vol_w = _topn_weight(raw_score, maturity, (1 / vol60.replace(0, pd.NA)).clip(upper=200), n=20)
    inv_vol = run_backtest(raw_score, open_w, close_w, eligible_wide=maturity,
                           target_weight_wide=inv_vol_w, **BASE)
    add("反波动加权 top20", inv_vol, "risk_weight",
        "按60日波动率倒数分配权重；暂未叠缓冲带。")

    # 2) 信号平滑。
    for window in (5, 10, 20):
        smoothed = raw_score.rolling(window, min_periods=max(3, window // 2)).mean()
        r = run_backtest(smoothed, open_w, close_w, eligible_wide=maturity,
                         buffer_mult=2.0, **BASE)
        add(f"双低分{window}日平滑+缓冲x2", r, "signal_smoothing",
            f"用{window}日均值替代单日双低分，目标是降低排名抖动。")

    # 3) 分层组合：核心双低 + 偏债防守 + 低溢价进攻。
    layered_w = _layered_weights(raw_score, maturity, field, core_n=12, defensive_n=8, aggressive_n=5)
    layered = run_backtest(raw_score, open_w, close_w, eligible_wide=maturity,
                           target_weight_wide=layered_w, **BASE)
    add("三层组合 core/def/aggr", layered, "layered",
        "60%双低核心、25%偏债防守、15%低溢价进攻；暂未叠缓冲带。")

    # 4) 强赎风险分层：不剔除，按风险加惩罚。
    redeem_score = raw_score.copy()
    conv = field["conv_value_em"]
    redeem_score = redeem_score + (conv >= 117).astype(float) * 20 + (conv >= 130).astype(float) * 30
    redeem = run_backtest(redeem_score, open_w, close_w, eligible_wide=maturity,
                          buffer_mult=2.0, **BASE)
    add("强赎风险分层惩罚+缓冲x2", redeem, "redeem_tier",
        "转股价值>=117加20分，>=130再加30分；不一刀切剔除。")

    # 5) 低相关 sleeve：70%双低核心 + 30%下修预判。
    down_score = candidate_signal().reindex(index=idx, columns=cols)
    sleeve_w = _sleeve_weights(raw_score, down_score, maturity, field, dl_n=14, dw_n=8)
    sleeve = run_backtest(raw_score, open_w, close_w, eligible_wide=maturity,
                          target_weight_wide=sleeve_w, **BASE)
    add("双低70%+下修30% sleeve", sleeve, "sleeve",
        "用低转股价值+债底健康做下修预判分散；暂未叠缓冲带。")

    # 6) 执行约束：到期 + 流动性过滤 + 缓冲带。
    exec_constrained = run_backtest(raw_score, open_w, close_w, eligible_wide=maturity_liq,
                                    buffer_mult=2.0, **BASE)
    add("到期+流动性过滤+缓冲x2", exec_constrained, "execution_constraint",
        "剔除20日成交额proxy后20%低流动性券。")

    _plot(navs, today)
    res = {"params": BASE, "is_end": IS_END, "oos_start": OOS_START,
           "experiments": experiments}
    _write_report(res, today)
    print(f"\n[optimizations] 报告：{REPORTS_DIR / f'optimizations_{today}.md'}")
    return res


def _panel() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "daily" / "double_low_panel.csv",
                       dtype={"bond_code": str}, parse_dates=["date"])


def _wide(panel: pd.DataFrame, value: str, idx, cols) -> pd.DataFrame:
    return panel.pivot_table(index="date", columns="bond_code", values=value).reindex(index=idx, columns=cols)


def _topn_weight(score: pd.DataFrame, eligible: pd.DataFrame, weight_raw: pd.DataFrame,
                 n: int, rebalance_freq: str = "W") -> pd.DataFrame:
    out = pd.DataFrame(0.0, index=score.index, columns=score.columns)
    guard = CoverageGuard()
    prev_row: pd.Series | None = None
    active_dates = set(rebalance_dates(pd.DatetimeIndex(score.index), rebalance_freq))
    for d in score.index:
        sc = score.loc[d]
        ok = eligible.loc[d].reindex(sc.index).fillna(False).astype(bool)
        ranked = sc[ok & sc.notna()]
        collapsed = guard.collapsed(int(ranked.notna().sum()))
        if d not in active_dates:
            if prev_row is not None:
                out.loc[d] = prev_row
            continue
        # 字段塌缩护栏：横截面骤降时沿用上一日权重行，不往塌缩池里重选
        if collapsed:
            if prev_row is not None:
                out.loc[d] = prev_row.where(ok, 0.0)
            continue
        target = list(ranked.sort_values().head(n).index)
        if not target:
            continue
        w = weight_raw.loc[d].reindex(target).replace([float("inf"), -float("inf")], pd.NA)
        if w.isna().all() or float(w.fillna(0).sum()) <= 0:
            w = pd.Series(1.0, index=target)
        w = w.fillna(w.median()).clip(lower=0.0)
        if float(w.sum()) <= 0:
            w = pd.Series(1.0, index=target)
        out.loc[d, target] = w / w.sum()
        prev_row = out.loc[d].copy()
    return out


def _rank_score(*parts: pd.DataFrame, weights: tuple[float, ...]) -> pd.DataFrame:
    out = pd.DataFrame(0.0, index=parts[0].index, columns=parts[0].columns)
    for p, w in zip(parts, weights, strict=True):
        out = out + p.rank(axis=1, pct=True) * w
    return out


def _layered_weights(raw_score, eligible, field, core_n, defensive_n, aggressive_n) -> pd.DataFrame:
    """三层组合权重，带字段塌缩护栏（与 run_drawdown 的缓冲版同构，2026-07-05 补齐）。"""
    out = pd.DataFrame(0.0, index=raw_score.index, columns=raw_score.columns)
    price = field["bond_price"]
    premium = field["premium_em_pct"]
    floor_gap = (price / field["bond_floor"] - 1).where(field["bond_floor"] > 0)
    defensive_score = _rank_score(price, premium, floor_gap, weights=(0.45, 0.30, 0.25))
    aggressive_score = _rank_score(premium, -field["conv_value_em"], weights=(0.65, 0.35))
    specs = [("core", raw_score, core_n, 0.60),
             ("def", defensive_score, defensive_n, 0.25),
             ("aggr", aggressive_score, aggressive_n, 0.15)]
    prev = {name: [] for name, *_ in specs}
    guards = {name: CoverageGuard() for name, *_ in specs}
    active_dates = set(rebalance_dates(pd.DatetimeIndex(raw_score.index), "W"))
    for d in raw_score.index:
        ok = eligible.loc[d].fillna(False).astype(bool)
        day_ranks = {}
        day_collapsed = {}
        for name, score, n, weight in specs:
            ranked = list(score.loc[d][ok].dropna().sort_values().index)
            day_ranks[name] = ranked
            day_collapsed[name] = guards[name].collapsed(len(ranked))
        if d not in active_dates:
            for name, _, _, weight in specs:
                _add_bucket(out, d, prev[name], weight)
        else:
            for name, _, n, weight in specs:
                if day_collapsed[name]:
                    prev[name] = [
                        code for code in prev[name] if bool(ok.get(code, False))
                    ]
                    _add_bucket(out, d, prev[name], weight)
                    continue
                sel = day_ranks[name][:n]
                prev[name] = sel
                _add_bucket(out, d, sel, weight)
        s = out.loc[d].sum()
        if s > 0:
            out.loc[d] = out.loc[d] / s
    return out


def _sleeve_weights(raw_score, down_score, eligible, field, dl_n, dw_n) -> pd.DataFrame:
    out = pd.DataFrame(0.0, index=raw_score.index, columns=raw_score.columns)
    floor_health = field["bond_price"] >= field["bond_floor"] * 0.90
    prev = {"dl": [], "dw": []}
    guards = {"dl": CoverageGuard(), "dw": CoverageGuard()}
    active_dates = set(rebalance_dates(pd.DatetimeIndex(raw_score.index), "W"))
    for d in raw_score.index:
        ok = eligible.loc[d].fillna(False).astype(bool)
        dl_ranked = list(raw_score.loc[d][ok].dropna().sort_values().index)
        dw_ok = ok & floor_health.loc[d].fillna(False)
        dw_ranked = list(down_score.loc[d][dw_ok].dropna().sort_values().index)
        specs = (("dl", dl_ranked, dl_n, 0.70),
                 ("dw", dw_ranked, dw_n, 0.30))
        day_collapsed = {
            name: guards[name].collapsed(len(ranked))
            for name, ranked, _, _ in specs
        }
        if d not in active_dates:
            for name, _, _, weight in specs:
                _add_bucket(out, d, prev[name], weight)
        else:
            for name, ranked, n, weight in specs:
                if day_collapsed[name]:
                    hard_ok = ok if name == "dl" else dw_ok
                    prev[name] = [
                        code for code in prev[name]
                        if bool(hard_ok.get(code, False))
                    ]
                    _add_bucket(out, d, prev[name], weight)
                    continue
                sel = ranked[:n]
                prev[name] = sel
                _add_bucket(out, d, sel, weight)
        s = out.loc[d].sum()
        if s > 0:
            out.loc[d] = out.loc[d] / s
    return out


def _add_bucket(out: pd.DataFrame, d, codes: list[str], weight: float) -> None:
    if not codes:
        return
    out.loc[d, codes] = out.loc[d, codes] + weight / len(codes)


def _metrics_row(label: str, result, group: str, note: str) -> dict:
    return {
        "label": label,
        "group": group,
        "note": note,
        "full": compute_metrics(result.nav, result.turnover),
        "is": compute_metrics(result.nav.loc[:IS_END]),
        "oos": compute_metrics(result.nav.loc[OOS_START:]),
        "annual_cost_pct": _annual_cost(result),
        "avg_holdings": round(float(result.holdings_count.mean()), 1),
    }


def _annual_cost(result) -> float:
    years = max((result.nav.index[-1] - result.nav.index[0]).days / 365.25, 1e-9)
    return round(float(result.cost.sum()) / years * 100, 2) if len(result.cost) else 0.0


def _print(row: dict) -> None:
    f = row["full"]
    o = row["oos"]
    line = (f"    {row['label']:26s} full CAGR {f['cagr_pct']:>6}% Sharpe {f['sharpe']:>5} "
            f"MDD {f['max_drawdown_pct']:>6}% | OOS CAGR {o['cagr_pct']:>6}% Sharpe {o['sharpe']:>5}")
    print(line.encode("ascii", "replace").decode())


def _plot(navs: dict[str, pd.Series], today: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, (label, nav) in enumerate(navs.items(), 1):
        (nav / nav.iloc[0]).plot(ax=ax, lw=1.2, label=f"v{i}: {_ascii_label(label)}")
    ax.axvline(pd.Timestamp(OOS_START), color="grey", ls="--", lw=1, alpha=0.7)
    ax.set_title("Strategy Optimization Experiments")
    ax.set_ylabel("Net Value (start=1.0)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / f"optimizations_nav_{today}.png", dpi=120)
    plt.close(fig)


def _metric_cell(m: dict) -> str:
    turn = m.get("annual_turnover_pct")
    turn_text = "" if turn is None else f"，换手 {turn}%"
    return f"CAGR {m['cagr_pct']}%，回撤 {m['max_drawdown_pct']}%，夏普 {m['sharpe']}{turn_text}"


def _ascii_label(label: str) -> str:
    mapping = {
        "推荐基线：双低+到期+缓冲x2": "baseline",
        "反波动加权 top20": "inv-vol",
        "双低分5日平滑+缓冲x2": "smooth5",
        "双低分10日平滑+缓冲x2": "smooth10",
        "双低分20日平滑+缓冲x2": "smooth20",
        "三层组合 core/def/aggr": "layered",
        "强赎风险分层惩罚+缓冲x2": "redeem-tier",
        "双低70%+下修30% sleeve": "downward-sleeve",
        "到期+流动性过滤+缓冲x2": "liquidity",
    }
    return mapping.get(label, label.encode("ascii", "ignore").decode() or "variant")


def _write_report(res: dict, today: str) -> None:
    lines = ["# 策略优化实验报告\n"]
    lines.append(f"回测口径：`{res['params']}`；样本内 ≤{res['is_end']}，样本外 ≥{res['oos_start']}。")
    lines.append("对照组为阶段 5 推荐版本：双低 + 到期过滤 + 缓冲带x2。")
    lines.append("每格为 `CAGR% | 最大回撤% | 夏普 | 年换手%`。\n")

    lines.append("## 结果总表")
    lines.append("| 方向 | 策略 | 全样本 | 样本内 IS | 样本外 OOS | 年化成本% | 说明 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for r in res["experiments"]:
        lines.append(f"| {r['group']} | {r['label']} | {_metric_cell(r['full'])} | "
                     f"{_metric_cell(r['is'])} | {_metric_cell(r['oos'])} | "
                     f"{r['annual_cost_pct']} | {r['note']} |")

    by_label = {r["label"]: r for r in res["experiments"]}
    base = by_label["推荐基线：双低+到期+缓冲x2"]["full"]
    lines.append("\n## 逐项说明")
    lines.append("- 反波动加权：若夏普和回撤没有明显优于推荐基线，就不能为了形式上更高级而采用。"
                 "它还没有叠缓冲带，换手和执行成本需要单独看。")
    lines.append("- 信号平滑：重点看 5/10/20 日平滑是否在不明显牺牲收益的情况下降低换手。"
                 "这类改动机制朴素，若有效，优先级高于复杂因子。")
    lines.append("- 分层组合：核心仓、防守仓、进攻仓能改善持仓结构，但如果 OOS 不明显优于基线，"
                 "只能作为展示性研究，不应直接替换。")
    lines.append("- 强赎分层：从“一刀切剔除”改成“接近强赎降排名”。如果结果仍弱，说明强赎更适合做"
                 "持仓监控和执行规则，而不是收益增强信号。")
    lines.append("- 低相关 sleeve：下修 sleeve 的价值在于分散，不在于单独高收益。若全样本或 OOS 夏普没有抬升，"
                 "说明当前简单下修篮子还不够，需要更细的下修概率模型。")
    lines.append("- 执行约束：流动性过滤可能牺牲收益，但能减少真实成交风险。实盘前要把它和模拟盘滑点日志一起看。")
    lines.append(f"\n推荐基线全样本：CAGR {base['cagr_pct']}%，最大回撤 {base['max_drawdown_pct']}%，"
                 f"夏普 {base['sharpe']}。优化方向只有在样本外和执行成本上同时站得住，才值得进入模拟盘。")

    report = "\n".join(lines)
    (REPORTS_DIR / f"optimizations_{today}.md").write_text(report, encoding="utf-8")
    (REPORTS_DIR / f"optimizations_{today}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    run()

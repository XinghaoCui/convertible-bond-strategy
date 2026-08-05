"""第二层优化实验：三层组合降换手、下修 sleeve 精细化、信号平滑辅助。

用法（仓库根）：
    python -m src.backtest.run_priority_optimizations

本轮只研究上一轮最值得继续的方向：
    1) 三层组合 + 降换手
    2) 下修 sleeve 精细化
    3) 信号平滑作为辅助降换手工具

评价标准：
    不能只看 20bp 全样本收益，必须同时看 OOS、换手、50bp 压力下的收益/夏普。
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
from src.strategy.downward import candidate_signal, cumulative_revisions_wide  # noqa: E402
from src.strategy.filters import build_filter_masks, combine  # noqa: E402
from src.strategy.signals import make_score  # noqa: E402

BASE = {"n_hold": 20, "freq": "W"}
IS_END = "2022-12-31"
OOS_START = "2023-01-01"


def run() -> dict:
    ensure_dirs()
    today = dt.date.today().isoformat()
    _, open_w, close_w = aligned_wides()
    idx, cols = close_w.index, close_w.columns
    raw_score = make_score("raw").reindex(index=idx, columns=cols)
    masks = build_filter_masks(raw_score)
    maturity = combine(masks, ["maturity"])
    panel = _panel()
    field = {c: _wide(panel, c, idx, cols) for c in
             ["bond_price", "premium_em_pct", "conv_value_em", "bond_floor", "n_downward_revisions"]}
    smooth20 = raw_score.rolling(20, min_periods=10).mean()
    down_raw = candidate_signal().reindex(index=idx, columns=cols)
    down_refined = _downward_refined_score(down_raw, field)

    variants: list[tuple[str, str, pd.DataFrame, pd.DataFrame | None, str]] = []
    variants.append(("baseline", "推荐基线：双低+到期+缓冲x2", raw_score, None,
                     "主对照，等权 top20，buffer_mult=2.0。"))
    variants.append(("layered_raw", "三层组合原版", raw_score,
                     _layered_weights(raw_score, maturity, field, 12, 8, 5),
                     "上一轮表现最好但换手过高的版本。"))
    variants.append(("layered_buffered", "三层组合+层内缓冲", raw_score,
                     _layered_weights_buffered(raw_score, maturity, field),
                     "各层保留仍在缓冲带内的旧持仓，目标是减少边际换仓。"))
    variants.append(("layered_monthly", "三层组合+月度调仓", raw_score,
                     _layered_weights(
                         raw_score, maturity, field, 12, 8, 5,
                         rebalance_freq="M",
                     ),
                     "用月度调仓控制换手。"))
    variants.append(("layered_smooth", "三层组合+20日平滑", smooth20,
                     _layered_weights(smooth20, maturity, field, 12, 8, 5),
                     "核心层使用平滑双低，观察是否降低噪声和换手。"))
    variants.append(("down_refined_20", "双低80%+精细下修20%", raw_score,
                     _sleeve_weights(raw_score, down_refined, maturity, field, dl_n=16, dw_n=6, dw_weight=0.20),
                     "下修 sleeve 降到 20%，并用复合下修信号替代单纯低转股价值。"))
    variants.append(("down_refined_30", "双低70%+精细下修30%", raw_score,
                     _sleeve_weights(raw_score, down_refined, maturity, field, dl_n=14, dw_n=8, dw_weight=0.30),
                     "下修 sleeve 维持 30%，但信号更严格。"))
    variants.append(("combo", "三层缓冲+精细下修20%", raw_score,
                     _combo_layered_down(raw_score, down_refined, maturity, field),
                     "把三层缓冲作为 80% 主体，再加 20% 精细下修 sleeve。"))
    variants.append(("smooth_baseline", "20日平滑基线+缓冲x2", smooth20, None,
                     "信号平滑单独作为降换手备选。"))

    rows, navs = [], {}
    print("[priority_optimizations] running experiments...")
    for key, label, score, weights, note in variants:
        freq = "M" if key == "layered_monthly" else "W"
        buffer_mult = 2.0 if weights is None else 1.0
        row = {"key": key, "label": label, "note": note, "freq": freq, "buffer_mult": buffer_mult}
        for cost in (20.0, 50.0):
            r = run_backtest(score, open_w, close_w, n_hold=20, freq=freq, cost_bps=cost,
                             eligible_wide=maturity, buffer_mult=buffer_mult,
                             target_weight_wide=weights)
            row[f"cost_{int(cost)}"] = _metrics_pack(r)
            if cost == 20.0:
                navs[label] = r.nav
        rows.append(row)
        _print(row)

    _plot(navs, today)
    res = {"params": {"n_hold": 20, "cost_bps_tested": [20.0, 50.0]},
           "is_end": IS_END, "oos_start": OOS_START, "variants": rows,
           "notes": _diagnostics(rows)}
    _write_report(res, today)
    print(f"\n[priority_optimizations] 报告：{REPORTS_DIR / f'priority_optimizations_{today}.md'}")
    return res


def _panel() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "daily" / "double_low_panel.csv",
                       dtype={"bond_code": str}, parse_dates=["date"])


def _wide(panel: pd.DataFrame, value: str, idx, cols) -> pd.DataFrame:
    return panel.pivot_table(index="date", columns="bond_code", values=value).reindex(index=idx, columns=cols)


def _rank_score(*parts: pd.DataFrame, weights: tuple[float, ...]) -> pd.DataFrame:
    out = pd.DataFrame(0.0, index=parts[0].index, columns=parts[0].columns)
    for p, w in zip(parts, weights, strict=True):
        out = out + p.rank(axis=1, pct=True) * w
    return out


def _layer_scores(raw_score, field):
    price = field["bond_price"]
    premium = field["premium_em_pct"]
    floor_gap = (price / field["bond_floor"] - 1).where(field["bond_floor"] > 0)
    defensive_score = _rank_score(price, premium, floor_gap, weights=(0.45, 0.30, 0.25))
    aggressive_score = _rank_score(premium, -field["conv_value_em"], weights=(0.65, 0.35))
    return raw_score, defensive_score, aggressive_score


def _layered_weights(raw_score, eligible, field, core_n, defensive_n, aggressive_n,
                     rebalance_freq: str = "W") -> pd.DataFrame:
    """无缓冲带的三层组合权重，但带字段塌缩护栏。

    def/aggr 层依赖 premium/floor/conv_value（东财价值序列，更新可能滞后价格面板），
    塌缩日该层候选池坍缩到个别新券、权重全砸上去。护栏与 _layered_weights_buffered
    同构：塌缩日该层维持上期选券不重选（2026-07-05 补齐，此前只有缓冲版有护栏）。
    """
    out = pd.DataFrame(0.0, index=raw_score.index, columns=raw_score.columns)
    core_score, defensive_score, aggressive_score = _layer_scores(raw_score, field)
    specs = [("core", core_score, core_n, 0.60),
             ("def", defensive_score, defensive_n, 0.25),
             ("aggr", aggressive_score, aggressive_n, 0.15)]
    prev = {name: [] for name, *_ in specs}
    guards = {name: CoverageGuard() for name, *_ in specs}
    active_dates = set(rebalance_dates(pd.DatetimeIndex(raw_score.index), rebalance_freq))
    for d in raw_score.index:
        ok = eligible.loc[d].fillna(False).astype(bool)
        for name, score, n, weight in specs:
            ranked = list(score.loc[d][ok].dropna().sort_values().index)
            collapsed = guards[name].collapsed(len(ranked))
            if d not in active_dates:
                _add_bucket(out, d, prev[name], weight)
                continue
            if collapsed:
                prev[name] = [code for code in prev[name] if bool(ok.get(code, False))]
                _add_bucket(out, d, prev[name], weight)
                continue
            sel = ranked[:n]
            prev[name] = sel
            _add_bucket(out, d, sel, weight)
        _normalize_row(out, d)
    return out


def _layered_weights_buffered(raw_score, eligible, field) -> pd.DataFrame:
    """委托给 run_drawdown_optimizations 的带字段塌缩护栏实现。

    本地旧副本没有护栏：premium/floor/conv_value 字段塌缩日（东财价值序列滞后
    价格面板约两周）def/aggr 层会坍缩成个别新券、单券超配。用当前数据重跑本脚本
    会中招，故 2026-07-03 起统一走护栏版，参数与旧副本一致（12/8/5，缓冲 x2）。
    """
    from src.backtest.run_drawdown_optimizations import (
        _layered_weights_buffered as _guarded)

    return _guarded(raw_score, eligible, field,
                    layer_weights=(0.60, 0.25, 0.15), counts=(12, 8, 5), buffer_mult=2.0)


def _downward_refined_score(down_raw, field) -> pd.DataFrame:
    price = field["bond_price"]
    floor = field["bond_floor"]
    floor_gap = (price / floor - 1).where(floor > 0)
    premium = field["premium_em_pct"]
    # 下修次数必须用因果口径（生效日 ≤ 当日的累计数）。面板列 n_downward_revisions
    # 是全历史常量，历史回测日能看到未来的下修次数（前视，2026-07-05 审查发现）。
    revisions = cumulative_revisions_wide(price.index, price.columns)
    # 越低越优：深度低转股价值 + 接近债底 + 溢价不过高 + 历史下修次数少。
    return _rank_score(down_raw, floor_gap, premium, revisions, weights=(0.45, 0.25, 0.20, 0.10))


def _sleeve_weights(raw_score, down_score, eligible, field, dl_n, dw_n, dw_weight,
                    rebalance_freq: str = "W") -> pd.DataFrame:
    out = pd.DataFrame(0.0, index=raw_score.index, columns=raw_score.columns)
    floor_health = field["bond_price"] >= field["bond_floor"] * 0.90
    dl_weight = 1.0 - dw_weight
    prev = {"dl": [], "dw": []}
    guards = {"dl": CoverageGuard(), "dw": CoverageGuard()}
    active_dates = set(rebalance_dates(pd.DatetimeIndex(raw_score.index), rebalance_freq))
    for d in raw_score.index:
        ok = eligible.loc[d].fillna(False).astype(bool)
        dl_ranked = list(raw_score.loc[d][ok].dropna().sort_values().index)
        dw_ok = ok & floor_health.loc[d].fillna(False)
        dw_ranked = list(down_score.loc[d][dw_ok].dropna().sort_values().index)
        for name, ranked, n, weight in (("dl", dl_ranked, dl_n, dl_weight),
                                        ("dw", dw_ranked, dw_n, dw_weight)):
            # 字段塌缩护栏：该篮子候选骤降到常态以下时维持上期选券
            collapsed = guards[name].collapsed(len(ranked))
            if d not in active_dates:
                _add_bucket(out, d, prev[name], weight)
                continue
            if collapsed:
                hard_ok = ok if name == "dl" else dw_ok
                prev[name] = [
                    code for code in prev[name] if bool(hard_ok.get(code, False))
                ]
                _add_bucket(out, d, prev[name], weight)
                continue
            sel = ranked[:n]
            prev[name] = sel
            _add_bucket(out, d, sel, weight)
        _normalize_row(out, d)
    return out


def _combo_layered_down(raw_score, down_score, eligible, field) -> pd.DataFrame:
    layered = _layered_weights_buffered(raw_score, eligible, field)
    down = _sleeve_weights(raw_score, down_score, eligible, field, dl_n=16, dw_n=6, dw_weight=0.20)
    out = layered * 0.80 + down * 0.20
    s = out.sum(axis=1).replace(0, pd.NA)
    return out.div(s, axis=0).fillna(0.0)


def _add_bucket(out: pd.DataFrame, d, codes: list[str], weight: float) -> None:
    if codes:
        out.loc[d, codes] = out.loc[d, codes] + weight / len(codes)


def _normalize_row(out: pd.DataFrame, d) -> None:
    s = out.loc[d].sum()
    if s > 0:
        out.loc[d] = out.loc[d] / s


def _metrics_pack(result) -> dict:
    return {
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
    c20 = row["cost_20"]["full"]
    c50 = row["cost_50"]["full"]
    oos = row["cost_20"]["oos"]
    line = (f"    {row['label']:24s} 20bp CAGR {c20['cagr_pct']:>6}% Sharpe {c20['sharpe']:>5} "
            f"turn {c20.get('annual_turnover_pct')}% | OOS {oos['cagr_pct']:>6}%/{oos['sharpe']:>4} "
            f"| 50bp CAGR {c50['cagr_pct']:>6}% Sharpe {c50['sharpe']:>5}")
    print(line.encode("ascii", "replace").decode())


def _plot(navs: dict[str, pd.Series], today: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, (label, nav) in enumerate(navs.items(), 1):
        (nav / nav.iloc[0]).plot(ax=ax, lw=1.2, label=f"v{i}")
    ax.axvline(pd.Timestamp(OOS_START), color="grey", ls="--", lw=1, alpha=0.7)
    ax.set_title("Priority Optimization Experiments")
    ax.set_ylabel("Net Value (start=1.0)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / f"priority_optimizations_nav_{today}.png", dpi=120)
    plt.close(fig)


def _cell(m: dict) -> str:
    turn = m.get("annual_turnover_pct")
    t = "" if turn is None else f"，换手 {turn}%"
    return f"CAGR {m['cagr_pct']}%，回撤 {m['max_drawdown_pct']}%，夏普 {m['sharpe']}{t}"


def _diagnostics(rows: list[dict]) -> list[str]:
    notes = []
    by_key = {r["key"]: r for r in rows}
    base_full = by_key["baseline"]["cost_20"]["full"]
    base_oos = by_key["baseline"]["cost_20"]["oos"]
    layered = by_key["layered_raw"]["cost_20"]["full"]
    lb = by_key["layered_buffered"]["cost_20"]["full"]
    if layered.get("annual_turnover_pct", 0) > 1000 and lb.get("annual_turnover_pct", 0) < layered.get("annual_turnover_pct", 0):
        notes.append("层内缓冲确实能压低三层组合换手，但需要看收益是否被同步削弱。")
    for k in ("down_refined_20", "down_refined_30"):
        oos = by_key[k]["cost_20"]["oos"]
        if oos["sharpe"] > base_oos["sharpe"]:
            notes.append(f"{by_key[k]['label']} 的 OOS 夏普高于主策略，提示下修 sleeve 仍有分散价值。")
    if lb["sharpe"] > base_full["sharpe"]:
        # 观察文案全部动态取数：旧版把"50bp 下 OOS 仍强、IS 明显弱"写死在字符串里，
        # 触发条件却只检查 20bp 全样本夏普，换数据重跑会打印未经验证的断言
        lb_oos50 = by_key["layered_buffered"]["cost_50"]["oos"]
        lb_is = by_key["layered_buffered"]["cost_20"]["is"]
        base_is = by_key["baseline"]["cost_20"]["is"]
        notes.append(f"三层缓冲版全样本夏普 {lb['sharpe']} 超过主策略 {base_full['sharpe']}；"
                     f"50bp OOS 夏普 {lb_oos50['sharpe']}，IS 夏普 {lb_is['sharpe']}"
                     f"（主策略 IS {base_is['sharpe']}），IS/OOS 分段差异需自行对照防 regime 偏差。")
    return notes


def _write_report(res: dict, today: str) -> None:
    lines = ["# 第二层策略优化实验\n"]
    lines.append(f"样本内 ≤{res['is_end']}，样本外 ≥{res['oos_start']}。")
    lines.append("本轮只测试三类优先方向：三层组合降换手、下修 sleeve 精细化、信号平滑辅助。")
    lines.append("每个版本同时跑 20bp 与 50bp，避免只挑低成本下的漂亮结果。\n")

    for cost in (20, 50):
        lines.append(f"## {cost}bp 成本结果")
        lines.append("| 策略 | 频率 | 全样本 | 样本内 IS | 样本外 OOS | 年化成本% | 说明 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for r in res["variants"]:
            m = r[f"cost_{cost}"]
            lines.append(f"| {r['label']} | {r['freq']} | {_cell(m['full'])} | {_cell(m['is'])} | "
                         f"{_cell(m['oos'])} | {m['annual_cost_pct']} | {r['note']} |")
        lines.append("")

    lines.append("## 观察")
    if res.get("notes"):
        for n in res["notes"]:
            lines.append(f"- {n}")
    else:
        lines.append("- 没有出现足以直接替换主策略的异常强结果。")
    lines.append("- 判断顺序：先看 OOS，再看 50bp，再看换手。只在 20bp 全样本好看但换手失控的版本，不进入模拟盘。")

    report = "\n".join(lines)
    (REPORTS_DIR / f"priority_optimizations_{today}.md").write_text(report, encoding="utf-8")
    (REPORTS_DIR / f"priority_optimizations_{today}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    run()

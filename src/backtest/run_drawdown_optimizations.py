"""第三层优化实验：同时关注回撤和收益。

用法（仓库根）：
    python -m src.backtest.run_drawdown_optimizations

背景：
    老板反馈主策略回撤偏大。本轮不再只追收益，而是测试能否在收益不过度牺牲的情况下
    压低最大回撤。重点围绕第二层最强候选（三层组合+层内缓冲）继续优化。
"""
from __future__ import annotations

import datetime as dt
import json

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.backtest.benchmark import load_cbond_index  # noqa: E402
from src.backtest.engine import run_backtest  # noqa: E402
from src.backtest.loader import aligned_wides  # noqa: E402
from src.backtest.metrics import TRADING_DAYS, compute_metrics  # noqa: E402
from src.backtest.portfolio import combine_weights, topn_weights  # noqa: E402
from src.config import DATA_DIR, REPORTS_DIR, ensure_dirs  # noqa: E402
from src.strategy.filters import build_filter_masks, combine  # noqa: E402
from src.strategy.signals import make_score  # noqa: E402
from src.strategy.timing import exposure_from_trend  # noqa: E402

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
             ["bond_price", "premium_em_pct", "conv_value_em", "bond_floor"]}
    bench = load_cbond_index()

    base_navs = _base_navs(raw_score, open_w, close_w, maturity, field)
    layered_w = base_navs["layered_weights"]
    rows, navs = [], {}

    def add(label: str, group: str, nav20: pd.Series, nav50: pd.Series,
            turnover20: pd.Series | None, turnover50: pd.Series | None, note: str) -> None:
        row = {
            "label": label,
            "group": group,
            "note": note,
            "cost_20": _pack(nav20, turnover20),
            "cost_50": _pack(nav50, turnover50),
        }
        rows.append(row)
        navs[label] = nav20
        _print(row)

    print("[drawdown_optimizations] running experiments...")

    add("主策略：双低+到期+缓冲x2", "baseline",
        base_navs["baseline20"].nav, base_navs["baseline50"].nav,
        base_navs["baseline20"].turnover, base_navs["baseline50"].turnover,
        "当前主策略，对照组。")

    layered20, layered50 = base_navs["layered20"], base_navs["layered50"]
    add("候选：三层组合+层内缓冲", "candidate",
        layered20.nav, layered50.nav, layered20.turnover, layered50.turnover,
        "第二层最强候选，但 IS 弱、OOS 强，需要继续稳健性检查。")

    # 1) 市场温度降仓：用中证转债指数趋势控制整体仓位。
    if bench is not None:
        for ma, low in ((60, 0.70), (100, 0.70), (60, 0.50), (100, 0.50)):
            exp = exposure_from_trend(bench, layered20.nav.index, ma_window=ma, low_exposure=low)
            w = _apply_exposure(layered_w, exp)
            r20 = run_backtest(raw_score, open_w, close_w, n_hold=20, freq="W", cost_bps=20.0,
                               eligible_wide=maturity, target_weight_wide=w)
            r50 = run_backtest(raw_score, open_w, close_w, n_hold=20, freq="W", cost_bps=50.0,
                               eligible_wide=maturity, target_weight_wide=w)
            add(f"三层缓冲+市场温度MA{ma}降至{int(low*100)}%", "market_timing",
                r20.nav, r50.nav, r20.turnover, r50.turnover,
                "基准跌破均线时降低整体仓位，剩余保留现金，降仓/回补成本计入引擎。")

    # 2) 防守层加权：提高偏债防守层权重。
    defensive_specs = [
        ("防守加权50/35/15", (0.50, 0.35, 0.15), (12, 8, 5)),
        ("防守加权45/40/15", (0.45, 0.40, 0.15), (12, 10, 5)),
        ("防守加权50/40/10", (0.50, 0.40, 0.10), (12, 10, 4)),
    ]
    for label, weights, counts in defensive_specs:
        w = _layered_weights_buffered(raw_score, maturity, field, layer_weights=weights, counts=counts)
        r20 = run_backtest(raw_score, open_w, close_w, n_hold=20, freq="W", cost_bps=20.0,
                           eligible_wide=maturity, target_weight_wide=w)
        r50 = run_backtest(raw_score, open_w, close_w, n_hold=20, freq="W", cost_bps=50.0,
                           eligible_wide=maturity, target_weight_wide=w)
        add(f"三层缓冲+{label}", "defensive_weight", r20.nav, r50.nav, r20.turnover, r50.turnover,
            "提高偏债防守层，观察能否压回撤。")

    # 3) 提高分散度：扩大各层持仓数量。
    for label, counts in (("分散N约34", (18, 10, 6)), ("分散N约44", (24, 12, 8))):
        w = _layered_weights_buffered(raw_score, maturity, field, layer_weights=(0.60, 0.25, 0.15), counts=counts)
        r20 = run_backtest(raw_score, open_w, close_w, n_hold=20, freq="W", cost_bps=20.0,
                           eligible_wide=maturity, target_weight_wide=w)
        r50 = run_backtest(raw_score, open_w, close_w, n_hold=20, freq="W", cost_bps=50.0,
                           eligible_wide=maturity, target_weight_wide=w)
        add(f"三层缓冲+{label}", "diversification", r20.nav, r50.nav, r20.turnover, r50.turnover,
            "扩大持仓数量，降低单券冲击。")

    # 4) 双策略组合：主策略 + 三层缓冲。合成一张逐日目标权重表后走【同一引擎】执行一次，
    #    不再用两条净值的日收益事后混合（那会绕过引擎的真实成交/费用/现金口径）。
    base_w = topn_weights(
        raw_score, maturity, n=20, buffer_mult=2.0, rebalance_freq="W",
        execution_open_wide=open_w,
    )
    for w_layer in (0.50, 0.70):
        w_combo = combine_weights([base_w, layered_w], [1.0 - w_layer, w_layer])
        r20 = run_backtest(raw_score, open_w, close_w, n_hold=20, freq="W", cost_bps=20.0,
                           eligible_wide=maturity, target_weight_wide=w_combo)
        r50 = run_backtest(raw_score, open_w, close_w, n_hold=20, freq="W", cost_bps=50.0,
                           eligible_wide=maturity, target_weight_wide=w_combo)
        add(f"双策略组合：主{int((1-w_layer)*100)}%+三层{int(w_layer*100)}%", "blend",
            r20.nav, r50.nav, r20.turnover, r50.turnover,
            "主策略和三层缓冲合并为同一组合权重，经统一引擎执行，检验路径分散。")

    # 5) 波动率目标仓位：策略自身波动升高时降仓。
    for target_vol, floor in ((0.14, 0.50), (0.16, 0.60), (0.18, 0.60)):
        exp20 = _vol_target_exposure(layered20.nav, target_vol=target_vol, floor=floor)
        exp50 = _vol_target_exposure(layered50.nav, target_vol=target_vol, floor=floor)
        w20 = _apply_exposure(layered_w, exp20)
        w50 = _apply_exposure(layered_w, exp50)
        r20 = run_backtest(raw_score, open_w, close_w, n_hold=20, freq="W", cost_bps=20.0,
                           eligible_wide=maturity, target_weight_wide=w20)
        r50 = run_backtest(raw_score, open_w, close_w, n_hold=20, freq="W", cost_bps=50.0,
                           eligible_wide=maturity, target_weight_wide=w50)
        add(f"三层缓冲+波动目标{int(target_vol*100)}%", "vol_target",
            r20.nav, r50.nav, r20.turnover, r50.turnover,
            "20日实现波动超过目标时降仓。")

    # 6) 价格上限软约束。
    for label, tiers in (
        ("价格软约束A", ((130, 0.70), (140, 0.50), (150, 0.30))),
        ("价格软约束B", ((125, 0.70), (135, 0.50), (145, 0.30))),
    ):
        w = _price_soft_cap(
            _layered_weights_buffered(raw_score, maturity, field),
            field["bond_price"],
            tiers,
        )
        r20 = run_backtest(raw_score, open_w, close_w, n_hold=20, freq="W", cost_bps=20.0,
                           eligible_wide=maturity, target_weight_wide=w)
        r50 = run_backtest(raw_score, open_w, close_w, n_hold=20, freq="W", cost_bps=50.0,
                           eligible_wide=maturity, target_weight_wide=w)
        add(f"三层缓冲+{label}", "price_soft_cap", r20.nav, r50.nav, r20.turnover, r50.turnover,
            "高价券不剔除，只降低权重。")

    # 7) 策略自身回撤风险预算。
    for dd1, exp1, dd2, exp2 in ((0.08, 0.70, 0.12, 0.50), (0.10, 0.70, 0.15, 0.50)):
        exp20 = _drawdown_budget_exposure(layered20.nav, dd1, exp1, dd2, exp2)
        exp50 = _drawdown_budget_exposure(layered50.nav, dd1, exp1, dd2, exp2)
        w20 = _apply_exposure(layered_w, exp20)
        w50 = _apply_exposure(layered_w, exp50)
        r20 = run_backtest(raw_score, open_w, close_w, n_hold=20, freq="W", cost_bps=20.0,
                           eligible_wide=maturity, target_weight_wide=w20)
        r50 = run_backtest(raw_score, open_w, close_w, n_hold=20, freq="W", cost_bps=50.0,
                           eligible_wide=maturity, target_weight_wide=w50)
        add(f"三层缓冲+回撤预算{int(dd1*100)}/{int(dd2*100)}", "drawdown_budget",
            r20.nav, r50.nav, r20.turnover, r50.turnover,
            "策略自身回撤超过阈值时降仓，信号滞后一日。")

    _plot(navs, today)
    res = {
        "params": {"cost_bps_tested": [20.0, 50.0], "is_end": IS_END, "oos_start": OOS_START},
        "variants": rows,
        "notes": _diagnostics(rows),
    }
    _write_report(res, today)
    print(f"\n[drawdown_optimizations] 报告：{REPORTS_DIR / f'drawdown_optimizations_{today}.md'}")
    return res


def _base_navs(raw_score, open_w, close_w, maturity, field) -> dict:
    layered_w = _layered_weights_buffered(raw_score, maturity, field)
    return {
        "layered_weights": layered_w,
        "baseline20": run_backtest(raw_score, open_w, close_w, n_hold=20, freq="W", cost_bps=20.0,
                                  eligible_wide=maturity, buffer_mult=2.0),
        "baseline50": run_backtest(raw_score, open_w, close_w, n_hold=20, freq="W", cost_bps=50.0,
                                  eligible_wide=maturity, buffer_mult=2.0),
        "layered20": run_backtest(raw_score, open_w, close_w, n_hold=20, freq="W", cost_bps=20.0,
                                 eligible_wide=maturity, target_weight_wide=layered_w),
        "layered50": run_backtest(raw_score, open_w, close_w, n_hold=20, freq="W", cost_bps=50.0,
                                 eligible_wide=maturity, target_weight_wide=layered_w),
    }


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


def _layered_weights_buffered(
    raw_score,
    eligible,
    field,
    layer_weights: tuple[float, float, float] = (0.60, 0.25, 0.15),
    counts: tuple[int, int, int] = (12, 8, 5),
    buffer_mult: float = 2.0,
    coverage_floor: float = 0.6,
    rebalance_freq: str = "W",
) -> pd.DataFrame:
    """三层组合权重（core 双低 / def 债性 / aggr 弹性），各层带降换手缓冲带。

    字段塌缩护栏：def/aggr 层依赖 premium/floor/conv_value（东财价值序列，更新滞后
    价格面板约两周）。字段塌缩日 dropna 后该层候选池坍缩成个别新券，权重全砸上去 →
    单券超配假信号（实测 layered_vol18_floor70 新券 123271 单券 37%）。护栏：某层某日
    有效券数骤降到近 20 日常态的 coverage_floor 倍以下时，维持该层上期持仓不重选。
    """
    from collections import deque

    out = pd.DataFrame(0.0, index=raw_score.index, columns=raw_score.columns)
    core_score, defensive_score, aggressive_score = _layer_scores(raw_score, field)
    prev = {"core": [], "def": [], "aggr": []}
    recent = {"core": deque(maxlen=20), "def": deque(maxlen=20), "aggr": deque(maxlen=20)}
    from src.backtest.calendar import rebalance_dates
    active_dates = set(rebalance_dates(pd.DatetimeIndex(raw_score.index), rebalance_freq))
    specs = [
        ("core", core_score, counts[0], int(round(counts[0] * buffer_mult)), layer_weights[0]),
        ("def", defensive_score, counts[1], int(round(counts[1] * buffer_mult)), layer_weights[1]),
        ("aggr", aggressive_score, counts[2], int(round(counts[2] * buffer_mult)), layer_weights[2]),
    ]
    for d in raw_score.index:
        ok = eligible.loc[d].fillna(False).astype(bool)
        for name, score, n, band_n, weight in specs:
            ranked = list(score.loc[d][ok].dropna().sort_values().index)
            # 字段塌缩护栏：该层有效券数远低于近期常态 → 维持上期持仓，不塌缩选券
            collapsed = False
            if coverage_floor > 0 and recent[name] and prev[name]:
                norm = pd.Series(recent[name]).median()
                if len(ranked) < norm * coverage_floor:
                    collapsed = True
            if d not in active_dates:
                _add_bucket(out, d, prev[name], weight)
                continue
            if collapsed:
                prev[name] = [code for code in prev[name] if bool(ok.get(code, False))]
                _add_bucket(out, d, prev[name], weight)
                continue  # 稀疏计数不污染常态基线，但硬过滤仍立即生效
            recent[name].append(len(ranked))
            band = set(ranked[:band_n])
            kept = [c for c in prev[name] if c in band]
            target = kept[:n]
            for c in ranked:
                if len(target) >= n:
                    break
                if c not in target:
                    target.append(c)
            prev[name] = target
            _add_bucket(out, d, target, weight)
        _normalize_row(out, d)
    return out


def _price_soft_cap(weights: pd.DataFrame, price: pd.DataFrame, tiers: tuple[tuple[int, float], ...]) -> pd.DataFrame:
    out = weights.copy()
    mult = pd.DataFrame(1.0, index=weights.index, columns=weights.columns)
    for threshold, m in tiers:
        mult = mult.mask(price >= threshold, m)
    out = out * mult
    s = out.sum(axis=1).replace(0, pd.NA)
    return out.div(s, axis=0).fillna(0.0)


def _apply_exposure(weights: pd.DataFrame, exposure: pd.Series) -> pd.DataFrame:
    exp = exposure.reindex(weights.index).ffill().fillna(1.0).clip(lower=0.0, upper=1.0)
    return weights.mul(exp, axis=0).fillna(0.0)


def _vol_target_exposure(nav: pd.Series, target_vol: float, floor: float) -> pd.Series:
    ret = nav.pct_change()
    vol20 = ret.rolling(20, min_periods=10).std() * (TRADING_DAYS ** 0.5)
    exp = (target_vol / vol20).clip(lower=floor, upper=1.0)
    return exp.shift(1).reindex(nav.index).fillna(1.0)


def _drawdown_budget_exposure(nav: pd.Series, dd1: float, exp1: float, dd2: float, exp2: float) -> pd.Series:
    dd = (nav / nav.cummax() - 1).abs()
    exp = pd.Series(1.0, index=nav.index)
    exp[dd >= dd1] = exp1
    exp[dd >= dd2] = exp2
    return exp.shift(1).reindex(nav.index).fillna(1.0)


def _add_bucket(out: pd.DataFrame, d, codes: list[str], weight: float) -> None:
    if codes:
        out.loc[d, codes] = out.loc[d, codes] + weight / len(codes)


def _normalize_row(out: pd.DataFrame, d) -> None:
    s = out.loc[d].sum()
    if s > 0:
        out.loc[d] = out.loc[d] / s


def _pack(nav: pd.Series, turnover: pd.Series | None) -> dict:
    return {
        "full": compute_metrics(nav, turnover),
        "is": compute_metrics(nav.loc[:IS_END]),
        "oos": compute_metrics(nav.loc[OOS_START:]),
    }


def _print(row: dict) -> None:
    c20 = row["cost_20"]["full"]
    c50 = row["cost_50"]["full"]
    line = (f"    {row['label']:28s} 20bp CAGR {c20['cagr_pct']:>6}% MDD {c20['max_drawdown_pct']:>6}% "
            f"Sharpe {c20['sharpe']:>5} | 50bp CAGR {c50['cagr_pct']:>6}% MDD {c50['max_drawdown_pct']:>6}%")
    print(line.encode("ascii", "replace").decode())


def _diagnostics(rows: list[dict]) -> list[str]:
    by_label = {r["label"]: r for r in rows}
    base = by_label["主策略：双低+到期+缓冲x2"]["cost_20"]["full"]
    # 50bp 的比较必须对 50bp 的基准：旧写法拿变体 50bp 指标对比基线/候选的
    # 20bp 指标，生成的"50bp 下仍有较好收益"是跨口径错话
    base50 = by_label["主策略：双低+到期+缓冲x2"]["cost_50"]["full"]
    candidate50 = by_label["候选：三层组合+层内缓冲"]["cost_50"]["full"]
    notes = []
    for r in rows:
        f = r["cost_20"]["full"]
        o = r["cost_20"]["oos"]
        f50 = r["cost_50"]["full"]
        if f["cagr_pct"] >= base["cagr_pct"] and f["max_drawdown_pct"] > base["max_drawdown_pct"]:
            notes.append(f"{r['label']} 同时提高全样本收益并降低全样本回撤。")
        if o["cagr_pct"] >= 12 and o["max_drawdown_pct"] > -18:
            notes.append(f"{r['label']} 的 OOS 收益和回撤都较强，值得进入候选。")
        if f50["cagr_pct"] >= base50["cagr_pct"] and f50["max_drawdown_pct"] > candidate50["max_drawdown_pct"]:
            notes.append(f"{r['label']} 在 50bp 下仍有较好收益且回撤不深。")
    return list(dict.fromkeys(notes))


def _plot(navs: dict[str, pd.Series], today: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, (label, nav) in enumerate(navs.items(), 1):
        (nav / nav.iloc[0]).plot(ax=ax, lw=1.1, label=f"v{i}")
    ax.axvline(pd.Timestamp(OOS_START), color="grey", ls="--", lw=1, alpha=0.7)
    ax.set_title("Drawdown Optimization Experiments")
    ax.set_ylabel("Net Value (start=1.0)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / f"drawdown_optimizations_nav_{today}.png", dpi=120)
    plt.close(fig)


def _cell(m: dict) -> str:
    turn = m.get("annual_turnover_pct")
    t = "" if turn is None else f"，换手 {turn}%"
    return f"CAGR {m['cagr_pct']}%，回撤 {m['max_drawdown_pct']}%，夏普 {m['sharpe']}{t}"


def _write_report(res: dict, today: str) -> None:
    lines = ["# 第三层优化实验：收益与回撤\n"]
    lines.append("目标：回应“主策略回撤偏大”的问题，在不明显牺牲收益的前提下压低回撤。")
    lines.append(f"样本内 ≤{IS_END}，样本外 ≥{OOS_START}；每个版本跑 20bp 与 50bp。\n")
    for cost in (20, 50):
        lines.append(f"## {cost}bp 成本结果")
        lines.append("| 方向 | 策略 | 全样本 | 样本内 IS | 样本外 OOS | 说明 |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for r in res["variants"]:
            m = r[f"cost_{cost}"]
            lines.append(f"| {r['group']} | {r['label']} | {_cell(m['full'])} | {_cell(m['is'])} | "
                         f"{_cell(m['oos'])} | {r['note']} |")
        lines.append("")
    lines.append("## 观察")
    for n in res["notes"] or ["没有出现可直接替换主策略的稳定结果。"]:
        lines.append(f"- {n}")
    report = "\n".join(lines)
    (REPORTS_DIR / f"drawdown_optimizations_{today}.md").write_text(report, encoding="utf-8")
    (REPORTS_DIR / f"drawdown_optimizations_{today}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    run()

"""参数稳健性检查：MA 降仓与波动目标。

用法（仓库根）：
    python -m src.backtest.run_robustness

本脚本承接第三层收益/回撤优化，不再寻找新花样，而是检查两个已有候选：
    1) 三层组合 + 层内缓冲 + 市场温度降仓
    2) 三层组合 + 层内缓冲 + 波动目标仓位

每个参数同时跑 20bp、50bp、流动性分档 30/50/80bp。降仓通过目标权重乘以
曝光比例实现，因此调仓和降仓本身都会进入成本统计。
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
from src.backtest.run_drawdown_optimizations import _layered_weights_buffered  # noqa: E402
from src.backtest.run_execution import _liquidity_cost_bps  # noqa: E402
from src.config import DATA_DIR, REPORTS_DIR, ensure_dirs  # noqa: E402
from src.strategy.filters import build_filter_masks, combine  # noqa: E402
from src.strategy.signals import make_score  # noqa: E402
from src.strategy.timing import exposure_from_trend  # noqa: E402

IS_END = "2022-12-31"
OOS_START = "2023-01-01"
MA_WINDOWS = [40, 60, 80, 100]
MA_EXPOSURES = [0.60, 0.70, 0.80]
VOL_TARGETS = [0.12, 0.14, 0.16, 0.18]
VOL_FLOORS = [0.50, 0.60, 0.70]


def run() -> dict:
    ensure_dirs()
    today = dt.date.today().isoformat()
    _, open_w, close_w = aligned_wides()
    idx, cols = close_w.index, close_w.columns
    raw_score = make_score("raw").reindex(index=idx, columns=cols)
    masks = build_filter_masks(raw_score)
    maturity = combine(masks, ["maturity"])
    field = _field(idx, cols)
    layered_w = _layered_weights_buffered(raw_score, maturity, field)
    dyn_cost = _liquidity_cost_bps(idx, cols)
    bench = load_cbond_index()

    rows: list[dict] = []
    print("[robustness] running baseline and candidate...")
    rows.append(_eval_variant("baseline_buffer", "主策略：双低+到期+缓冲x2", "baseline",
                              raw_score, open_w, close_w, maturity, dyn_cost,
                              buffer_mult=2.0, note="当前稳健主线。"))
    layered = _eval_variant("layered_buffered", "三层组合+层内缓冲", "candidate",
                            raw_score, open_w, close_w, maturity, dyn_cost,
                            target_weight_wide=layered_w, note="收益候选，对照所有降仓版本。")
    rows.append(layered)

    base_result_20 = layered["_results"]["fixed20"]
    if bench is not None:
        print("[robustness] scanning MA overlays...")
        for ma in MA_WINDOWS:
            for low in MA_EXPOSURES:
                exp = exposure_from_trend(bench, idx, ma_window=ma, low_exposure=low)
                w = _apply_exposure(layered_w, exp)
                rows.append(_eval_variant(
                    f"ma{ma}_exp{int(low * 100)}",
                    f"三层缓冲+MA{ma}降至{int(low * 100)}%",
                    "ma",
                    raw_score, open_w, close_w, maturity, dyn_cost,
                    target_weight_wide=w,
                    note="中证转债指数跌破均线时降低整体仓位。",
                ))
    else:
        print("[robustness] benchmark missing, skip MA overlays.")

    print("[robustness] scanning volatility targets...")
    for target in VOL_TARGETS:
        for floor in VOL_FLOORS:
            exp = _vol_target_exposure(base_result_20.nav, target_vol=target, floor=floor)
            w = _apply_exposure(layered_w, exp)
            rows.append(_eval_variant(
                f"vol{int(target * 100)}_floor{int(floor * 100)}",
                f"三层缓冲+波动目标{int(target * 100)}%/底仓{int(floor * 100)}%",
                "vol",
                raw_score, open_w, close_w, maturity, dyn_cost,
                target_weight_wide=w,
                note="20日实现波动超过目标时降低整体仓位。",
            ))

    for r in rows:
        r.pop("_results", None)
        _print_row(r)

    res = {
        "params": {
            "is_end": IS_END,
            "oos_start": OOS_START,
            "ma_windows": MA_WINDOWS,
            "ma_exposures": MA_EXPOSURES,
            "vol_targets": VOL_TARGETS,
            "vol_floors": VOL_FLOORS,
            "cost_models": ["20bp fixed", "50bp fixed", "30/50/80bp dynamic"],
        },
        "variants": rows,
        "notes": _diagnostics(rows),
    }
    _plot_scatter(rows, today)
    _plot_heatmaps(rows, today)
    _write_report(res, today)
    print(f"\n[robustness] 报告：{REPORTS_DIR / f'robustness_{today}.md'}")
    return res


def _field(idx, cols) -> dict[str, pd.DataFrame]:
    panel = pd.read_csv(DATA_DIR / "daily" / "double_low_panel.csv",
                        dtype={"bond_code": str}, parse_dates=["date"])
    return {
        c: panel.pivot_table(index="date", columns="bond_code", values=c).reindex(index=idx, columns=cols)
        for c in ["bond_price", "premium_em_pct", "conv_value_em", "bond_floor"]
    }


def _apply_exposure(weights: pd.DataFrame, exposure: pd.Series) -> pd.DataFrame:
    exp = exposure.reindex(weights.index).ffill().fillna(1.0).clip(lower=0.0, upper=1.0)
    return weights.mul(exp, axis=0).fillna(0.0)


def _vol_target_exposure(nav: pd.Series, target_vol: float, floor: float) -> pd.Series:
    ret = nav.pct_change()
    vol20 = ret.rolling(20, min_periods=10).std() * (TRADING_DAYS ** 0.5)
    exp = (target_vol / vol20).clip(lower=floor, upper=1.0)
    return exp.shift(1).reindex(nav.index).fillna(1.0)


def _eval_variant(label_key: str, label: str, group: str, score, open_w, close_w, eligible, dyn_cost,
                  buffer_mult: float = 1.0, target_weight_wide: pd.DataFrame | None = None,
                  note: str = "") -> dict:
    common = {
        "n_hold": 20,
        "freq": "W",
        "eligible_wide": eligible,
        "buffer_mult": buffer_mult,
        "target_weight_wide": target_weight_wide,
    }
    r20 = run_backtest(score, open_w, close_w, cost_bps=20.0, **common)
    r50 = run_backtest(score, open_w, close_w, cost_bps=50.0, **common)
    rdyn = run_backtest(score, open_w, close_w, cost_bps=50.0, cost_bps_wide=dyn_cost, **common)
    return {
        "key": label_key,
        "label": label,
        "group": group,
        "note": note,
        "cost_20": _pack(r20, target_weight_wide),
        "cost_50": _pack(r50, target_weight_wide),
        "cost_dynamic": _pack(rdyn, target_weight_wide),
        "_results": {"fixed20": r20, "fixed50": r50, "dynamic": rdyn},
    }


def _pack(result, target_weight_wide: pd.DataFrame | None) -> dict:
    return {
        "full": compute_metrics(result.nav, result.turnover),
        "is": compute_metrics(result.nav.loc[:IS_END]),
        "oos": compute_metrics(result.nav.loc[OOS_START:]),
        "annual_cost_pct": _annual_cost(result),
        "avg_holdings": round(float(result.holdings_count.mean()), 1),
        "avg_exposure_pct": _avg_exposure(target_weight_wide),
    }


def _annual_cost(result) -> float:
    years = max((result.nav.index[-1] - result.nav.index[0]).days / 365.25, 1e-9)
    return round(float(result.cost.sum()) / years * 100, 2) if len(result.cost) else 0.0


def _avg_exposure(target_weight_wide: pd.DataFrame | None) -> float:
    if target_weight_wide is None:
        return 100.0
    exposure = target_weight_wide.sum(axis=1)
    exposure = exposure[exposure > 0]
    # 空序列护栏：全零权重表时 mean() 是 NaN，会直接进报告和 JSON
    return round(float(exposure.mean()) * 100, 2) if len(exposure) else 0.0


def _print_row(row: dict) -> None:
    m20 = row["cost_20"]["full"]
    oos = row["cost_20"]["oos"]
    md = row["cost_dynamic"]["full"]
    line = (f"    {row['label']:34s} 20bp {m20['cagr_pct']:>6}%/{m20['max_drawdown_pct']:>6}%/"
            f"{m20['sharpe']:>4} | OOS {oos['cagr_pct']:>6}%/{oos['sharpe']:>4} | "
            f"dyn {md['cagr_pct']:>6}%/{md['sharpe']:>4}")
    print(line.encode("ascii", "replace").decode())


def _diagnostics(rows: list[dict]) -> list[str]:
    notes = []
    base = next(r for r in rows if r["key"] == "baseline_buffer")
    layered = next(r for r in rows if r["key"] == "layered_buffered")
    best_ma = _best(rows, "ma", "cost_dynamic")
    best_vol = _best(rows, "vol", "cost_dynamic")
    for r in (best_ma, best_vol):
        if not r:
            continue
        m = r["cost_dynamic"]["full"]
        o = r["cost_dynamic"]["oos"]
        notes.append(f"{r['label']} 在动态滑点下较强：全样本 CAGR {m['cagr_pct']}%，回撤 {m['max_drawdown_pct']}%，夏普 {m['sharpe']}；OOS 夏普 {o['sharpe']}。")
    b = base["cost_dynamic"]["full"]
    l = layered["cost_dynamic"]["full"]
    if best_ma and best_ma["cost_dynamic"]["full"]["sharpe"] >= max(b["sharpe"], l["sharpe"]):
        notes.append("MA 降仓参数不是单点有效，最优 MA 版本在动态滑点下仍能超过主策略和三层候选。")
    if best_vol and best_vol["cost_dynamic"]["full"]["max_drawdown_pct"] > b["max_drawdown_pct"]:
        notes.append("波动目标能压回撤，但需要同时检查收益和高成本韧性。")
    return notes


def _best(rows: list[dict], group: str, cost_key: str) -> dict | None:
    cand = [r for r in rows if r["group"] == group]
    if not cand:
        return None
    return sorted(cand, key=lambda r: (r[cost_key]["full"]["sharpe"], r[cost_key]["full"]["cagr_pct"]), reverse=True)[0]


def _plot_scatter(rows: list[dict], today: str) -> None:
    selected = _selected(rows)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    xs, ys, colors = [], [], []
    for r in selected:
        m = r["cost_dynamic"]["full"]
        xs.append(abs(float(m["max_drawdown_pct"])))
        ys.append(float(m["cagr_pct"]))
        colors.append(float(m["sharpe"]))
    sc = ax.scatter(xs, ys, c=colors, cmap="viridis", s=95, edgecolor="black", linewidth=0.5)
    for i, (x, y) in enumerate(zip(xs, ys, strict=True), 1):
        ax.annotate(f"R{i}", (x, y), xytext=(5, 4), textcoords="offset points", fontsize=9)
    ax.set_title("Robustness: Dynamic Cost Return vs Drawdown")
    ax.set_xlabel("Max drawdown, abs % (lower is better)")
    ax.set_ylabel("CAGR % (higher is better)")
    ax.grid(alpha=0.25)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Sharpe")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / f"robustness_scatter_{today}.png", dpi=120)
    plt.close(fig)


def _plot_heatmaps(rows: list[dict], today: str) -> None:
    _heatmap(rows, "ma", today, "robustness_ma_heatmap", "MA Robustness: dynamic Sharpe")
    _heatmap(rows, "vol", today, "robustness_vol_heatmap", "Vol Target Robustness: dynamic Sharpe")


def _heatmap(rows: list[dict], group: str, today: str, filename: str, title: str) -> None:
    data = [r for r in rows if r["group"] == group]
    if not data:
        return
    if group == "ma":
        xvals = MA_EXPOSURES
        yvals = MA_WINDOWS
        val = {(int(r["key"].split("_")[0].replace("ma", "")),
                int(r["key"].split("_")[1].replace("exp", "")) / 100): r for r in data}
        matrix = [[val[(y, x)]["cost_dynamic"]["full"]["sharpe"] for x in xvals] for y in yvals]
        xlabel = "Low exposure"
        ylabel = "MA window"
    else:
        xvals = VOL_FLOORS
        yvals = VOL_TARGETS
        val = {(int(r["key"].split("_")[0].replace("vol", "")) / 100,
                int(r["key"].split("_")[1].replace("floor", "")) / 100): r for r in data}
        matrix = [[val[(y, x)]["cost_dynamic"]["full"]["sharpe"] for x in xvals] for y in yvals]
        xlabel = "Floor exposure"
        ylabel = "Target vol"

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    im = ax.imshow(matrix, cmap="YlGnBu", aspect="auto")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(len(xvals)), [str(x) for x in xvals])
    ax.set_yticks(range(len(yvals)), [str(y) for y in yvals])
    for i, row in enumerate(matrix):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / f"{filename}_{today}.png", dpi=120)
    plt.close(fig)


def _selected(rows: list[dict]) -> list[dict]:
    out = [
        next(r for r in rows if r["key"] == "baseline_buffer"),
        next(r for r in rows if r["key"] == "layered_buffered"),
    ]
    for group in ("ma", "vol"):
        ranked = sorted([r for r in rows if r["group"] == group],
                        key=lambda r: r["cost_dynamic"]["full"]["sharpe"], reverse=True)
        out.extend(ranked[:4])
    return out


def _cell(m: dict) -> str:
    turn = m["full"].get("annual_turnover_pct")
    t = "" if turn is None else f"，换手 {turn}%"
    return (f"全样本 CAGR {m['full']['cagr_pct']}%，回撤 {m['full']['max_drawdown_pct']}%，夏普 {m['full']['sharpe']}{t}；"
            f"OOS CAGR {m['oos']['cagr_pct']}%，回撤 {m['oos']['max_drawdown_pct']}%，夏普 {m['oos']['sharpe']}；"
            f"年化成本 {m['annual_cost_pct']}%，平均仓位 {m['avg_exposure_pct']}%")


def _write_report(res: dict, today: str) -> None:
    lines = ["# 参数稳健性检查：MA 降仓与波动目标\n"]
    lines.append(f"样本内 ≤{IS_END}，样本外 ≥{OOS_START}。")
    lines.append("每个参数同时跑 20bp、50bp 和 30/50/80bp 流动性分档滑点。降仓通过目标权重乘以曝光比例实现，调仓成本计入结果。\n")

    for cost_key, title in (("cost_20", "20bp 固定成本"), ("cost_50", "50bp 固定成本"), ("cost_dynamic", "流动性分档滑点")):
        lines.append(f"## {title}")
        lines.append("| 类别 | 策略 | 结果 | 说明 |")
        lines.append("| --- | --- | --- | --- |")
        for r in res["variants"]:
            lines.append(f"| {r['group']} | {r['label']} | {_cell(r[cost_key])} | {r['note']} |")
        lines.append("")

    lines.append("## 观察")
    for n in res.get("notes") or ["没有出现稳定超过主策略和三层候选的参数。"]:
        lines.append(f"- {n}")
    lines.append("- 判断顺序仍然是 OOS、动态滑点、回撤，再看全样本收益。单点最优不能直接替代主策略。")

    report = "\n".join(lines)
    (REPORTS_DIR / f"robustness_{today}.md").write_text(report, encoding="utf-8")
    (REPORTS_DIR / f"robustness_{today}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    run()

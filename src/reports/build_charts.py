"""把核心回测结果转成可提交到 docs/assets 的图表。

用法（仓库根）：
    python -m src.reports.build_charts

说明：
    reports/ 默认不进 Git，所以给老板看的长期文档不能只引用 reports 里的图片。
    本脚本读取已生成的 JSON 报告，把关键对比图写到 docs/assets/。
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import DOCS_ASSETS_DIR, REPORTS_DIR, ensure_dirs  # noqa: E402
from src.reports.fonts import setup_chinese_font  # noqa: E402


def run() -> dict[str, Path]:
    ensure_dirs()
    setup_chinese_font()  # 图内可用中文标签；探测失败自动回退默认字体，不影响出图
    today = dt.date.today().isoformat()
    outputs: dict[str, Path] = {}

    priority = _load_latest("priority_optimizations_*.json")
    drawdown = _load_latest("drawdown_optimizations_*.json")
    execution = _load_latest("execution_*.json")
    robustness = _load_latest("robustness_*.json")
    practical = _load_latest("practical_optimizations_*.json")

    if priority:
        outputs["priority_scatter"] = _scatter(
            priority["variants"],
            cost_key="cost_20",
            title="Priority Optimization: Return vs Drawdown (20bp)",
            filename=f"priority_risk_return_{today}.png",
            max_items=9,
        )
    drawdown_labels: list[str] = []
    if drawdown:
        selected_dd = _selected_drawdown(drawdown["variants"])
        drawdown_labels = [v["label"] for v in selected_dd]
        outputs["drawdown_scatter"] = _scatter(
            selected_dd,
            cost_key="cost_20",
            title="Drawdown Optimization: Return vs Drawdown (20bp)",
            filename=f"drawdown_risk_return_{today}.png",
            max_items=8,
        )
        outputs["drawdown_years"] = _year_bars(
            selected_dd,
            filename=f"drawdown_year_returns_{today}.png",
        )
    if execution:
        outputs["execution_cost"] = _execution_cost(execution, filename=f"execution_cost_impact_{today}.png")
    if robustness:
        selected = _selected_robustness(robustness["variants"])
        outputs["robustness_scatter"] = _scatter(
            selected,
            cost_key="cost_dynamic",
            title="Robustness: Dynamic Cost Return vs Drawdown",
            filename=f"robustness_risk_return_{today}.png",
            max_items=10,
        )
        ma_heat = _robustness_heatmap(
            robustness["variants"], group="ma", filename=f"robustness_ma_heatmap_{today}.png",
            title="MA Robustness: Dynamic Sharpe",
        )
        if ma_heat is not None:
            outputs["robustness_ma"] = ma_heat
        vol_heat = _robustness_heatmap(
            robustness["variants"], group="vol", filename=f"robustness_vol_heatmap_{today}.png",
            title="Vol Target Robustness: Dynamic Sharpe",
        )
        if vol_heat is not None:
            outputs["robustness_vol"] = vol_heat
    if practical:
        outputs["practical_scatter"] = _practical_scatter(
            practical["variants"], filename=f"practical_risk_return_{today}.png",
        )

    _write_index(outputs, today, drawdown_labels)
    for name, path in outputs.items():
        print(f"[charts] {name}: {path}")
    return outputs


def _load_latest(pattern: str) -> dict | None:
    paths = sorted(REPORTS_DIR.glob(pattern))
    if not paths:
        return None
    return json.loads(paths[-1].read_text(encoding="utf-8"))


def _label(i: int, text: str) -> str:
    return f"S{i}"


def _metric(v: dict, cost_key: str) -> dict:
    return v[cost_key]["full"]


def _scatter(variants: list[dict], cost_key: str, title: str, filename: str, max_items: int) -> Path:
    variants = variants[:max_items]
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    xs, ys, colors = [], [], []
    for v in variants:
        m = _metric(v, cost_key)
        xs.append(abs(float(m["max_drawdown_pct"])))
        ys.append(float(m["cagr_pct"]))
        colors.append(float(m["sharpe"]))

    sc = ax.scatter(xs, ys, c=colors, cmap="viridis", s=95, edgecolor="black", linewidth=0.5)
    for i, (x, y) in enumerate(zip(xs, ys, strict=True), 1):
        ax.annotate(_label(i, variants[i - 1]["label"]), (x, y), xytext=(5, 4),
                    textcoords="offset points", fontsize=9)
    ax.set_title(title)
    ax.set_xlabel("Max drawdown, abs % (lower is better)")
    ax.set_ylabel("CAGR % (higher is better)")
    ax.grid(alpha=0.25)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Sharpe")
    fig.tight_layout()
    path = DOCS_ASSETS_DIR / filename
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _selected_drawdown(variants: list[dict]) -> list[dict]:
    keep = [
        "主策略：双低+到期+缓冲x2",
        "候选：三层组合+层内缓冲",
        "三层缓冲+市场温度MA60降至70%",
        "三层缓冲+市场温度MA60降至50%",
        "三层缓冲+波动目标14%",
        "三层缓冲+波动目标16%",
        "三层缓冲+分散N约34",
        "双策略组合：主50%+三层50%",
    ]
    by_label = {v["label"]: v for v in variants}
    return [by_label[k] for k in keep if k in by_label]


def _selected_robustness(variants: list[dict]) -> list[dict]:
    out = []
    by_key = {v["key"]: v for v in variants}
    for key in ("baseline_buffer", "layered_buffered"):
        if key in by_key:
            out.append(by_key[key])
    for group in ("ma", "vol"):
        ranked = sorted([v for v in variants if v.get("group") == group],
                        key=lambda v: v["cost_dynamic"]["full"]["sharpe"], reverse=True)
        out.extend(ranked[:4])
    return out


def _year_labels(variants: list[dict], cost_keys=("cost_20", "cost_50")) -> list[str]:
    """分年收益图的年份轴：取 JSON 里真实存在的年份并集，升序。

    旧实现硬编码 2021~2026，把 2018~2020（真全历史面板下收益最高的年份）
    静默丢掉——图会撒谎。"""
    years: set[str] = set()
    for v in variants:
        for ck in cost_keys:
            by_year = (v.get(ck, {}) or {}).get("full", {}).get("by_year_pct", {}) or {}
            years.update(str(y) for y in by_year)
    return sorted(years)


def _year_bars(variants: list[dict], filename: str) -> Path:
    years = _year_labels(variants[:5]) or ["2021", "2022", "2023", "2024", "2025", "2026"]
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 6.2), sharex=True)
    for ax, cost_key, title in (
        (axes[0], "cost_20", "Year Returns: 20bp"),
        (axes[1], "cost_50", "Year Returns: 50bp"),
    ):
        selected = variants[:5]
        width = 0.15
        x = list(range(len(years)))
        for i, v in enumerate(selected):
            by_year = _metric(v, cost_key).get("by_year_pct", {})
            vals = [float(by_year.get(y, 0.0)) for y in years]
            offset = (i - (len(selected) - 1) / 2) * width
            ax.bar([n + offset for n in x], vals, width=width, label=f"S{i + 1}")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_ylabel("Return %")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    axes[1].set_xticks(range(len(years)), years)
    axes[0].legend(ncol=5, fontsize=8)
    fig.tight_layout()
    path = DOCS_ASSETS_DIR / filename
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _execution_cost(execution: dict, filename: str) -> Path:
    fixed = execution.get("fixed", [])
    grouped: dict[str, list[tuple[float, float, float]]] = {}
    for row in fixed:
        case = str(row.get("strategy") or row.get("case") or "strategy")
        cost = row.get("cost_bps")
        if cost is None:
            cost = _parse_cost_bps(str(row.get("cost_model", "")))
        metrics = row.get("metrics") or row
        grouped.setdefault(case, []).append(
            (float(cost), float(metrics["cagr_pct"]), float(metrics["sharpe"]))
        )
    fig, ax1 = plt.subplots(figsize=(8.5, 4.8))
    for i, (strategy, rows) in enumerate(grouped.items(), 1):
        rows = sorted(rows)
        x = [r[0] for r in rows]
        y = [r[1] for r in rows]
        ax1.plot(x, y, marker="o", lw=1.8, label=f"E{i}")
    ax1.set_title("Execution Cost Impact")
    ax1.set_xlabel("One-way cost bps")
    ax1.set_ylabel("CAGR %")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8)
    fig.tight_layout()
    path = DOCS_ASSETS_DIR / filename
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _robustness_heatmap(variants: list[dict], group: str, filename: str, title: str) -> Path | None:
    selected = [v for v in variants if v.get("group") == group]
    if not selected:
        # 无该组变体时返回 None，让 run() 不把"从未写出的文件"计入索引
        return None
    if group == "ma":
        yvals = sorted({int(v["key"].split("_")[0].replace("ma", "")) for v in selected})
        xvals = sorted({int(v["key"].split("_")[1].replace("exp", "")) / 100 for v in selected})
        lookup = {
            (int(v["key"].split("_")[0].replace("ma", "")),
             int(v["key"].split("_")[1].replace("exp", "")) / 100): v
            for v in selected
        }
        xlabel, ylabel = "Low exposure", "MA window"
    else:
        yvals = sorted({int(v["key"].split("_")[0].replace("vol", "")) / 100 for v in selected})
        xvals = sorted({int(v["key"].split("_")[1].replace("floor", "")) / 100 for v in selected})
        lookup = {
            (int(v["key"].split("_")[0].replace("vol", "")) / 100,
             int(v["key"].split("_")[1].replace("floor", "")) / 100): v
            for v in selected
        }
        xlabel, ylabel = "Floor exposure", "Target vol"

    matrix = [
        [float(lookup[(y, x)]["cost_dynamic"]["full"]["sharpe"]) for x in xvals]
        for y in yvals
    ]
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
    path = DOCS_ASSETS_DIR / filename
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _practical_scatter(variants: list[dict], filename: str) -> Path:
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    xs, ys, colors = [], [], []
    for v in variants:
        m = _metric(v, "cost_dynamic")
        xs.append(abs(float(m["max_drawdown_pct"])))
        ys.append(float(m["cagr_pct"]))
        colors.append(float(m["sharpe"]))
    sc = ax.scatter(xs, ys, c=colors, cmap="viridis", s=90, edgecolor="black", linewidth=0.4)
    for i, (x, y) in enumerate(zip(xs, ys, strict=True), 1):
        ax.annotate(f"P{i}", (x, y), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.set_title("Practical Optimizations: Dynamic Cost Return vs Drawdown")
    ax.set_xlabel("Max drawdown, abs % (lower is better)")
    ax.set_ylabel("CAGR % (higher is better)")
    ax.grid(alpha=0.25)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Sharpe")
    fig.tight_layout()
    path = DOCS_ASSETS_DIR / filename
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _parse_cost_bps(text: str) -> float:
    digits = "".join(ch for ch in text if ch.isdigit() or ch == ".")
    return float(digits) if digits else 0.0


def _write_index(outputs: dict[str, Path], today: str,
                 drawdown_labels: list[str] | None = None) -> None:
    lines = ["# 图表索引\n"]
    lines.append(f"生成日期：{today}\n")
    lines.append("这些图片保存在 `docs/assets/`，会进入 Git，用于增强 README 和研究文档可读性。")
    lines.append("图中的 S1/S2/... 对应各专题文档表格中的策略顺序。\n")
    for name, path in outputs.items():
        rel = path.relative_to(path.parent.parent).as_posix()
        lines.append(f"- {name}: `{rel}`")
    lines.append("\n## 第三层回撤优化图 S 编号")
    # S 编号映射从本轮真实入选的 label 动态生成：硬编码清单在 JSON label 变更后
    # 会与图上标注静默错位（图注撒谎比没有图注更糟）
    for i, label in enumerate(drawdown_labels or [], 1):
        lines.append(f"- S{i}: {label}")
    if not drawdown_labels:
        lines.append("- （本轮无回撤优化图）")
    lines.append("\n## 执行成本图 E 编号")
    for i, label in enumerate([
        "基线",
        "到期过滤",
        "到期过滤+缓冲带x2",
    ], 1):
        lines.append(f"- E{i}: {label}")
    lines.append("\n## 稳健性图 R 编号")
    lines.append("- R1: 主策略：双低+到期+缓冲x2")
    lines.append("- R2: 三层组合+层内缓冲")
    lines.append("- R3-R6: 动态滑点下夏普最高的 MA 降仓版本")
    lines.append("- R7-R10: 动态滑点下夏普最高的波动目标版本")
    lines.append("\n## 实盘前优化图 P 编号")
    lines.append("- P 编号对应 `docs/practical_optimizations.md` 的表格顺序。")
    (DOCS_ASSETS_DIR.parent / "charts.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    run()

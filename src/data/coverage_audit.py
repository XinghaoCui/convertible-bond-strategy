"""数据覆盖审计。

用法（仓库根）：
    python -m src.data.coverage_audit

这个脚本不联网，只读取本地最新全域快照、日线文件、双低面板和抓取日志，
用于回答回测/模拟盘前最实际的问题：哪些数据已经覆盖、哪些缺、最新到哪一天。
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR, REPO_ROOT, REPORTS_DIR, ensure_dirs
from src.data.panel import load_all
from src.data.quality import is_active
from src.data.storage import load_latest_universe


def run() -> dict:
    ensure_dirs()
    today = dt.date.today().isoformat()
    universe = load_latest_universe()
    active = universe[is_active(universe)].copy()
    cb = load_all("cb")
    stock = load_all("stock")
    double_low = _load_double_low()
    latest_fetch = _load_latest_json("daily_fetch_*.json")

    cb_codes = _codes(cb, "bond_code")
    stock_codes = _codes(stock, "stock_code")
    dl_codes = _codes(double_low, "bond_code")

    audit = {
        "run_date": today,
        "snapshot_date": _snapshot_date(universe),
        "universe": {
            "n_rows": int(len(universe)),
            "n_active": int(len(active)),
            "n_historical": int(len(universe) - len(active)),
        },
        "coverage": {
            "active_cb_daily": _coverage(active, "bond_code", cb_codes, ["bond_code", "bond_name", "stock_code", "stock_name"]),
            "active_stock_daily": _coverage(active, "stock_code", stock_codes, ["stock_code", "stock_name", "bond_code", "bond_name"]),
            "active_double_low_panel": _coverage(active, "bond_code", dl_codes, ["bond_code", "bond_name", "stock_code", "stock_name"]),
        },
        "datasets": {
            "cb_daily": _dataset_block(cb, "bond_code"),
            "stock_daily": _dataset_block(stock, "stock_code"),
            "double_low_panel": _dataset_block(double_low, "bond_code"),
        },
        "latest_fetch": latest_fetch,
        "notes": _notes(today, cb, stock, double_low, latest_fetch),
    }
    _write_outputs(audit, today)
    return audit


def _load_double_low() -> pd.DataFrame:
    path = DATA_DIR / "daily" / "double_low_panel.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, dtype={"bond_code": str}, parse_dates=["date"])


def _load_latest_json(pattern: str) -> dict:
    paths = sorted(REPORTS_DIR.glob(pattern))
    if not paths:
        return {}
    path = paths[-1]
    data = json.loads(path.read_text(encoding="utf-8"))
    data["_path"] = str(path.relative_to(path.parent.parent))
    return data


def _snapshot_date(df: pd.DataFrame) -> str | None:
    if "snapshot_date" not in df.columns or df.empty:
        return None
    values = df["snapshot_date"].dropna().astype(str)
    return values.iloc[-1] if len(values) else None


def _codes(df: pd.DataFrame, col: str) -> set[str]:
    if df.empty or col not in df.columns:
        return set()
    return set(df[col].dropna().astype(str).str.zfill(6))


def _coverage(active: pd.DataFrame, col: str, available: set[str], sample_cols: list[str]) -> dict:
    if active.empty or col not in active.columns:
        return {"target": 0, "covered": 0, "coverage_pct": 0.0, "missing": []}
    target = active.dropna(subset=[col]).copy()
    target[col] = target[col].astype(str).str.zfill(6)
    covered_mask = target[col].isin(available)
    missing = target.loc[~covered_mask, [c for c in sample_cols if c in target.columns]].head(20)
    return {
        "target": int(len(target)),
        "covered": int(covered_mask.sum()),
        "coverage_pct": round(float(covered_mask.mean()) * 100, 2) if len(target) else 0.0,
        "missing": missing.to_dict("records"),
    }


def _dataset_block(df: pd.DataFrame, code_col: str) -> dict:
    if df.empty:
        return {"n_codes": 0, "n_rows": 0, "start": None, "end": None, "stale_calendar_days": None}
    dates = pd.to_datetime(df["date"], errors="coerce").dropna()
    end = dates.max()
    today = pd.Timestamp(dt.date.today())
    return {
        "n_codes": int(df[code_col].nunique()) if code_col in df.columns else 0,
        "n_rows": int(len(df)),
        "start": str(dates.min().date()) if len(dates) else None,
        "end": str(end.date()) if len(dates) else None,
        "stale_calendar_days": int((today - end.normalize()).days) if len(dates) else None,
    }


def _notes(today: str, cb: pd.DataFrame, stock: pd.DataFrame, double_low: pd.DataFrame,
           latest_fetch: dict) -> list[str]:
    notes = []
    for label, df in (("转债日线", cb), ("正股日线", stock), ("历史双低面板", double_low)):
        block = _dataset_block(df, "bond_code" if label != "正股日线" else "stock_code")
        stale = block.get("stale_calendar_days")
        if stale is not None and stale >= 3:
            notes.append(f"{label}最新日期为 {block['end']}，距离 {today} 已 {stale} 个自然日；模拟盘信号不能假定已经更新到今天。")
    cb_fail = latest_fetch.get("cb", {}).get("fail") or []
    stock_fail = latest_fetch.get("stock", {}).get("fail") or []
    if cb_fail:
        notes.append(f"最近一次日线抓取仍有 {len(cb_fail)} 只转债失败，需在实盘前确认是否为不可交易/新券/接口问题。")
    if stock_fail:
        notes.append(f"最近一次日线抓取仍有 {len(stock_fail)} 只正股失败，会影响历史溢价率重建和正股风控。")
    if not notes:
        notes.append("本地覆盖审计未发现新的高优先级数据阻断。")
    return notes


def _write_outputs(audit: dict, today: str) -> None:
    report = _render_report(audit)
    (REPORTS_DIR / f"data_coverage_audit_{today}.md").write_text(report, encoding="utf-8")
    (REPORTS_DIR / f"data_coverage_audit_{today}.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    # 用仓库根的绝对路径：相对 cwd 的写法在别的目录运行会写错地方（config 约定路径全相对仓库根）
    (REPO_ROOT / "docs" / "data_coverage_audit.md").write_text(report, encoding="utf-8", newline="\n")
    print("\n" + report)


def _render_report(audit: dict) -> str:
    lines = ["# 数据覆盖审计\n"]
    lines.append(f"审计日期：{audit['run_date']}；最新全域快照：{audit.get('snapshot_date') or 'NA'}。\n")

    uni = audit["universe"]
    lines.append("## 总览")
    lines.append(f"- 全域记录：{uni['n_rows']} 只")
    lines.append(f"- 当前可交易：{uni['n_active']} 只")
    lines.append(f"- 历史/已摘牌保留记录：{uni['n_historical']} 只\n")

    lines.append("## 当前可交易覆盖")
    lines.append("| 口径 | 目标 | 已覆盖 | 覆盖率 |")
    lines.append("| --- | ---: | ---: | ---: |")
    labels = {
        "active_cb_daily": "可交易转债有转债日线",
        "active_stock_daily": "可交易转债对应正股有日线",
        "active_double_low_panel": "可交易转债进入历史双低面板",
    }
    for key, label in labels.items():
        c = audit["coverage"][key]
        lines.append(f"| {label} | {c['target']} | {c['covered']} | {c['coverage_pct']}% |")
    lines.append("")

    lines.append("## 数据集新鲜度")
    lines.append("| 数据集 | 标的数 | 行数 | 起止日期 | 距今天自然日 |")
    lines.append("| --- | ---: | ---: | --- | ---: |")
    dataset_labels = {
        "cb_daily": "转债日线",
        "stock_daily": "正股日线",
        "double_low_panel": "历史双低面板",
    }
    for key, label in dataset_labels.items():
        d = audit["datasets"][key]
        dates = f"{d['start']} ~ {d['end']}"
        stale = "" if d["stale_calendar_days"] is None else d["stale_calendar_days"]
        lines.append(f"| {label} | {d['n_codes']} | {d['n_rows']} | {dates} | {stale} |")
    lines.append("")

    lines.append("## 缺失样例")
    for key, label in labels.items():
        miss = audit["coverage"][key]["missing"]
        if not miss:
            continue
        lines.append(f"### {label}")
        for row in miss[:10]:
            code = row.get("bond_code") or row.get("stock_code")
            name = row.get("bond_name") or row.get("stock_name") or ""
            stock = row.get("stock_code") or ""
            lines.append(f"- {code} {name} {stock}".strip())
        lines.append("")

    latest_fetch = audit.get("latest_fetch") or {}
    if latest_fetch:
        lines.append("## 最近一次抓取失败")
        lines.append(f"- 日志：`{latest_fetch.get('_path')}`")
        lines.append(f"- 转债失败：{', '.join(latest_fetch.get('cb', {}).get('fail') or []) or '无'}")
        lines.append(f"- 正股失败：{', '.join(latest_fetch.get('stock', {}).get('fail') or []) or '无'}\n")

    lines.append("## 结论")
    for note in audit.get("notes") or []:
        lines.append(f"- {note}")
    lines.append("- 数据层优化的落地方式是把覆盖率和新鲜度变成固定审计项；后续每次更新数据或重跑报告后，都先看本页再解读收益。")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    run()

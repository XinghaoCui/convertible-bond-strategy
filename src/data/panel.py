"""把分散的日线文件拼成回测用面板，并做日线质量检查。

产出：
    - 转债收盘价长表（date, bond_code, close, volume），存 data/daily/ 下
    - 日线质量报告：覆盖券数、日期范围、单券历史长度分布、停牌（交易日历缺口）、
      最近交易日覆盖率、转债与正股可对齐的范围
"""
from __future__ import annotations

import glob

import pandas as pd

from src.config import CB_DAILY_DIR, DATA_DIR, STOCK_DAILY_DIR


def _read_all(kind: str) -> pd.DataFrame:
    base = CB_DAILY_DIR if kind == "cb" else STOCK_DAILY_DIR
    code_col = "bond_code" if kind == "cb" else "stock_code"
    frames = []
    for path in glob.glob(str(base / "*.csv")):
        try:
            df = pd.read_csv(path, parse_dates=["date"], dtype={code_col: str})
            if not df.empty:
                frames.append(df)
        except Exception as exc:  # noqa: BLE001
            # 读不出来的文件不能无声消失：该券会同时从面板和质量报告里蒸发
            print(f"[panel] 警告：{path} 读取失败被跳过（{exc!r}），该券不进面板，请检查文件")
            continue
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def build_cb_close_panel() -> pd.DataFrame:
    """转债收盘价长表，并存盘。"""
    cb = _read_all("cb")
    if cb.empty:
        return cb
    cols = [c for c in ["date", "bond_code", "close", "volume"] if c in cb.columns]
    panel = cb[cols].dropna(subset=["date", "bond_code"]).sort_values(["bond_code", "date"])
    out = DATA_DIR / "daily" / "cb_close_panel.csv"
    panel.to_csv(out, index=False, encoding="utf-8-sig")
    try:
        panel.to_parquet(DATA_DIR / "daily" / "cb_close_panel.parquet", index=False)
    except Exception:  # noqa: BLE001
        pass
    return panel


def daily_quality(cb: pd.DataFrame, stock: pd.DataFrame) -> dict:
    """日线层质量检查。交易日历用所有转债日期的并集近似。"""
    res: dict = {}

    if cb.empty:
        return {"error": "无转债日线数据"}

    calendar = pd.DatetimeIndex(sorted(cb["date"].unique()))
    res["calendar"] = {
        "start": str(calendar.min().date()),
        "end": str(calendar.max().date()),
        "n_trading_days": len(calendar),
    }

    # 转债覆盖
    res["cb"] = _coverage_block(cb, "bond_code", calendar)
    # 正股覆盖
    if not stock.empty:
        res["stock"] = _coverage_block(stock, "stock_code", calendar)

    # 可对齐范围：同时有转债与正股日线的券（用 universe 关联）
    res["alignable_note"] = "转债与正股均有日线的标的，可重算历史转股溢价率（后续步骤）"
    return res


def _coverage_block(df: pd.DataFrame, code_col: str, calendar: pd.DatetimeIndex) -> dict:
    g = df.groupby(code_col)["date"]
    lengths = g.count()
    last_dates = g.max()
    first_dates = g.min()

    # 停牌：在 [首日, 末日] 区间内、属于交易日历、却缺失的天数。
    # 用集合差而不是数量差：标的自身可能有不在日历里的日期（正股按转债日历核对时），
    # 数量差会互相抵消真实缺口甚至算出负数。
    susp = {}
    for code, sub in df.groupby(code_col):
        d = pd.DatetimeIndex(sub["date"].unique())
        lo, hi = d.min(), d.max()
        expected = calendar[(calendar >= lo) & (calendar <= hi)]
        missing = len(expected.difference(d))
        if missing > 0:
            susp[code] = int(missing)

    recent = last_dates.max()
    fresh = int((last_dates >= recent).sum())
    return {
        "n_codes": int(df[code_col].nunique()),
        "n_rows": int(len(df)),
        "history_len": {
            "min": int(lengths.min()),
            "median": int(lengths.median()),
            "max": int(lengths.max()),
        },
        "updated_to_latest": fresh,
        "latest_date": str(recent.date()),
        "n_with_suspension_gaps": len(susp),
        "suspension_examples": dict(list(sorted(susp.items(), key=lambda x: -x[1])[:8])),
    }


def render_daily_report(res: dict) -> str:
    if "error" in res:
        return f"# 日线质量报告\n\n{res['error']}\n"
    lines = ["# 日线数据质量报告\n"]
    cal = res["calendar"]
    lines.append(f"- 交易日历（按转债日期并集近似）：{cal['start']} ~ {cal['end']}，共 {cal['n_trading_days']} 个交易日\n")

    for key, label in [("cb", "转债日线"), ("stock", "正股日线")]:
        if key not in res:
            continue
        b = res[key]
        lines.append(f"## {label}")
        lines.append(f"- 覆盖标的：{b['n_codes']}，总行数：{b['n_rows']}")
        hl = b["history_len"]
        lines.append(f"- 单标的历史长度（交易日）：最短 {hl['min']} / 中位 {hl['median']} / 最长 {hl['max']}")
        lines.append(f"- 更新到最新交易日（{b['latest_date']}）的标的数：{b['updated_to_latest']}")
        lines.append(f"- 区间内存在停牌缺口的标的数：{b['n_with_suspension_gaps']}")
        if b["suspension_examples"]:
            ex = "，".join(f"{k}:{v}天" for k, v in b["suspension_examples"].items())
            lines.append(f"- 停牌缺口最多的样例：{ex}")
        lines.append("")

    lines.append("> 停牌缺口指标的在其上市存续区间内、交易日历有而该券无行情的天数，"
                 "多为停牌或流动性极差，回测需对停牌日做持有不调仓处理。")
    return "\n".join(lines)


def load_all(kind: str) -> pd.DataFrame:
    return _read_all(kind)

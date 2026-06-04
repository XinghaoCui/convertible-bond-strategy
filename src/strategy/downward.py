"""下修博弈：事件研究 + 下修候选信号。

下修（下调转股价）通常发生在正股深跌、公司想避免回售压力时。下修使转股价值跳升，
转债价格往往跟着上涨。本模块先用事件研究验证机制（钱在事前还是事后赚），
再据此构建可交易的下修候选信号。

无泄漏：候选信号只用 ≤t 的转股价值与价格；事件研究是描述性分析，不进回测。
"""
from __future__ import annotations

import glob

import pandas as pd

from src.config import ADJ_LOGS_DIR, DATA_DIR


def load_events() -> pd.DataFrame:
    """汇总所有下修事件（含生效日、股东大会日、下修前后转股价）。"""
    rows = []
    for path in glob.glob(str(ADJ_LOGS_DIR / "*.csv")):
        code = path.replace("\\", "/").split("/")[-1].replace(".csv", "")
        try:
            df = pd.read_csv(path)
        except Exception:  # noqa: BLE001
            continue
        if df.empty:
            continue
        df["bond_code"] = str(code).zfill(6)
        rows.append(df)
    if not rows:
        return pd.DataFrame()
    ev = pd.concat(rows, ignore_index=True)
    for c in ("eff_date", "meeting_date"):
        if c in ev.columns:
            ev[c] = pd.to_datetime(ev[c], errors="coerce")
    return ev


def _cb_close(code: str) -> pd.Series | None:
    path = DATA_DIR / "daily" / "cb" / f"{code}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["date"])
    return df.set_index("date")["close"].sort_index()


def event_study(anchor: str = "eff_date", bench: pd.Series | None = None,
                windows=((-30, -1), (-1, 5), (-1, 20))) -> dict:
    """围绕下修锚点（生效日或股东大会日）算转债相对基准的异常累计收益。"""
    ev = load_events()
    ev = ev.dropna(subset=[anchor]) if anchor in ev.columns else pd.DataFrame()
    if ev.empty:
        return {"error": f"无 {anchor} 事件"}

    per_window = {w: [] for w in windows}
    n_used = 0
    for r in ev.itertuples(index=False):
        code = getattr(r, "bond_code")
        d0 = getattr(r, anchor)
        s = _cb_close(code)
        if s is None or len(s) < 40:
            continue
        idx = s.index
        pos = idx.searchsorted(d0)
        if pos <= 30 or pos >= len(idx) - 21:
            continue
        n_used += 1
        for (a, b) in windows:
            try:
                pa, pb = s.iloc[pos + a], s.iloc[pos + b]
                cb_ret = pb / pa - 1
                if bench is not None:
                    ba = bench.reindex(idx).ffill().iloc[pos + a]
                    bb = bench.reindex(idx).ffill().iloc[pos + b]
                    abn = cb_ret - (bb / ba - 1)
                else:
                    abn = cb_ret
                per_window[(a, b)].append(abn)
            except Exception:  # noqa: BLE001
                continue

    out = {"anchor": anchor, "n_events": int(len(ev)), "n_used": n_used, "windows": {}}
    for w, vals in per_window.items():
        if not vals:
            continue
        v = pd.Series(vals)
        out["windows"][f"[{w[0]},{w[1]}]"] = {
            "mean_pct": round(float(v.mean()) * 100, 2),
            "median_pct": round(float(v.median()) * 100, 2),
            "hit_rate_pct": round(float((v > 0).mean()) * 100, 1),
            "n": int(len(v)),
        }
    return out


def candidate_signal(min_floor_ratio: float = 0.0) -> pd.DataFrame:
    """下修候选信号（越低越优）：转股价值越低（越深度低于转股价、越可能下修）越靠前，
    同时要求价格有债底保护。返回可喂给回测引擎的打分 wide。

    口径：score = 转股价值（conv_value_em）。低转股价值 = 深度 OTM = 高下修概率 + 债性强。
    债底保护通过过滤实现（价格不远高于债底），这里只给排序分。
    """
    path = DATA_DIR / "daily" / "double_low_panel.csv"
    p = pd.read_csv(path, dtype={"bond_code": str}, parse_dates=["date"])
    return p.pivot_table(index="date", columns="bond_code", values="conv_value_em")

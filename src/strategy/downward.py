"""下修博弈：事件研究 + 下修候选信号。

下修（下调转股价）通常发生在正股深跌、公司想避免回售压力时。下修使转股价值跳升，
转债价格往往跟着上涨。本模块先用事件研究验证机制（钱在事前还是事后赚），
再据此构建可交易的下修候选信号。

无泄漏：候选信号只用 ≤t 的转股价值与价格；事件研究是描述性分析，不进回测。
"""
from __future__ import annotations

import glob

import numpy as np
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

    # 越界护栏按传入窗口动态算：旧实现硬编码 (-30, 20) 的界，传更宽的自定义窗口时
    # s.iloc[pos + a] 会变成负索引、静默环绕到序列末尾取到未来价格。
    min_a = min(a for a, _ in windows)
    max_b = max(b for _, b in windows)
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
        if pos + min_a < 0 or pos + max_b >= len(idx):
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
                if pd.notna(abn) and np.isfinite(abn):
                    # 基准在窗口起点缺数据时 abn 为 NaN：不能 append——
                    # 命中率把 NaN 当未命中、n 被虚增，与均值口径打架
                    per_window[(a, b)].append(float(abn))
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


def candidate_signal() -> pd.DataFrame:
    """下修候选信号（越低越优）：转股价值越低（越深度低于转股价、越可能下修）越靠前。
    返回可喂给回测引擎的打分 wide。

    口径：score = 转股价值（conv_value_em）。低转股价值 = 深度 OTM = 高下修概率 + 债性强。
    债底保护由调用方用过滤掩码实现（如 run_downward 的 _floor_health_mask），
    这里只给排序分。旧签名带一个从未生效的 min_floor_ratio 参数（死参数，已移除）。
    """
    path = DATA_DIR / "daily" / "double_low_panel.csv"
    p = pd.read_csv(path, dtype={"bond_code": str}, parse_dates=["date"])
    return p.pivot_table(index="date", columns="bond_code", values="conv_value_em")


def cumulative_revisions_wide(index: pd.DatetimeIndex, columns) -> pd.DataFrame:
    """逐时点累计下修次数（date×bond_code），只统计生效日 ≤ 当日的下修，无前视。

    面板列 n_downward_revisions 是写表方按【全历史】统计的每券常量，历史回测日
    就能看到未来的下修次数（前视偏差，2026-07-05 审查发现被两个研究脚本当时点
    信号用）。要拿"历史下修次数"当信号，必须用本函数的因果口径。
    """
    out = pd.DataFrame(0.0, index=index, columns=columns)
    ev = load_events()
    if ev.empty or "eff_date" not in ev.columns:
        return out
    ev = ev.dropna(subset=["eff_date"])
    for code, g in ev.groupby("bond_code"):
        if code not in out.columns:
            continue
        cnt = g.groupby(pd.to_datetime(g["eff_date"])).size().sort_index().cumsum().astype(float)
        out[code] = cnt.reindex(index, method="ffill").fillna(0.0)
    return out

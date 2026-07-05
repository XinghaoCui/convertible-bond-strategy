"""信号增强：zscore 双低 + 小盘 tilt，产出复合打分（越低越优，喂给回测引擎）。

- zscore 双低：价格与转股溢价率各自做截面标准化后相加，适应不同时期的中枢，
  比裸加更稳。先 winsorize 掉极端困境券，避免离群值污染 z 值。
- 小盘 tilt：向小发行规模倾斜。发行规模在发行时即确定（静态），用它做小盘代理无泄漏；
  剩余规模更贴切但只有当前快照、有前视，故 v1 不用。
- 组合方式：基础信号与规模各取当日截面百分位，凸组合，权重 w 控制 tilt 强度。
"""
from __future__ import annotations

import pandas as pd

from src.config import DATA_DIR
from src.data.storage import load_latest_universe


def _panel() -> pd.DataFrame:
    path = DATA_DIR / "daily" / "double_low_panel.csv"
    return pd.read_csv(path, dtype={"bond_code": str}, parse_dates=["date"])


def _wide(panel, value, idx=None, cols=None):
    w = panel.pivot_table(index="date", columns="bond_code", values=value)
    if idx is not None:
        w = w.reindex(index=idx, columns=cols)
    return w


def raw_double_low() -> pd.DataFrame:
    """裸双低分 = 现价 + 转股溢价率（越低越优）。"""
    return _wide(_panel(), "double_low")


def weighted_double_low(k_premium: float = 1.0) -> pd.DataFrame:
    """配比双低分 = 价格 + k×转股溢价率（越低越优）。

    k=1 即标准双低（价格与溢价率等权）；k=0 纯低价；k 越大越偏纯低溢价。
    调 k 就是调溢价率相对价格的权重。
    """
    p = _panel()
    price = _wide(p, "bond_price")
    prem = _wide(p, "premium_em_pct")
    cols = sorted(set(price.columns) & set(prem.columns))
    price = price.reindex(columns=cols)
    prem = prem.reindex(columns=cols)
    return price + k_premium * prem


def zscore_double_low() -> pd.DataFrame:
    """zscore 双低：价格 z + 溢价率 z（截面标准化，先 winsorize）。越低越优。"""
    p = _panel()
    price = _wide(p, "bond_price")
    prem = _wide(p, "premium_em_pct")
    # 对齐两张表
    idx = price.index.union(prem.index)
    cols = sorted(set(price.columns) & set(prem.columns))
    price = price.reindex(index=idx, columns=cols)
    prem = prem.reindex(index=idx, columns=cols)
    return _zscore(price) + _zscore(prem)


def _zscore(df: pd.DataFrame) -> pd.DataFrame:
    """逐日截面 winsorize(1%/99%) 后标准化。"""
    lo = df.quantile(0.01, axis=1)
    hi = df.quantile(0.99, axis=1)
    clipped = df.clip(lower=lo, upper=hi, axis=0)
    mu = clipped.mean(axis=1)
    sd = clipped.std(axis=1)
    return clipped.sub(mu, axis=0).div(sd.replace(0, pd.NA), axis=0)


def _issue_size_series(cols) -> pd.Series:
    """发行规模（亿元），静态，按券。"""
    uni = load_latest_universe()
    s = pd.to_numeric(uni.set_index("bond_code").get("issue_size"), errors="coerce")
    return s.reindex(cols)


def apply_size_tilt(base_score: pd.DataFrame, weight: float) -> pd.DataFrame:
    """在基础信号上叠加小盘 tilt。weight=0 返回原信号。越低越优。

    复合分 = (1-w)·百分位(基础分) + w·百分位(发行规模)，两者都升序（小=优）。
    """
    if weight <= 0:
        return base_score
    base_rank = base_score.rank(axis=1, pct=True)            # 双低分越小排名越靠前
    size = _issue_size_series(base_score.columns)
    size_row = pd.DataFrame(
        [size.values] * len(base_score), index=base_score.index, columns=base_score.columns
    )
    size_row = size_row.where(base_score.notna())            # 只在当日可选券里排名
    size_rank = size_row.rank(axis=1, pct=True)              # 发行规模越小排名越靠前
    return (1 - weight) * base_rank + weight * size_rank


def make_score(kind: str = "raw", size_tilt: float = 0.0) -> pd.DataFrame:
    """统一入口：kind ∈ {raw, zscore}，叠加可选小盘 tilt。未知 kind 显式报错，
    不静默回退成 raw（那会让实验标签和实际信号对不上）。"""
    if kind not in ("raw", "zscore"):
        raise ValueError(f"未知信号类型：{kind!r}，可选 'raw' / 'zscore'")
    base = zscore_double_low() if kind == "zscore" else raw_double_low()
    return apply_size_tilt(base, size_tilt)


def deep_value_signal(index=None, columns=None) -> pd.DataFrame:
    """深度偏债价值篮子（越小越优）：低转股价值(深度 OTM) + 价格贴近债底，两项截面 rank 各半。

    机制：低 conv_value_em = 转股价值深度低于转股价 = 债性强、下修概率高；price/bond_floor
    接近 1 = 债底保护实在、未被市场追高。二者都是"偏债价值"维度。此前项目用类似静态篮子做
    下修 sleeve 判为"未稳健兑现"，那是幸存者面板结论；在真全域面板 + 正股质量筛 eligible 下
    OOS 夏普 1.22、OOS CAGR 12.2%（2026-07-05 实验，见 docs/factor_scan_2026-07.md 第五节）。
    与双低相关约 0.77（同向价值 tilt、非正交），与双低组合能抬样本外收益与夏普、控回撤，
    但让出 IS 牛市段收益（全样本 CAGR 小降）——是"样本外推前沿的价值增强腿"，不是免费的两指标齐升。
    无前视：全用当日面板值。喂 topn_weights/引擎时作 score（越小越优）。
    """
    p = _panel()
    conv = _wide(p, "conv_value_em")
    price = _wide(p, "bond_price")
    floor = _wide(p, "bond_floor").where(lambda s: s != 0)
    score = (0.5 * conv.rank(axis=1, pct=True)
             + 0.5 * (price / floor).rank(axis=1, pct=True))
    score = score.where(conv.notna() & floor.notna())
    if index is not None:
        score = score.reindex(index=index, columns=columns)
    return score


def amplitude_signal(index=None, columns=None, window: int = 20, min_periods: int = 10) -> pd.DataFrame:
    """低振幅信号（越小越优）：逐券 (high-low)/close 的 window 日均值。

    低振幅券波动小、防御性强（2026-07-05 实验，见 docs/factor_scan_2026-07.md）。
    与 cb_lowvol（收盘价 60 日波动）周收益相关约 0.89、同属低波动家族，作为独立腿
    增量有限；作为 cb_lowvol 防御 sleeve 的等权搭档能把样本外夏普抬约 +0.15。
    无前视：只用当日及之前的日内高低收；喂 topn_weights/引擎时作 score（越小越优）。
    传 index/columns 时 reindex 到该坐标（通常是 close_wide 坐标）。
    """
    from src.data.panel import load_all

    cb = load_all("cb")
    if cb.empty or not {"high", "low", "close"}.issubset(cb.columns):
        raise ValueError("转债日线缺 high/low/close，无法算振幅")
    cb = cb.copy()
    cb["bond_code"] = cb["bond_code"].astype(str).str.zfill(6)
    cb = cb.sort_values(["bond_code", "date"])
    cb["amp"] = (cb["high"] - cb["low"]) / cb["close"]
    amp_wide = cb.pivot_table(index="date", columns="bond_code", values="amp")
    sig = amp_wide.rolling(window, min_periods=min_periods).mean()
    if index is not None:
        sig = sig.reindex(index=index, columns=columns)
    return sig

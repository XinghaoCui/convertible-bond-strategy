"""可组合风控过滤器，输出逐日 eligibility 掩码（date × bond 的布尔表）。

每个过滤器独立、可单独开关，便于"逐个加，单独评估"。对齐到传入的 score_wide。

无泄漏说明：
    到期过滤   用到期日（发行时即确定，静态），距到期天数当日可算，无泄漏
    强赎过滤   用历史转股价值≥阈值（正股价≥转股价×1.3 即触发强赎），由历史价重建，无泄漏
    流动性过滤 用历史成交量的滚动均值做截面分位，无泄漏
    价格过滤   用当日价格，无泄漏
    评级过滤   评级只有当前快照、非历史值，对历史回测有前视偏差，已单独标注，默认可关
"""
from __future__ import annotations

import pandas as pd

from src.config import DATA_DIR, THRESHOLDS
from src.data.panel import load_all
from src.data.storage import load_latest_universe

# 评级打分：AA- 及以上视为合格（min_rating=AA-）
_RATING_RANK = {"AAA": 7, "AA+": 6, "AA": 5, "AA-": 4, "A+": 3, "A": 2, "A-": 1}


def _stock_close_wide(idx, cols) -> pd.DataFrame:
    """逐日正股 close（as-of t，ffill 到当日）的 date×bond_code 宽表。

    用 universe 的 bond->stock 映射，从 data/daily/stock/<code>.csv 读收盘。
    缺 stock daily 的券整列留 NaN，由调用方从宽处理（NaN 不参与阈值比较）。
    ffill 用最近已知收盘（含停牌日），只用 ≤t 数据，无前视。
    """
    uni = load_latest_universe()
    b2s = dict(zip(uni["bond_code"].astype(str).str.zfill(6),
                   uni["stock_code"].astype(str).str.zfill(6)))
    stock_dir = DATA_DIR / "daily" / "stock"
    out = pd.DataFrame(index=idx, columns=cols, dtype=float)
    for b in cols:
        sc = b2s.get(str(b))
        if not sc or sc in ("nan", "000nan"):
            continue
        path = stock_dir / f"{sc}.csv"
        if not path.exists():
            continue
        try:
            s = pd.read_csv(path, parse_dates=["date"]).set_index("date")["close"].sort_index()
        except Exception:  # noqa: BLE001 - 损坏文件跳过，该券从宽
            continue
        s = s[~s.index.duplicated(keep="last")]
        out[b] = s.reindex(idx, method="ffill")
    return out


# 主策略正股质量筛的价格红线（2026-07-05 消融实测的最优档，见 docs/tail_credit_guard.md）
MAIN_MIN_STOCK_PRICE = 2.0


def main_strategy_eligible(score_wide: pd.DataFrame,
                           min_stock_price: float = MAIN_MIN_STOCK_PRICE) -> pd.DataFrame:
    """主策略 baseline_buffer 的选券资格掩码：到期过滤 + 正股质量筛。

    2026-07-05 起正股质量筛正式纳入主策略（消融实测四项指标全改善、三年收益全升，
    见 docs/tail_credit_guard.md）。集中在此一处构造，保证纸面盘选券与仪表盘回测口径一致。
    """
    elig = combine(build_filter_masks(score_wide), ["maturity"])
    return elig & stock_quality_mask(score_wide.index, score_wide.columns, min_stock_price)


def stock_quality_mask(idx, cols, min_stock_price: float = 2.0) -> pd.DataFrame:
    """正股质量筛（信用尾部结构性过滤）：正股 close_t < min_stock_price 元的券剔除。

    机制（2026-07-05 消融实验坐实，见 docs/tail_credit_guard.md）：可转债最大的
    单券爆雷（如搜特 128100）几乎都走"正股先长期仙股化 → 面值退市 → 转债归零"的路径。
    这不是对崩塌时点的价格预测（那类信号全部证伪），而是永久回避低价正股对应的信用
    尾部券。搜于特正股 2020 年起就 <2 元，本筛早三年就把 128100 排除，且几乎不误伤主流券
    （全窗口只剔约 18 只、日均 4 只）。真全域实测把 2023 从 -5.59% 修到 +1.6% 附近、
    2024/2025 反而小增、OOS 夏普 +0.3、回撤收窄。

    诚实边界：
    - 依赖正股 daily 覆盖；缺 stock daily 的券从宽保留（NaN < K 为 False，经 ~ 变 True）。
    - 只防"正股先仙股化"型爆雷，不覆盖高价强赎踩踏、流动性挤兑、突发信用事件。
    - 静态用最新快照的 bond->stock 映射；映射本身无前视，正股价逐日 as-of t。
    默认不进推荐组合（与评级过滤同属"需谨慎、要标注边界"一类），由使用者显式启用。
    """
    stock_close = _stock_close_wide(idx, cols)
    return (~(stock_close < min_stock_price)).reindex(index=idx, columns=cols).fillna(True)


def earnings_distress_mask(idx, cols, active_days: int = 365, events=None, b2s=None) -> pd.DataFrame:
    """无前视业绩预告困境筛：正股在 (T-active_days, T] 内有真恶化预告（首亏/续亏/增亏）则剔除该券。

    无前视靠【公告日期】：某券在 T 日算困境，当且仅当其正股存在一条预告，公告日期 pub 满足
    pub <= T < pub + active_days。公告日之前一律保留（不能用未来的预告去剔历史持仓），
    active_days 之后过期恢复保留（困境标记不永久）。缺映射或无困境事件的券从宽保留。

    events：困境事件长表（至少含 股票代码、公告日期），缺则从 data/earnings_warning 缓存加载。
    b2s：bond_code(6位) -> stock_code(6位) 映射，缺则用 universe 最新快照构造（静态映射无前视）。

    诚实边界：与 stock_quality_mask 同构（时点掩码、不需事件驱动引擎），但盈利亏损离可转债
    违约很远（首亏不等于违约、债底托底），剔除面大、有误伤反弹券的风险，纳入前必须过完整
    IS/OOS/成本检验，默认不进任何在用组合，仅供研究脚本显式启用。
    """
    keep = pd.DataFrame(True, index=idx, columns=cols)
    if events is None:
        from src.data.fetch_earnings_warning import load_distress_events
        events = load_distress_events()
    if events is None or len(events) == 0:
        return keep
    if b2s is None:
        uni = load_latest_universe()
        b2s = dict(zip(uni["bond_code"].astype(str).str.zfill(6),
                       uni["stock_code"].astype(str).str.zfill(6)))
    idx_ts = pd.DatetimeIndex(idx)
    pubs_by_stock = (events.assign(公告日期=pd.to_datetime(events["公告日期"], errors="coerce"))
                     .dropna(subset=["公告日期"])
                     .groupby(events["股票代码"].astype(str).str.zfill(6))["公告日期"]
                     .apply(list).to_dict())
    active = pd.Timedelta(days=active_days)
    for b in cols:
        sc = b2s.get(str(b))
        if not sc or sc in ("nan", "000nan"):
            continue
        pubs = pubs_by_stock.get(str(sc).zfill(6))
        if not pubs:
            continue
        distressed = pd.Series(False, index=idx_ts)
        for pub in pubs:
            pub = pd.Timestamp(pub)
            distressed |= (idx_ts >= pub) & (idx_ts < pub + active)
        keep[b] = (~distressed).to_numpy()
    return keep


def _rating_rank(r) -> int:
    if not isinstance(r, str):
        return 0
    r = r.strip().replace("sti", "").strip()
    return _RATING_RANK.get(r, 0)


def build_filter_masks(score_wide: pd.DataFrame,
                       thresholds: dict | None = None) -> dict[str, pd.DataFrame]:
    """为每个过滤器生成一张对齐到 score_wide 的布尔掩码（True=通过）。"""
    th = {**THRESHOLDS, **(thresholds or {})}
    idx, cols = score_wide.index, score_wide.columns
    panel = _load_panel()
    uni = load_latest_universe()

    masks: dict[str, pd.DataFrame] = {}

    # 1) 价格上限：偏股高价券上行空间有限（默认 130）
    price = _pivot(panel, "bond_price", idx, cols)
    masks["max_price"] = price <= th["max_bond_price"]

    # 2) 强赎过滤：转股价值≥触发线×(1-缓冲) 视为强赎风险区，剔除
    #    强赎触发 = 正股价≥转股价×1.3 ⟺ 转股价值≥130
    #    conv_value 缺失＝无法证明它在风险区 → 从宽放行（与到期过滤"未知不剔除"同口径）。
    #    旧写法 NaN 比较为 False＝剔除：东财价值序列尾部一旦滞后，启用该掩码会把
    #    最近两周几乎全场误杀（2026-07-05 审查发现）。
    conv_value = _pivot(panel, "conv_value_em", idx, cols)
    redeem_line = 130.0 * (1.0 - th["redeem_buffer_pct"])
    masks["redeem"] = ~(conv_value >= redeem_line)

    # 3) 到期过滤：距到期不足 min_remaining_years 剔除（到期日静态，无泄漏）
    masks["maturity"] = _maturity_mask(uni, idx, cols, th["min_remaining_years"])

    # 4) 流动性过滤：20 日均量在当日截面分位以下剔除
    masks["liquidity"] = _liquidity_mask(idx, cols, q=0.2)

    # 5) 评级过滤（当前快照，前视偏差，默认可关）：低于 AA- 剔除
    masks["credit"] = _credit_mask(uni, idx, cols)

    return masks


def combine(masks: dict[str, pd.DataFrame], names: list[str]) -> pd.DataFrame | None:
    """按名字 AND 组合若干掩码。names 为空返回 None（即不过滤）。"""
    chosen = [masks[n] for n in names if n in masks]
    if not chosen:
        return None
    out = chosen[0]
    for m in chosen[1:]:
        out = out & m
    return out


# ---- 内部工具 ----

def _load_panel() -> pd.DataFrame:
    from src.config import DATA_DIR
    path = DATA_DIR / "daily" / "double_low_panel.csv"
    return pd.read_csv(path, dtype={"bond_code": str}, parse_dates=["date"])


def _pivot(panel: pd.DataFrame, value: str, idx, cols) -> pd.DataFrame:
    w = panel.pivot_table(index="date", columns="bond_code", values=value)
    return w.reindex(index=idx, columns=cols)


def _maturity_mask(uni, idx, cols, min_years) -> pd.DataFrame:
    mat = pd.to_datetime(uni.set_index("bond_code").get("maturity_date"), errors="coerce")
    mat = mat.reindex(cols)
    # 距到期年数 = (到期日 - 当日)/365.25，按列广播
    days = pd.DataFrame(index=idx, columns=cols, dtype=float)
    for b in cols:
        m = mat.get(b)
        if pd.isna(m):
            days[b] = 1e9  # 到期日未知则不因到期剔除（从宽）
        else:
            days[b] = (m - idx).days
    return (days / 365.25) >= min_years


def _liquidity_mask(idx, cols, q=0.2) -> pd.DataFrame:
    cb = load_all("cb")
    if cb.empty or "volume" not in cb.columns:
        return pd.DataFrame(True, index=idx, columns=cols)
    cb["bond_code"] = cb["bond_code"].astype(str).str.zfill(6)
    vol = cb.pivot_table(index="date", columns="bond_code", values="volume").reindex(index=idx, columns=cols)
    vol20 = vol.rolling(20, min_periods=5).mean()
    # 每日截面分位阈值，低于则剔除；无量的日子（NaN）视为不通过
    thresh = vol20.quantile(q, axis=1)
    mask = vol20.ge(thresh, axis=0)
    return mask.fillna(False)


def _credit_mask(uni, idx, cols) -> pd.DataFrame:
    rank = uni.set_index("bond_code").get("rating").reindex(cols).map(_rating_rank)
    ok = (rank >= _RATING_RANK["AA-"]).reindex(cols).fillna(False)
    # 静态评级按列广播到所有日期
    return pd.DataFrame({b: bool(ok.get(b, False)) for b in cols}, index=idx)

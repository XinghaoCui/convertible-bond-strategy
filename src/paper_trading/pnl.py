"""纸面盘盈亏（P&L）计算：从展示中剥离的纯逻辑，供仪表盘与日报共用。

诚实边界：纸面盘只有离散信号日、无真实成交（按计划价成交、滑点恒 0），
所以这里算的是"对纸面目标权重的盯市估算"，不是真实账户盈亏。展示层须标注
'paper mark-to-market, not real fills'。

两个口径：
    holding_period_pnl  口径 A：相邻信号日区间的持仓收益（买入持有，区间内不再平衡）
    paper_nav           口径 B：把纸面权重喂统一回测引擎，连续逐日盯市出净值曲线
"""
from __future__ import annotations

import glob
import os

import pandas as pd

from src.config import DATA_DIR

_PANEL_PATH = DATA_DIR / "daily" / "double_low_panel.csv"
_PAPER_DIR = DATA_DIR / "paper"
_FIRST_PAPER_DATE = "2026-06-03"


# ---------------------------------------------------------------------------
# 口径 A：持仓区间盈亏
# ---------------------------------------------------------------------------

def _period_return(weights: dict, start_px: dict, end_px: dict) -> tuple[float, int]:
    """组合区间收益（%）= Σ wᵢ·rᵢ，买入持有，现金部分收益为 0。

    某券起点或末点缺价则跳过该券，其权重按比例分给其余可用券（只在投入部分内
    归一）。注意不能把整个组合归一到满仓：权重和 <1 的策略（如 layered 降仓留现金）
    区间收益会被系统性放大成满仓口径，与口径 B（引擎保留现金）打架
    （2026-07-05 审查发现）。返回 (收益%, 跳过券数)。
    """
    invested = sum(weights.values())
    usable = {}
    skipped = 0
    for code, w in weights.items():
        s = start_px.get(code)
        e = end_px.get(code)
        # 起点或末点缺价、或价格非正（面板里存在价格为 0 的退市/违约券）都跳过，
        # 不能把数据缺陷当成真实的 -100% 收益计入组合
        if s is None or e is None or s <= 0 or e <= 0:
            skipped += 1
            continue
        usable[code] = (w, e / s - 1.0)
    if not usable:
        return 0.0, skipped
    wsum = sum(w for w, _ in usable.values())
    if wsum <= 0 or invested <= 0:
        return 0.0, skipped
    # 可用券的加权收益（每单位投入）× 投入占比，现金贡献 0
    ret = sum(w * r for w, r in usable.values()) / wsum * invested
    return round(ret * 100, 4), skipped


def _signal_dates() -> list[str]:
    """纸面盘已有的信号日目录，升序。"""
    if not _PAPER_DIR.exists():
        return []
    days = sorted(os.path.basename(d) for d in glob.glob(str(_PAPER_DIR / "2*"))
                  if os.path.isdir(d))
    return days


def _weekly_signal_dates(signal_dates: list[str], trade_dates=None) -> list[str]:
    """按纸面下单同一份交易日历只保留周度信号日，剔除历史日频目录。"""
    if not signal_dates:
        return []
    from src.paper_trading.generate_signals import _is_weekly_signal_day, _load_trade_dates

    calendar = _load_trade_dates() if trade_dates is None else trade_dates
    return [day for day in signal_dates
            if _is_weekly_signal_day(pd.Timestamp(day), calendar)]


def _orders_weights(signal_date: str, strategy: str) -> dict:
    """读某信号日某策略的目标权重 {bond_code: target_weight}。无则空 dict。"""
    path = _PAPER_DIR / signal_date / strategy / "orders.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path, dtype={"bond_code": str})
    if "target_weight" not in df.columns:
        return {}
    held = df[pd.to_numeric(df["target_weight"], errors="coerce") > 0]
    return {r["bond_code"]: float(r["target_weight"]) for _, r in held.iterrows()}


def _close_on(panel: pd.DataFrame, date: str) -> dict:
    """面板里某交易日的转债收盘价 {bond_code: close}。取 <= date 的最近交易日。"""
    day = pd.Timestamp(date)
    sub = panel[panel["date"] <= day]
    if sub.empty:
        return {}
    last = sub["date"].max()
    rows = sub[sub["date"] == last]
    return {r["bond_code"]: float(r["bond_price"])
            for _, r in rows.iterrows() if pd.notna(r.get("bond_price"))}


def holding_period_pnl(strategy: str) -> list:
    """口径 A：每对相邻信号日区间的组合收益 + 贡献券排名。无数据返回 []。

    信号日序列按【该策略自己有订单的日期】取：rp_three 等策略的信号日会因字段
    护栏回退到更早目录，全局日期里夹着它没有订单的中间日，旧实现直接跳过该
    区间，持仓收益被整段丢掉；正确语义是权重延续到它自己的下一个信号日。
    """
    all_dates = _signal_dates()
    if not _PANEL_PATH.exists():
        return []
    panel = pd.read_csv(_PANEL_PATH, dtype={"bond_code": str}, parse_dates=["date"])
    dates = [d for d in _weekly_signal_dates(all_dates)
             if _orders_weights(d, strategy)]
    if len(dates) < 2:
        return []
    out = []
    for start, end in zip(dates[:-1], dates[1:]):
        weights = _orders_weights(start, strategy)
        if not weights:
            continue
        start_px = _close_on(panel, start)
        end_px = _close_on(panel, end)
        ret, skipped = _period_return(weights, start_px, end_px)
        contribs = []
        for code, w in weights.items():
            s, e = start_px.get(code), end_px.get(code)
            if s and e and s > 0:
                contribs.append({"bond_code": code,
                                 "contribution_pct": round(w * (e / s - 1.0) * 100, 4)})
        contribs.sort(key=lambda x: x["contribution_pct"], reverse=True)
        out.append({
            "start": start, "end": end,
            "portfolio_return_pct": ret,
            "skipped": skipped,
            "top_contributors": contribs[:5],
            "worst_contributors": contribs[-5:][::-1],
        })
    return out


# ---------------------------------------------------------------------------
# 口径 B：引擎盯市净值曲线
# ---------------------------------------------------------------------------

def _signal_weights_to_target_wide(day_weights: dict, index: pd.Index, columns: pd.Index,
                                   start: str) -> pd.DataFrame:
    """把离散信号日权重铺到引擎会真正读取的周调仓日上，其余日保持 NaN（纯函数）。

    引擎只在自己的周调仓日（每周最后交易日）读 target_weight_wide。纸面信号日
    往往不是周调仓日，按信号日填表引擎一行都读不到，旧实现正是这样填的，
    引擎读到整行 NaN 后回退成按分数选 top-N，口径 B 净值三套策略全是假的
    （2026-07-03 审查发现）。现在每个信号日的权重落到其后第一个周调仓日（含当日），
    该行用显式 0 打底（不在目标里的持仓=卖出）；其余行保持 NaN，对引擎意味着
    "无指令=持仓不动"，等价于相邻信号日之间买入持有。同一周多个信号，后者覆盖前者。
    """
    from src.backtest.calendar import rebalance_dates

    out = pd.DataFrame(index=index, columns=columns, dtype=float)
    cal = index[index >= pd.Timestamp(start)]
    if len(cal) == 0:
        return out
    sds = pd.DatetimeIndex(rebalance_dates(cal, "W"))
    for d in sorted(day_weights):
        ts = pd.Timestamp(d)
        pos = sds.searchsorted(ts, side="left")
        if pos >= len(sds):
            continue  # 信号晚于最后一个周调仓日，引擎没有机会执行
        row = pd.Series(0.0, index=columns)
        for code, w in day_weights[d].items():
            if code in row.index:
                row[code] = float(w)
        out.loc[sds[pos]] = row
    return out


def paper_nav(strategy: str) -> dict | None:
    """口径 B：纸面权重 → target_weight_wide → 统一回测引擎连续盯市，出逐日净值。

    必须走 runner.run_cb_backtest，禁止自己 close-to-close 累乘（项目铁律）。
    窗口 = 首个纸面信号日 ~ 面板最新交易日；信号日之间按买入持有保持权重
    （权重经 _signal_weights_to_target_wide 落到周调仓日，中间行 NaN=持仓不动）。
    无持仓返回 None。
    """
    dates = _signal_dates()
    if not dates or not _PANEL_PATH.exists():
        return None
    try:
        from src.backtest.loader import aligned_wides
        from src.backtest.runner import run_cb_backtest
        from src.strategy.signals import make_score

        score, open_w, close_w = aligned_wides()
    except (FileNotFoundError, ImportError):
        return None

    day_weights = {}
    for d in _weekly_signal_dates(dates):
        weights = _orders_weights(d, strategy)
        if weights and pd.Timestamp(d) in score.index:
            day_weights[d] = weights
    if not day_weights:
        return None
    # 窗口起点跟随实际台账（首个有效信号日），_FIRST_PAPER_DATE 只作兜底：
    # 硬编码常量在台账重置/补录更早信号日后会让口径 B 净值窗口错位
    start = min(min(day_weights), _FIRST_PAPER_DATE)
    weight_wide = _signal_weights_to_target_wide(day_weights, score.index, score.columns,
                                                 start=start)
    if not weight_wide.notna().any().any():
        return None

    raw = make_score("raw").reindex(index=score.index, columns=score.columns)
    result = run_cb_backtest(raw, open_w, close_w, n_hold=20, freq="W", cost_bps=10.0,
                             target_weight_wide=weight_wide, start=start)
    nav = result.nav.dropna()
    if nav.empty:
        return None
    return {"nav": nav, "strategy": strategy,
            "note": "paper mark-to-market, not real fills"}

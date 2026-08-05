"""实盘前执行可行性统一实验。

用法（仓库根）：
    python -m src.backtest.run_practical_optimizations

本轮不再密集扫单一参数，而是把几个能改善实盘前执行可行性的方向放到同一口径下比较：
    1) 执行层约束
    2) 强赎/信用监控
    3) 组合约束
    4) 下修 sleeve
    5) 低相关子策略组合
    6) 仓位风控层

每个版本同时跑 20bp、50bp 和动态 30/50/80bp 滑点。带“前视提示”的版本只作为
实盘监控规则参考，不作为严格历史 alpha 结论。
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.backtest.benchmark import load_cbond_index  # noqa: E402
from src.backtest.calendar import rebalance_dates  # noqa: E402
from src.backtest.engine import run_backtest  # noqa: E402
from src.backtest.loader import aligned_wides  # noqa: E402
from src.backtest.metrics import TRADING_DAYS, compute_metrics  # noqa: E402
from src.backtest.portfolio import CoverageGuard, topn_weights  # noqa: E402
from src.backtest.run_drawdown_optimizations import _layered_weights_buffered  # noqa: E402
from src.backtest.run_execution import _liquidity_cost_bps  # noqa: E402
from src.config import DATA_DIR, DOCS_ASSETS_DIR, REPO_ROOT, REPORTS_DIR, ensure_dirs  # noqa: E402
from src.data.panel import load_all  # noqa: E402
from src.strategy.downward import candidate_signal, cumulative_revisions_wide  # noqa: E402
from src.strategy.filters import build_filter_masks, combine  # noqa: E402
from src.strategy.signals import make_score  # noqa: E402

IS_END = "2022-12-31"
OOS_START = "2023-01-01"
BASE = {"n_hold": 20, "freq": "W"}
RATING_RANK = {"AAA": 7, "AA+": 6, "AA": 5, "AA-": 4, "A+": 3, "A": 2, "A-": 1}
PRACTICAL_CAPITAL_RMB = 500_000
MAX_ORDER_PARTICIPATION = 0.05


def run() -> dict:
    ensure_dirs()
    today = dt.date.today().isoformat()
    _, open_w, close_w = aligned_wides()
    idx, cols = close_w.index, close_w.columns
    raw_score = make_score("raw").reindex(index=idx, columns=cols)
    masks = build_filter_masks(raw_score)
    maturity = combine(masks, ["maturity"])
    liquidity = combine(masks, ["liquidity"])
    redeem_ok = combine(masks, ["redeem"])
    credit_ok = combine(masks, ["credit"])
    dyn_cost = _liquidity_cost_bps(idx, cols)

    panel = _panel()
    field = {c: _wide(panel, c, idx, cols) for c in [
        "bond_price", "premium_em_pct", "conv_value_em", "bond_floor", "n_downward_revisions",
    ]}
    rating_ok = _rating_ok(idx, cols)
    low_rating = ~rating_ok
    high_price = field["bond_price"] >= 130

    layered_w = _layered_weights_buffered(raw_score, maturity, field)
    down_score = _downward_event_score(field)
    down_w = _equal_topn_weights(down_score, maturity, n=20, execution_open_wide=open_w)
    defensive_w = _equal_topn_weights(
        _defensive_score(field), maturity, n=20, execution_open_wide=open_w,
    )
    low_premium_w = _equal_topn_weights(
        _low_premium_score(field), maturity, n=20, execution_open_wide=open_w,
    )
    baseline_w = _baseline_buffered_weights(raw_score, maturity, n=20, buffer_mult=2.0)
    amount20 = _amount20_wide(idx, cols)
    capacity_w = _cap_weight_increases(
        baseline_w, amount20, capital_rmb=PRACTICAL_CAPITAL_RMB, max_participation=MAX_ORDER_PARTICIPATION,
    )
    liq_max5_w = _baseline_buffered_weights(
        raw_score, maturity, n=20, buffer_mult=2.0, buy_mask=liquidity, max_new=5, leave_cash=True,
    )
    liq_max5_capacity_w = _cap_weight_increases(
        liq_max5_w, amount20, capital_rmb=PRACTICAL_CAPITAL_RMB, max_participation=MAX_ORDER_PARTICIPATION,
    )
    stock_group = _stock_group_map(cols)

    variants: list[dict] = [
        {
            "key": "baseline_buffer",
            "label": "主策略：双低+到期+缓冲x2",
            "group": "baseline",
            "note": "当前纸面跟踪主策略。",
            "score": raw_score,
            "eligible": maturity,
            "buffer_mult": 2.0,
        },
        {
            "key": "layered_buffered",
            "label": "收益候选：三层组合+层内缓冲",
            "group": "baseline",
            "note": "当前收益候选，对其他实盘约束版本作参照。",
            "weights": layered_w,
            "eligible": maturity,
        },
        {
            "key": "exec_skip_illiquid_no_fill",
            "label": "执行约束：低流动性新券跳过不补",
            "group": "execution",
            "note": "只限制新买入；低流动性候选直接跳过，未补足部分保留现金。",
            "weights": _baseline_buffered_weights(raw_score, maturity, n=20, buffer_mult=2.0,
                                                   buy_mask=liquidity, leave_cash=True),
            "eligible": maturity,
        },
        {
            "key": "exec_max5_new",
            "label": "执行约束：每次最多新增5只",
            "group": "execution",
            "note": "限制单次调仓的新增券数量，降低手工执行压力。",
            "weights": _baseline_buffered_weights(raw_score, maturity, n=20, buffer_mult=2.0,
                                                   max_new=5, leave_cash=True),
            "eligible": maturity,
        },
        {
            "key": "exec_liq_max5",
            "label": "执行约束：流动性跳过+最多新增5只",
            "group": "execution",
            "note": "更保守的执行层组合，可能牺牲仓位和收益。",
            "weights": liq_max5_w,
            "eligible": maturity,
        },
        {
            "key": "exec_participation5_capital50w",
            "label": "执行约束：单券买入≤5%成交额",
            "group": "execution",
            "note": "按前20日成交额proxy和50万资金规模，把每次买入/加仓限制在成交额5%以内，买不满保留现金。",
            "weights": capacity_w,
            "eligible": maturity,
        },
        {
            "key": "exec_liq_max5_capacity",
            "label": "执行约束：流动性+新增5+容量",
            "group": "execution",
            "note": "把低流动性跳过、最多新增5只和5%成交额容量上限叠加，作为最保守执行压力版本。",
            "weights": liq_max5_capacity_w,
            "eligible": maturity,
        },
        {
            "key": "redeem_block",
            "label": "监控层：强赎风险区禁止新买",
            "group": "monitor",
            "note": "按历史转股价值重建强赎风险区，无前视；适合作为硬风控候选。",
            "score": raw_score,
            "eligible": maturity & redeem_ok,
            "buffer_mult": 2.0,
        },
        {
            "key": "redeem_penalty",
            "label": "监控层：强赎分层惩罚",
            "group": "monitor",
            "note": "转股价值接近/超过强赎区时加分惩罚，不一刀切剔除。",
            "score": _redeem_penalty_score(raw_score, field["conv_value_em"]),
            "eligible": maturity,
            "buffer_mult": 2.0,
        },
        {
            "key": "credit_guard",
            "label": "监控层：低评级剔除",
            "group": "monitor",
            "note": "评级来自当前快照，有前视偏差；仅作为实盘信用监控参考。",
            "score": raw_score,
            "eligible": maturity & credit_ok,
            "buffer_mult": 2.0,
            "lookahead_warning": True,
        },
        {
            "key": "single_cap6",
            "label": "组合约束：三层单券≤6%",
            "group": "portfolio",
            "note": "控制三层组合重叠导致的单券权重过高。",
            "weights": _cap_single(layered_w, cap=0.06),
            "eligible": maturity,
        },
        {
            "key": "stock_cap8",
            "label": "组合约束：同正股≤8%",
            "group": "portfolio",
            "note": "用最新全域表 stock_code 做发行人/正股集中度 proxy，限制同一正股对应转债合计权重。",
            "weights": _cap_group(layered_w, stock_group, cap=0.08),
            "eligible": maturity,
        },
        {
            "key": "single6_stock8",
            "label": "组合约束：单券6%+同正股8%",
            "group": "portfolio",
            "note": "同时控制单券重叠和同一正股集中度，适合作为三层候选的实盘前组合约束压力测试。",
            "weights": _cap_group(_cap_single(layered_w, cap=0.06), stock_group, cap=0.08),
            "eligible": maturity,
        },
        {
            "key": "high_price_cap30",
            "label": "组合约束：高价券≤30%",
            "group": "portfolio",
            "note": "历史价格口径，高价券不剔除但限制总仓位。",
            "weights": _cap_bucket(layered_w, high_price, cap=0.30),
            "eligible": maturity,
        },
        {
            "key": "low_rating_cap20",
            "label": "组合约束：低评级≤20%",
            "group": "portfolio",
            "note": "评级来自当前快照，有前视偏差；仅作为实盘组合风控参考。",
            "weights": _cap_bucket(layered_w, low_rating, cap=0.20),
            "eligible": maturity,
            "lookahead_warning": True,
        },
        {
            "key": "down_event_20",
            "label": "下修：双低80%+事件下修20%",
            "group": "downward",
            "note": "下修 sleeve 用低转股价值、接近债底、低溢价、历史下修少作 proxy。",
            "weights": _combine_weights([(baseline_w, 0.80), (down_w, 0.20)]),
            "eligible": maturity,
        },
        {
            "key": "down_event_30",
            "label": "下修：双低70%+事件下修30%",
            "group": "downward",
            "note": "提高下修 sleeve 到 30%，检验分散价值是否足够覆盖成本。",
            "weights": _combine_weights([(baseline_w, 0.70), (down_w, 0.30)]),
            "eligible": maturity,
        },
        {
            "key": "down_standalone",
            "label": "低相关：纯下修事件篮子",
            "group": "low_corr",
            "note": "单独测试下修事件篮子是否能作为低相关腿。",
            "weights": down_w,
            "eligible": maturity,
        },
        {
            "key": "defensive_standalone",
            "label": "低相关：偏债防守篮子",
            "group": "low_corr",
            "note": "价格、溢价、债底距离综合排序，近似偏债 carry/YTM 腿。",
            "weights": defensive_w,
            "eligible": maturity,
        },
        {
            "key": "low_premium_standalone",
            "label": "低相关：低溢价弹性篮子",
            "group": "low_corr",
            "note": "低溢价叠加较高转股价值，观察偏股弹性腿。",
            "weights": low_premium_w,
            "eligible": maturity,
        },
        {
            "key": "combo_def30",
            "label": "组合：主70%+偏债30%",
            "group": "low_corr",
            "note": "用偏债腿分散双低主策略。",
            "weights": _combine_weights([(baseline_w, 0.70), (defensive_w, 0.30)]),
            "eligible": maturity,
        },
        {
            "key": "combo_def20_down20",
            "label": "组合：主60%+偏债20%+下修20%",
            "group": "low_corr",
            "note": "同时测试偏债和下修两条低相关腿。",
            "weights": _combine_weights([(baseline_w, 0.60), (defensive_w, 0.20), (down_w, 0.20)]),
            "eligible": maturity,
        },
        {
            "key": "layered_vol18_floor70",
            "label": "仓位层：三层波动18%/底仓70%",
            "group": "risk_control",
            "note": "当前纸面跟踪优化候选。",
            "weights": _apply_exposure(layered_w, _vol_target_exposure(_nav_for_weights(raw_score, open_w, close_w, maturity, layered_w),
                                                                        target_vol=0.18, floor=0.70)),
            "eligible": maturity,
        },
        {
            "key": "layered_vol12_floor50",
            "label": "仓位层：三层波动12%/底仓50%",
            "group": "risk_control",
            "note": "极防守展示版，检验回撤能压到什么程度。",
            "weights": _apply_exposure(layered_w, _vol_target_exposure(_nav_for_weights(raw_score, open_w, close_w, maturity, layered_w),
                                                                        target_vol=0.12, floor=0.50)),
            "eligible": maturity,
        },
        {
            "key": "baseline_vol12_floor50",
            "label": "仓位层：主策略波动12%/底仓50%",
            "group": "risk_control",
            "note": "把波动目标直接作用在主策略上，观察是否比三层版本更适合继续做纸面验证。",
            "weights": _apply_exposure(baseline_w, _vol_target_exposure(_nav_for_weights(raw_score, open_w, close_w, maturity, baseline_w),
                                                                         target_vol=0.12, floor=0.50)),
            "eligible": maturity,
        },
    ]

    rows, navs = [], {}
    baseline_nav = None
    print("[practical_optimizations] running practical experiments...")
    for i, spec in enumerate(variants, 1):
        row, nav20 = _eval_variant(spec, raw_score, open_w, close_w, dyn_cost)
        row["id"] = f"P{i}"
        rows.append(row)
        navs[row["id"]] = nav20
        if spec["key"] == "baseline_buffer":
            baseline_nav = nav20
        _print(row)

    if baseline_nav is not None:
        for row in rows:
            row["corr_to_baseline"] = _corr_to(baseline_nav, navs[row["id"]])

    res = {
        "params": {
            **BASE,
            "is_end": IS_END,
            "oos_start": OOS_START,
            "cost_models": ["20bp fixed", "50bp fixed", "30/50/80bp dynamic"],
        },
        "variants": rows,
        "notes": _diagnostics(rows),
    }
    _plot_scatter(rows, today)
    _write_report(res, today)
    _write_docs(res, today)
    print(f"\n[practical_optimizations] 报告：{REPORTS_DIR / f'practical_optimizations_{today}.md'}")
    return res


def _eval_variant(spec: dict, raw_score, open_w, close_w, dyn_cost) -> tuple[dict, pd.Series]:
    score = spec.get("score", raw_score)
    weights = spec.get("weights")
    eligible = spec.get("eligible")
    buffer_mult = spec.get("buffer_mult", 1.0 if weights is not None else 2.0)
    common = {
        **BASE,
        "eligible_wide": eligible,
        "buffer_mult": buffer_mult,
        "target_weight_wide": weights,
    }
    r20 = run_backtest(score, open_w, close_w, cost_bps=20.0, **common)
    r50 = run_backtest(score, open_w, close_w, cost_bps=50.0, **common)
    rdyn = run_backtest(score, open_w, close_w, cost_bps=50.0, cost_bps_wide=dyn_cost, **common)
    row = {
        "key": spec["key"],
        "label": spec["label"],
        "group": spec["group"],
        "note": spec["note"],
        "lookahead_warning": bool(spec.get("lookahead_warning", False)),
        "cost_20": _pack(r20, weights),
        "cost_50": _pack(r50, weights),
        "cost_dynamic": _pack(rdyn, weights),
    }
    return row, r20.nav


def _panel() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "daily" / "double_low_panel.csv",
                       dtype={"bond_code": str}, parse_dates=["date"])


def _wide(panel: pd.DataFrame, value: str, idx, cols) -> pd.DataFrame:
    return panel.pivot_table(index="date", columns="bond_code", values=value).reindex(index=idx, columns=cols)


def _rating_ok(idx, cols) -> pd.DataFrame:
    path = DATA_DIR / "cb_universe" / "cb_universe_latest.csv"
    uni = pd.read_csv(path, dtype={"bond_code": str}) if path.exists() else pd.DataFrame()
    if uni.empty or "rating" not in uni.columns:
        # 评级数据整体缺失时按"全部合格"处理并大声警告：旧写法返回全 False 会让
        # low_rating=~rating_ok 全 True，low_rating_cap20 把整个组合静默压到 20% 仓位
        print("[practical] 警告：评级数据缺失（无全域快照或无 rating 列），"
              "低评级相关变体本轮按全部合格处理、约束不生效")
        return pd.DataFrame(True, index=idx, columns=cols)
    rank = uni.set_index("bond_code")["rating"].reindex(cols).map(_rating_rank).fillna(0)
    ok = rank >= RATING_RANK["AA-"]
    return pd.DataFrame({c: bool(ok.get(c, False)) for c in cols}, index=idx)


def _rating_rank(r) -> int:
    if not isinstance(r, str):
        return 0
    return RATING_RANK.get(r.strip().replace("sti", "").strip(), 0)


def _amount20_wide(idx, cols) -> pd.DataFrame:
    """前20日平均成交额 proxy；shift(1) 避免使用信号日当天成交额。"""
    cb = load_all("cb")
    if cb.empty or "volume" not in cb.columns:
        return pd.DataFrame(0.0, index=idx, columns=cols)
    cb = cb.copy()
    cb["bond_code"] = cb["bond_code"].astype(str).str.zfill(6)
    cb["volume"] = pd.to_numeric(cb["volume"], errors="coerce")
    amount = cb.pivot_table(index="date", columns="bond_code", values="volume").reindex(index=idx, columns=cols)
    return amount.rolling(20, min_periods=5).mean().shift(1)


def _cap_weight_increases(weights: pd.DataFrame, amount20: pd.DataFrame, capital_rmb: float,
                          max_participation: float) -> pd.DataFrame:
    """限制每次买入/加仓不超过前20日均成交额的一定比例；卖出不在此处硬限。"""
    amount20 = amount20.reindex(index=weights.index, columns=weights.columns)
    max_increase = (amount20 * max_participation / capital_rmb).clip(lower=0.0, upper=1.0).fillna(0.0)
    signal_days = set(rebalance_dates(weights.index, BASE["freq"]))
    out = pd.DataFrame(0.0, index=weights.index, columns=weights.columns)
    prev = pd.Series(0.0, index=weights.columns)
    for d in weights.index:
        if d not in signal_days:
            out.loc[d] = prev
            continue
        target = weights.loc[d].fillna(0.0).clip(lower=0.0)
        inc = (target - prev).clip(lower=0.0)
        cap = max_increase.loc[d]
        limited = target.copy()
        over = inc > cap
        if bool(over.any()):
            limited[over] = prev[over] + cap[over]
        limited = limited.where(target > 0, 0.0)
        out.loc[d] = limited
        prev = limited
    return out.fillna(0.0)


def _stock_group_map(cols) -> pd.Series:
    path = DATA_DIR / "cb_universe" / "cb_universe_latest.csv"
    if not path.exists():
        return pd.Series({c: c for c in cols})
    uni = pd.read_csv(path, dtype={"bond_code": str, "stock_code": str})
    mapping = uni.set_index("bond_code")["stock_code"].reindex(cols)
    mapping = mapping.fillna(pd.Series(cols, index=cols)).astype(str)
    mapping = mapping.where(mapping.str.strip() != "", pd.Series(cols, index=cols))
    return mapping


def _rank_score(*parts: pd.DataFrame, weights: tuple[float, ...]) -> pd.DataFrame:
    out = pd.DataFrame(0.0, index=parts[0].index, columns=parts[0].columns)
    for p, w in zip(parts, weights, strict=True):
        out = out + p.rank(axis=1, pct=True) * w
    return out


def _defensive_score(field: dict[str, pd.DataFrame]) -> pd.DataFrame:
    price = field["bond_price"]
    premium = field["premium_em_pct"]
    floor_gap = (price / field["bond_floor"] - 1).where(field["bond_floor"] > 0)
    return _rank_score(price, premium, floor_gap, weights=(0.45, 0.30, 0.25))


def _low_premium_score(field: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return _rank_score(field["premium_em_pct"], -field["conv_value_em"], weights=(0.70, 0.30))


def _downward_event_score(field: dict[str, pd.DataFrame]) -> pd.DataFrame:
    down_raw = candidate_signal().reindex(index=field["bond_price"].index, columns=field["bond_price"].columns)
    floor_gap = (field["bond_price"] / field["bond_floor"] - 1).where(field["bond_floor"] > 0)
    # 因果口径的累计下修次数：面板列 n_downward_revisions 是全历史常量，当时点信号用是前视
    revisions = cumulative_revisions_wide(field["bond_price"].index, field["bond_price"].columns)
    return _rank_score(down_raw, floor_gap, field["premium_em_pct"], revisions,
                       weights=(0.45, 0.25, 0.20, 0.10))


def _redeem_penalty_score(raw_score: pd.DataFrame, conv_value: pd.DataFrame) -> pd.DataFrame:
    return raw_score + (conv_value >= 117).astype(float) * 20 + (conv_value >= 130).astype(float) * 30


def _equal_topn_weights(
    score: pd.DataFrame,
    eligible: pd.DataFrame,
    n: int,
    execution_open_wide: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """委托给 portfolio.topn_weights（buffer_mult=1 即严格等权 top-N）。

    本地旧副本没有字段塌缩护栏：defensive/low_premium/down 三个篮子都依赖
    premium/floor 字段，塌缩日会把整个篮子砸到个别新券上（2026-07-05 补齐）。
    """
    return topn_weights(
        score, eligible, n, buffer_mult=1.0, rebalance_freq="W",
        execution_open_wide=execution_open_wide,
    )


def _baseline_buffered_weights(score: pd.DataFrame, eligible: pd.DataFrame, n: int, buffer_mult: float,
                               buy_mask: pd.DataFrame | None = None, max_new: int | None = None,
                               leave_cash: bool = False,
                               rebalance_freq: str = "W") -> pd.DataFrame:
    out = pd.DataFrame(0.0, index=score.index, columns=score.columns)
    prev: list[str] = []
    guard = CoverageGuard()
    active_dates = set(rebalance_dates(pd.DatetimeIndex(score.index), rebalance_freq))
    for d in score.index:
        ok = eligible.loc[d].fillna(False).astype(bool)
        ranked = list(score.loc[d][ok].dropna().sort_values().index)
        # 字段塌缩护栏：横截面骤降到常态以下时维持上期持仓，不往塌缩池里重选
        collapsed = guard.collapsed(len(ranked))
        if d not in active_dates:
            if prev:
                denom = n if leave_cash else len(prev)
                out.loc[d, prev] = 1.0 / denom
            continue
        if collapsed:
            prev = [c for c in prev if c in set(ok[ok].index)]
            if prev:
                denom = n if leave_cash else len(prev)
                out.loc[d, prev] = 1.0 / denom
            continue
        band = set(ranked[:int(round(n * buffer_mult))])
        target = [c for c in prev if c in band][:n]
        initial = len(prev) == 0
        new_count = 0
        for c in ranked:
            if len(target) >= n:
                break
            if c in target:
                continue
            if buy_mask is not None and not bool(buy_mask.loc[d].get(c, False)):
                continue
            if max_new is not None and not initial and new_count >= max_new:
                break
            target.append(c)
            new_count += 1
        prev = target
        if target:
            denom = n if leave_cash else len(target)
            out.loc[d, target] = 1.0 / denom
    return out


def _combine_weights(parts: list[tuple[pd.DataFrame, float]]) -> pd.DataFrame:
    out = pd.DataFrame(0.0, index=parts[0][0].index, columns=parts[0][0].columns)
    for w, pct in parts:
        out = out.add(w.fillna(0.0) * pct, fill_value=0.0)
    total = out.sum(axis=1).replace(0, pd.NA)
    return out.div(total, axis=0).fillna(0.0)


def _cap_single(weights: pd.DataFrame, cap: float) -> pd.DataFrame:
    rows = []
    for _, row in weights.iterrows():
        w = row.copy().fillna(0.0)
        for _ in range(20):
            over = w > cap + 1e-12
            if not bool(over.any()):
                break
            excess = float((w[over] - cap).sum())
            w[over] = cap
            under = (w > 0) & (w < cap - 1e-12)
            room = cap - w[under]
            if excess <= 0 or room.sum() <= 0:
                break
            add = room / room.sum() * min(excess, float(room.sum()))
            w[under] = w[under] + add
        rows.append(w)
    return pd.DataFrame(rows, index=weights.index, columns=weights.columns).fillna(0.0)


def _cap_bucket(weights: pd.DataFrame, mask: pd.DataFrame, cap: float) -> pd.DataFrame:
    out = weights.copy().fillna(0.0)
    mask = mask.reindex(index=weights.index, columns=weights.columns).fillna(False).astype(bool)
    for d in out.index:
        w = out.loc[d].copy()
        bucket = mask.loc[d]
        bsum = float(w[bucket].sum())
        if bsum <= cap or bsum <= 0:
            continue
        freed = bsum - cap
        w[bucket] = w[bucket] * (cap / bsum)
        other = (~bucket) & (w > 0)
        osum = float(w[other].sum())
        if osum > 0:
            w[other] = w[other] + freed * w[other] / osum
        out.loc[d] = w
    return out


def _cap_group(weights: pd.DataFrame, groups: pd.Series, cap: float) -> pd.DataFrame:
    """限制同一 group 的合计权重；多出来的权重尽量分给仍有 group 空间的持仓。"""
    groups = groups.reindex(weights.columns).fillna(pd.Series(weights.columns, index=weights.columns)).astype(str)
    out = []
    for _, row in weights.iterrows():
        w = row.copy().fillna(0.0).clip(lower=0.0)
        for _ in range(20):
            grouped = w.groupby(groups).sum()
            over_groups = grouped[grouped > cap + 1e-12]
            if over_groups.empty:
                break
            freed = 0.0
            for group, total in over_groups.items():
                idx = (groups == group) & (w > 0)
                if total <= 0:
                    continue
                w[idx] = w[idx] * cap / float(total)
                freed += float(total) - cap
            if freed <= 0:
                break
            grouped = w.groupby(groups).sum()
            room_groups = grouped[(grouped > 0) & (grouped < cap - 1e-12)]
            room = (cap - room_groups).clip(lower=0.0)
            room_sum = float(room.sum())
            if room_sum <= 0:
                break
            add_groups = room / room_sum * min(freed, room_sum)
            for group, add in add_groups.items():
                idx = (groups == group) & (w > 0)
                denom = float(w[idx].sum())
                if denom > 0:
                    w[idx] = w[idx] + float(add) * w[idx] / denom
        out.append(w)
    return pd.DataFrame(out, index=weights.index, columns=weights.columns).fillna(0.0)


def _nav_for_weights(raw_score, open_w, close_w, eligible, weights) -> pd.Series:
    return run_backtest(raw_score, open_w, close_w, n_hold=20, freq="W", cost_bps=20.0,
                        eligible_wide=eligible, target_weight_wide=weights).nav


def _vol_target_exposure(nav: pd.Series, target_vol: float, floor: float) -> pd.Series:
    ret = nav.pct_change()
    vol20 = ret.rolling(20, min_periods=10).std() * (TRADING_DAYS ** 0.5)
    exp = (target_vol / vol20).clip(lower=floor, upper=1.0)
    return exp.shift(1).reindex(nav.index).fillna(1.0)


def _apply_exposure(weights: pd.DataFrame, exposure: pd.Series) -> pd.DataFrame:
    exp = exposure.reindex(weights.index).ffill().fillna(1.0).clip(lower=0.0, upper=1.0)
    return weights.mul(exp, axis=0).fillna(0.0)


def _pack(result, weights: pd.DataFrame | None) -> dict:
    return {
        "full": compute_metrics(result.nav, result.turnover),
        "is": compute_metrics(result.nav.loc[:IS_END]),
        "oos": compute_metrics(result.nav.loc[OOS_START:]),
        "annual_cost_pct": _annual_cost(result),
        "avg_holdings": round(float(result.holdings_count.mean()), 1),
        "avg_exposure_pct": _avg_exposure(weights),
    }


def _annual_cost(result) -> float:
    years = max((result.nav.index[-1] - result.nav.index[0]).days / 365.25, 1e-9)
    return round(float(result.cost.sum()) / years * 100, 2) if len(result.cost) else 0.0


def _avg_exposure(weights: pd.DataFrame | None) -> float:
    if weights is None:
        return 100.0
    exposure = weights.sum(axis=1)
    exposure = exposure[exposure > 0]
    return round(float(exposure.mean()) * 100, 2) if len(exposure) else 0.0


def _corr_to(base_nav: pd.Series, nav: pd.Series) -> float | None:
    ret = pd.concat([base_nav.pct_change(), nav.pct_change()], axis=1).dropna()
    if len(ret) < 20:
        return None
    return round(float(ret.iloc[:, 0].corr(ret.iloc[:, 1])), 3)


def _print(row: dict) -> None:
    d = row["cost_dynamic"]["full"]
    o = row["cost_dynamic"]["oos"]
    msg = (f"    {row['label']:28s} dyn CAGR {d['cagr_pct']:>6}% MDD {d['max_drawdown_pct']:>6}% "
           f"Sharpe {d['sharpe']:>4} OOS {o['cagr_pct']:>6}%/{o['sharpe']:>4}")
    print(msg.encode("ascii", "replace").decode())


def _diagnostics(rows: list[dict]) -> list[str]:
    notes = []
    by_key = {r["key"]: r for r in rows}
    base = by_key["baseline_buffer"]["cost_dynamic"]["full"]
    layered = by_key["layered_buffered"]["cost_dynamic"]["full"]

    best_by_group = {}
    for r in rows:
        g = r["group"]
        if g not in best_by_group:
            best_by_group[g] = r
            continue
        cur = r["cost_dynamic"]["full"]
        old = best_by_group[g]["cost_dynamic"]["full"]
        if (cur["sharpe"], cur["cagr_pct"]) > (old["sharpe"], old["cagr_pct"]):
            best_by_group[g] = r

    for g, r in best_by_group.items():
        if g == "baseline":
            continue
        m = r["cost_dynamic"]["full"]
        notes.append(f"{g} 组动态滑点下相对最强：{r['label']}，CAGR {m['cagr_pct']}%，回撤 {m['max_drawdown_pct']}%，夏普 {m['sharpe']}。")

    for r in rows:
        m = r["cost_dynamic"]["full"]
        if m["sharpe"] >= base["sharpe"] and m["max_drawdown_pct"] > base["max_drawdown_pct"]:
            notes.append(f"{r['label']} 在动态滑点下夏普不低于主策略且回撤更浅。")
        if m["sharpe"] >= layered["sharpe"] and not r.get("lookahead_warning"):
            notes.append(f"{r['label']} 在动态滑点下达到或超过三层候选夏普，值得继续跟踪。")
    return list(dict.fromkeys(notes))


def _plot_scatter(rows: list[dict], today: str) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    xs, ys, cs = [], [], []
    for r in rows:
        m = r["cost_dynamic"]["full"]
        xs.append(abs(float(m["max_drawdown_pct"])))
        ys.append(float(m["cagr_pct"]))
        cs.append(float(m["sharpe"]))
    sc = ax.scatter(xs, ys, c=cs, cmap="viridis", s=90, edgecolor="black", linewidth=0.4)
    for r, x, y in zip(rows, xs, ys, strict=True):
        ax.annotate(r["id"], (x, y), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.set_title("Practical Optimizations: Dynamic Cost Return vs Drawdown")
    ax.set_xlabel("Max drawdown, abs % (lower is better)")
    ax.set_ylabel("CAGR % (higher is better)")
    ax.grid(alpha=0.25)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Sharpe")
    fig.tight_layout()
    for base in (REPORTS_DIR, DOCS_ASSETS_DIR):
        fig.savefig(base / f"practical_risk_return_{today}.png", dpi=140)
    plt.close(fig)


def _cell(packed: dict, cost_key: str = "full") -> str:
    m = packed[cost_key]
    turn = m.get("annual_turnover_pct")
    turn_text = "" if turn is None else f"，换手 {turn}%"
    return (f"CAGR {m['cagr_pct']}%，回撤 {m['max_drawdown_pct']}%，夏普 {m['sharpe']}"
            f"{turn_text}，成本 {packed['annual_cost_pct']}%，仓位 {packed['avg_exposure_pct']}%")


def _write_report(res: dict, today: str) -> None:
    lines = ["# 实盘前执行可行性统一实验\n"]
    lines.append(f"样本内 ≤{IS_END}，样本外 ≥{OOS_START}。")
    lines.append("每个版本同时跑 20bp、50bp、动态 30/50/80bp 滑点；动态滑点是主要判断口径。\n")
    _append_tables(lines, res["variants"], include_all_costs=True)
    lines.append("## 观察")
    for n in res.get("notes") or ["没有出现足以直接替换主策略的结果。"]:
        lines.append(f"- {n}")
    report = "\n".join(lines)
    (REPORTS_DIR / f"practical_optimizations_{today}.md").write_text(report, encoding="utf-8")
    (REPORTS_DIR / f"practical_optimizations_{today}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\n" + report)


def _write_docs(res: dict, today: str) -> None:
    lines = ["# 实盘前执行可行性统一实验\n"]
    lines.append(f"本页记录 {today} 对执行层、监控层、组合约束、下修 sleeve、低相关子策略和仓位层的统一实验。完整本地报告在 `reports/practical_optimizations_{today}.md/json`。")
    lines.append("这轮实验不是为了继续密集调参，也不能作为实盘结论；它只检查哪些方向值得进入纸面模拟或实盘前检查。\n")
    lines.append("## 图表\n")
    lines.append(f"![实盘前执行可行性收益回撤散点](assets/practical_risk_return_{today}.png)\n")
    lines.append("## 动态滑点核心结果\n")
    _append_tables(lines, res["variants"], include_all_costs=False)
    lines.append("## 结论\n")
    for line in _decision_lines(res["variants"]):
        lines.append(f"- {line}")
    lines.append("\n## 口径提醒")
    lines.append("- `低评级剔除`、`低评级≤20%` 使用当前评级快照，历史回测有前视偏差，只能作为实盘监控约束参考。")
    lines.append(f"- 容量约束按 {PRACTICAL_CAPITAL_RMB:,.0f} 元资金、单券买入/加仓不超过前20日均成交额 {MAX_ORDER_PARTICIPATION:.0%} 建模；这是小资金执行压力 proxy，不等同于盘口逐笔成交。")
    lines.append("- 执行层约束更应该用真实模拟盘成交记录验证；回测里的成交额分位和容量上限都只是 proxy。")
    lines.append("- `同正股≤8%` 使用最新全域表的 stock_code 做映射，主要用于实盘前集中度检查。")
    lines.append("- 当前主策略不替换。纸面模拟仍以 `baseline_buffer` 和 `layered_vol18_floor70` 为主。")
    # 仓库根的绝对路径：相对 cwd 的写法在别的目录运行会写错地方（同函数的配图
    # 一直写绝对的 DOCS_ASSETS_DIR，文档却写相对路径，口径不一）
    (REPO_ROOT / "docs" / "practical_optimizations.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _append_tables(lines: list[str], rows: list[dict], include_all_costs: bool) -> None:
    if include_all_costs:
        for cost_key, title in (("cost_20", "20bp 固定成本"), ("cost_50", "50bp 固定成本"), ("cost_dynamic", "动态滑点")):
            lines.append(f"## {title}")
            _append_one_table(lines, rows, cost_key)
            lines.append("")
    else:
        _append_one_table(lines, rows, "cost_dynamic")
        lines.append("")


def _append_one_table(lines: list[str], rows: list[dict], cost_key: str) -> None:
    lines.append("| 编号 | 组别 | 策略 | 全样本 | OOS | 相关性 | 备注 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        warn = "（前视提示）" if r.get("lookahead_warning") else ""
        corr = "" if r.get("corr_to_baseline") is None else str(r.get("corr_to_baseline"))
        lines.append(f"| {r.get('id', '')} | {r['group']} | {r['label']} | {_cell(r[cost_key], 'full')} | "
                     f"{_cell(r[cost_key], 'oos')} | {corr} | {r['note']}{warn} |")


def _decision_lines(rows: list[dict]) -> list[str]:
    by_key = {r["key"]: r for r in rows}
    out = []
    for key in ("baseline_buffer", "layered_vol18_floor70", "exec_skip_illiquid_no_fill",
                "exec_participation5_capital50w", "exec_liq_max5_capacity",
                "redeem_block", "single_cap6", "single6_stock8", "combo_def30", "layered_vol12_floor50"):
        if key not in by_key:
            continue
        r = by_key[key]
        m = r["cost_dynamic"]["full"]
        out.append(f"{r['label']}：动态滑点 {m['cagr_pct']}%/{m['max_drawdown_pct']}%/夏普{m['sharpe']}。{r['note']}")
    out.append("下修 sleeve 和低相关腿要看 OOS、相关性和执行难度，暂不进入当前纸面跟踪组合。")
    out.append("强赎和信用方向更适合做监控层，不宜只因回测结果好坏决定是否保留。")
    return out


if __name__ == "__main__":
    run()

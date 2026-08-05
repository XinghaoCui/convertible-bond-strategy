"""持仓调整型增强研究：在【同一批选券】上，只改变权重分配方式，隔离验证是否有增量。

用法（仓库根）：
    python -m src.backtest.run_holding_weight_study

动机：
    用户问"现有策略能否通过调整持仓的方式增强表现"。这里的"调整持仓"特指
    【不改选券逻辑，只改每只券配多少权重】，这是最干净、最能隔离的一个变量。
    选券仍走主策略 baseline（双低分升序 + 到期过滤 + 缓冲带x2），保证与主策略可比，
    所有方案喂同一真实引擎执行（真实成交/费用/停牌/现金口径），IS≤2022/OOS≥2023、20/50bp。

被测的权重方案（全部作用在 baseline 每期选出的同一批券上）：
    A equal        等权（现状基线，对照组）
    B inv_vol      反波动加权：按各券过去 60 日收益波动的倒数配权（低波多配），
                   机制上压组合波动、理论抬夏普，最不易过拟合。
    C score_grad   双低分梯度加权：分数越低（越优）配越多，线性映射后归一化，
                   强化 alpha 暴露，可能增收益也可能增回撤。
    D cap8         等权后单券封顶 8%：纯风控约束。对 20 只等权(5%)本无触发，
                   作为"上限规则不破坏基线"的对照，供集中持仓的候选策略参考。

诚实边界：本研究只覆盖 baseline 选券口径；对多腿/三层组合的加权增强需另跑。
结论以 OOS 为准，IS 漂亮但 OOS 不稳的方案不予采纳（延续项目一贯纪律）。
"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

from src.backtest.engine import run_backtest
from src.backtest.calendar import rebalance_dates
from src.backtest.loader import aligned_wides
from src.backtest.metrics import TRADING_DAYS, compute_metrics
from src.config import REPORTS_DIR, ensure_dirs
from src.strategy.filters import build_filter_masks, combine
from src.strategy.signals import make_score

IS_END = "2022-12-30"
OOS_START = "2023-01-03"
N_HOLD = 20
BUFFER_MULT = 2.0


def _slice(s, start=None, end=None):
    if start is not None:
        s = s[s.index >= start]
    if end is not None:
        s = s[s.index <= end]
    return s


def _seg(nav):
    return {
        "full": compute_metrics(nav),
        "is": compute_metrics(_slice(nav, end=IS_END)),
        "oos": compute_metrics(_slice(nav, start=OOS_START)),
    }


def _baseline_selection(raw_score, eligible, rebalance_freq: str = "W"):
    """复刻主策略选券：每期双低分升序 + 到期过滤 + 缓冲带x2，返回逐日选中券清单。

    与 generate_signals._baseline_target 同构，但对全历史逐日产出，供各权重方案共用，
    确保"选券"这一层在所有方案中完全一致，只有"配权"不同。
    """
    band_n = int(round(N_HOLD * BUFFER_MULT))
    prev: list[str] = []
    picks: dict[pd.Timestamp, list[str]] = {}
    active_dates = set(rebalance_dates(pd.DatetimeIndex(raw_score.index), rebalance_freq))
    for d in raw_score.index:
        if d not in active_dates:
            picks[d] = list(prev)
            continue
        ok = eligible.loc[d].fillna(False).astype(bool)
        ranked = list(raw_score.loc[d][ok].dropna().sort_values().index)
        if not ranked:
            prev = []
            picks[d] = []
            continue
        band = set(ranked[:band_n])
        kept = [c for c in prev if c in band]
        target = kept[:N_HOLD]
        for c in ranked:
            if len(target) >= N_HOLD:
                break
            if c not in target:
                target.append(c)
        prev = target
        picks[d] = target
    return picks


def _weights_equal(picks, cols, index, **_):
    out = pd.DataFrame(0.0, index=index, columns=cols)
    for d, codes in picks.items():
        if codes:
            out.loc[d, codes] = 1.0 / len(codes)
    return out


def _weights_inv_vol(picks, cols, index, *, daily_ret, **_):
    vol = daily_ret.rolling(60, min_periods=30).std()
    out = pd.DataFrame(0.0, index=index, columns=cols)
    for d, codes in picks.items():
        if not codes:
            continue
        v = vol.loc[d, codes] if d in vol.index else pd.Series(dtype=float)
        inv = (1.0 / v).replace([np.inf, -np.inf], np.nan)
        if inv.notna().sum() == 0:
            out.loc[d, codes] = 1.0 / len(codes)  # 无波动数据的早期退化为等权
        else:
            inv = inv.fillna(inv.median())
            out.loc[d, codes] = (inv / inv.sum()).values
    return out


def _weights_score_grad(picks, cols, index, *, raw_score, **_):
    out = pd.DataFrame(0.0, index=index, columns=cols)
    for d, codes in picks.items():
        if not codes:
            continue
        sc = raw_score.loc[d, codes].astype(float)
        # 分数越低越优 → 用组内 (max - score) 做线性权重，再归一化
        adv = sc.max() - sc
        if adv.sum() <= 0:
            out.loc[d, codes] = 1.0 / len(codes)
        else:
            out.loc[d, codes] = (adv / adv.sum()).values
    return out


def _weights_cap8(picks, cols, index, **_):
    """等权后单券封顶 8%，超出部分按比例分给未触顶券（迭代到收敛）。"""
    cap = 0.08
    out = pd.DataFrame(0.0, index=index, columns=cols)
    for d, codes in picks.items():
        if not codes:
            continue
        w = pd.Series(1.0 / len(codes), index=codes)
        for _ in range(10):
            over = w[w > cap]
            if over.empty:
                break
            excess = (over - cap).sum()
            w[w > cap] = cap
            room = w[w < cap]
            if room.empty:
                break
            w[room.index] = room + excess * room / room.sum()
        out.loc[d, codes] = w.reindex(codes).values
    return out


WEIGHT_SCHEMES = {
    "A_equal": _weights_equal,
    "B_inv_vol": _weights_inv_vol,
    "C_score_grad": _weights_score_grad,
    "D_cap8": _weights_cap8,
}


def _run_scheme(weights, raw_score, open_w, close_w, eligible, cost_bps):
    return run_backtest(raw_score, open_w, close_w, n_hold=N_HOLD, freq="W",
                        cost_bps=cost_bps, eligible_wide=eligible,
                        target_weight_wide=weights)


def main():
    ensure_dirs()
    score_wide, open_w, close_w = aligned_wides()
    raw_score = make_score("raw").reindex(index=score_wide.index, columns=score_wide.columns)
    eligible = combine(build_filter_masks(raw_score), ["maturity"])
    daily_ret = close_w.pct_change()

    picks = _baseline_selection(raw_score, eligible)
    ctx = {"daily_ret": daily_ret, "raw_score": raw_score}

    out = {"is_end": IS_END, "oos_start": OOS_START, "schemes": {}}
    for name, fn in WEIGHT_SCHEMES.items():
        w = fn(picks, score_wide.columns, score_wide.index, **ctx)
        res20 = _run_scheme(w, raw_score, open_w, close_w, eligible, 20.0)
        res50 = _run_scheme(w, raw_score, open_w, close_w, eligible, 50.0)
        out["schemes"][name] = {
            "cost20": _seg(res20.nav),
            "cost50": _seg(res50.nav),
            "turnover20": float(res20.turnover.mean()),
        }

    _report(out)
    stamp = dt.date.today().isoformat()
    path = REPORTS_DIR / f"holding_weight_study_{stamp}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[holding_weight] json: {path}")


def _fmt(m):
    return f"{m.get('cagr_pct')}%/{m.get('max_drawdown_pct')}%/夏普{m.get('sharpe')}"


def _report(out):
    print(f"\n{'='*78}")
    print("持仓调整型增强研究：同一批选券，只改配权方式")
    print(f"口径 N=20 周度 到期过滤 缓冲带x2；IS ≤{IS_END}，OOS ≥{OOS_START}。CAGR/回撤/夏普")
    print(f"{'='*78}")
    hdr = f"{'方案':<14}{'20bp OOS':<26}{'20bp 全样本':<26}{'50bp OOS':<26}{'换手':<8}"
    print(hdr)
    for name, s in out["schemes"].items():
        row = (f"{name:<14}{_fmt(s['cost20']['oos']):<26}"
               f"{_fmt(s['cost20']['full']):<26}{_fmt(s['cost50']['oos']):<26}"
               f"{s['turnover20']:.3f}")
        print(row)
    print(f"{'='*78}\n")


if __name__ == "__main__":
    main()

"""RP_three 动态腿间配比研究：用 regime 灯色调进攻/防守腿权重，看是否比静态风险平价更优。

用法（仓库根）：
    python -m src.backtest.run_rp_dynamic_tilt

动机：
    run_rp_robustness 已证明【静态】腿间配比不敏感（风险平价 vs 等权 vs ±30%扰动，
    OOS 夏普 std 仅 0.011），静态配比方向已无增量。唯一未测的是【动态】配比，
    按 regime 信号灯在顺风/逆风时调整进攻腿(low_premium)与防守腿(cb_lowvol)的权重。

    关键前提（当时来自 run_regime_monitor 的结论；注意：2026-07-05 真全历史面板
    重校准后该灯全部历史结论作废、降级为仅记录，下述引述仅保留为本研究当时的
    设计动机，不再是有效结论）：
      信号灯"正确用法是市场温度记录仪，不是绿/红灯切换策略，那样会做反"；
      且"OOS 红灯逆境 RP_three 对双低超额反而 > 绿灯"，防守腿在跌市更管用。
    本研究诚实测两个相反方向 + 静态对照，让数据说话。真全域重跑后本研究的
    负面结论仍成立（动态配比在噪音带内，维持不采用）。

被测方案（全部 N=20 buffer=2.0，真实引擎，IS≤2022/OOS≥2023，20/50bp）：
    static_rp    静态风险平价（现状基线，对照组）
    trend_tilt   顺势：绿灯(顺风)加进攻腿、减防守腿；红灯反向。直觉方向。
    contra_tilt  逆势：绿灯减进攻腿、加防守腿；红灯反向。呼应"逆风防守腿更管用"。

灯色与状态量完全复用 run_regime_monitor 的口径（日频、只用 ≤t 数据、无前视）。
配比调整对进攻/防守两腿做对称增减（幅度 TILT），债底腿权重不变，再归一化。
结论以 OOS 为准；若动态方案不能稳健超越静态，则确认静态风险平价已是最优，归档负面结论。
"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

from src.backtest.loader import aligned_wides
from src.backtest.metrics import compute_metrics
from src.backtest.portfolio import combine_weights, topn_weights
from src.backtest.runner import run_cb_backtest
from src.config import REPORTS_DIR, ensure_dirs
from src.strategy.filters import build_filter_masks, combine
from src.strategy.multi_leg import RP_THREE_DEFAULT_COEFFS, RP_THREE_LEGS
from src.strategy.signals import _panel, _wide

IS_END = "2022-12-30"
OOS_START = "2023-01-03"
N_HOLD = 20
BUFFER = 2.0
MOM_WIN = 60
PREM_BASELINE_WIN = 244
VOL_WIN = 20
TILT = 0.5  # 顺/逆风时进攻、防守腿相对基准配比的增减幅度（±50%）


def _legs(score, close_w):
    p = _panel()
    idx, cols = score.index, score.columns
    price = _wide(p, "bond_price").reindex(index=idx, columns=cols)
    prem = _wide(p, "premium_em_pct").reindex(index=idx, columns=cols)
    floor = _wide(p, "bond_floor").reindex(index=idx, columns=cols).replace(0, np.nan)
    dl = _wide(p, "double_low").reindex(index=idx, columns=cols)
    daily_ret = close_w.pct_change()
    legs = {
        "double_low": dl,
        "low_premium": prem,
        "debt_floor": price / floor,
        "cb_lowvol": daily_ret.rolling(60, min_periods=30).std(),
    }
    return legs, prem


def _market_vol(close_w, eligible):
    port = close_w.where(eligible).pct_change().mean(axis=1)
    return port.rolling(VOL_WIN, min_periods=10).std() * np.sqrt(252)


def _slice(s, start=None, end=None):
    if start is not None:
        s = s[s.index >= start]
    if end is not None:
        s = s[s.index <= end]
    return s


def _run(weight_wide, open_w, close_w, cost_bps):
    return run_cb_backtest(weight_wide, open_w, close_w, n_hold=N_HOLD, freq="W",
                           cost_bps=cost_bps, target_weight_wide=weight_wide).nav


def _seg(nav):
    return {
        "full": compute_metrics(nav),
        "is": compute_metrics(_slice(nav, end=IS_END)),
        "oos": compute_metrics(_slice(nav, start=OOS_START)),
    }


def _green_series(score, close_w, eligible, leg_nav, prem):
    """复刻 run_regime_monitor 的日频灯色：绿 = 溢价率低于近 1 年滚动中位 且 因子动量>0。"""
    prem_median = prem.where(eligible).median(axis=1)
    prem_baseline = prem_median.rolling(PREM_BASELINE_WIN, min_periods=120).median()
    rel = (leg_nav["low_premium"] / leg_nav["double_low"]).reindex(score.index).ffill()
    factor_mom = rel / rel.shift(MOM_WIN) - 1.0
    green = (prem_median < prem_baseline) & (factor_mom > 0)
    return green.reindex(score.index).fillna(False)


def _dynamic_weights(leg_w, base_coeffs, green_daily, direction):
    """按灯色逐日调进攻(low_premium)/防守(cb_lowvol)腿配比，债底腿不变，再归一化。

    direction=+1（顺势）：绿灯 → 进攻×(1+TILT)、防守×(1-TILT)；红灯反向。
    direction=-1（逆势）：符号相反。
    配比在【信号日 t】按当日灯色决定，权重表喂引擎 t+1 成交，无前视。
    """
    ai = RP_THREE_LEGS.index("low_premium")
    di = RP_THREE_LEGS.index("cb_lowvol")
    idx = leg_w[RP_THREE_LEGS[0]].index
    g = green_daily.reindex(idx).fillna(False).astype(bool)
    # 每日一组配比 → 逐日合并三腿权重
    out = None
    a_up = 1.0 + direction * TILT   # 绿灯时进攻腿乘子
    a_dn = 1.0 - direction * TILT   # 红灯时进攻腿乘子
    for d in idx:
        green = bool(g.loc[d])
        c = list(base_coeffs)
        af = a_up if green else a_dn
        df = a_dn if green else a_up   # 防守腿与进攻腿反向
        c[ai] = base_coeffs[ai] * af
        c[di] = base_coeffs[di] * df
        s = sum(c)
        c = [x / s for x in c]
        row = sum(leg_w[RP_THREE_LEGS[k]].loc[d] * c[k] for k in range(3))
        if out is None:
            out = pd.DataFrame(0.0, index=idx, columns=row.index)
        out.loc[d] = row.values
    # 逐日归一化到 ≤1（与 combine_weights 口径一致）
    ssum = out.sum(axis=1)
    factor = ssum.where(ssum > 1.0, 1.0).replace(0, 1.0)
    return out.div(factor, axis=0).fillna(0.0)


def main():
    ensure_dirs()
    score, open_w, close_w = aligned_wides()
    legs, prem = _legs(score, close_w)
    eligible = combine(build_filter_masks(legs["double_low"]), ["maturity"])

    leg_w = {
        n: topn_weights(
            legs[n], eligible, N_HOLD, BUFFER, rebalance_freq="W",
            execution_open_wide=open_w,
        )
        for n in ("double_low", "low_premium", "cb_lowvol", "debt_floor")
    }
    leg_nav = {n: _run(leg_w[n], open_w, close_w, 20.0) for n in leg_w}
    green = _green_series(score, close_w, eligible, leg_nav, prem)

    base = list(RP_THREE_DEFAULT_COEFFS)
    static_w = combine_weights([leg_w[n] for n in RP_THREE_LEGS], base)
    trend_w = _dynamic_weights(leg_w, base, green, direction=+1)
    contra_w = _dynamic_weights(leg_w, base, green, direction=-1)

    schemes = {"static_rp": static_w, "trend_tilt": trend_w, "contra_tilt": contra_w}
    out = {"is_end": IS_END, "oos_start": OOS_START, "tilt": TILT,
           "green_share_pct": round(float(green.reindex(score.index).fillna(False).mean()) * 100, 1),
           "schemes": {}}
    for name, w in schemes.items():
        out["schemes"][name] = {
            "cost20": _seg(_run(w, open_w, close_w, 20.0)),
            "cost50": _seg(_run(w, open_w, close_w, 50.0)),
        }

    _report(out)
    stamp = dt.date.today().isoformat()
    path = REPORTS_DIR / f"rp_dynamic_tilt_{stamp}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[rp_dynamic] json: {path}")


def _fmt(m):
    return f"{m.get('cagr_pct')}%/{m.get('max_drawdown_pct')}%/夏普{m.get('sharpe')}"


def _report(out):
    print(f"\n{'='*82}")
    print("RP_three 动态腿间配比研究：regime 灯色调进攻/防守腿")
    print(f"绿灯占比 {out['green_share_pct']}%，倾斜幅度 ±{out['tilt']:.0%}；"
          f"IS ≤{IS_END} OOS ≥{OOS_START}。CAGR/回撤/夏普")
    print(f"{'='*82}")
    print(f"{'方案':<14}{'20bp OOS':<28}{'20bp 全样本':<28}{'50bp OOS':<28}")
    for name, s in out["schemes"].items():
        print(f"{name:<14}{_fmt(s['cost20']['oos']):<28}"
              f"{_fmt(s['cost20']['full']):<28}{_fmt(s['cost50']['oos']):<28}")
    print(f"{'='*82}\n")


if __name__ == "__main__":
    main()

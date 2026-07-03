"""多腿组合策略：进攻+防守+债底风险平价（RP_three），经 OOS 与稳健性验证的候选策略。

研究路径（见 docs/multi_leg_research.md）：
  诊断发现双低单因子夏普已近天花板（OOS 0.69），且双低与债底相关性 0.91、无分散价值。
  扩大信号集后发现三条可搭配的腿：
    low_premium  纯低溢价率——进攻腿，OOS 夏普高(1.1+)但单腿回撤大(-30%)
    cb_lowvol    转债低波——防守腿，OOS 回撤极小(-7%)、夏普稳(0.95)
    debt_floor   债底溢价率——价值腿，夏普稳健(0.9)、成本韧性好
  三腿风险平价组合 OOS 夏普 1.25、回撤 -12.6%，全面优于双低(0.71/-15.3%)，
  且参数(N/buffer)与配比(±30%扰动 std 0.015)均不敏感（2026-07-03 修复引擎后重算口径）。

诚实边界：IS 段夏普仅 0.58、2018-2022 滚动窗口偏弱，OOS 优势部分受益于 2023+ 低溢价/
低波占优的 regime。因此作为与双低【并行】的候选进纸面盘，不无条件替换主策略。

所有信号 wide 越小越优；权重表 date×bond_code，直接喂 run_backtest 的 target_weight_wide。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.portfolio import combine_weights, topn_weights
from src.strategy.signals import _panel, _wide

# RP_three 的三条腿（顺序固定，配比按此顺序）
RP_THREE_LEGS = ("low_premium", "cb_lowvol", "debt_floor")
IS_END = "2022-12-30"

# 固化的风险平价配比（来自 run_portfolio_combo 实测的 IS 段波动倒数，按 RP_THREE_LEGS 顺序）。
# 稳健性已证明配比极不敏感（±30% 扰动 OOS 夏普 std 仅 0.015，等权亦可），故纸面盘等
# 在线场景直接用此固定配比，无需每次重跑各腿回测估配比。研究/回测仍可用 risk_parity_coeffs 现算。
# 2026-07-03 按修复后引擎重估（修复前 cb_lowvol 单腿开头 30 天被引擎回退行为污染，
# 旧值 0.289/0.354/0.357），数值变化在 ±0.002 内，印证配比不敏感。
RP_THREE_DEFAULT_COEFFS = (0.288, 0.356, 0.356)


def leg_signals(index: pd.Index, columns: pd.Index, close_wide: pd.DataFrame) -> dict:
    """构造候选信号腿（date×bond_code，越小越优），对齐到给定 index/columns。

    close_wide 用于时序信号（低波）；其余来自历史双低面板。
    """
    p = _panel()
    price = _wide(p, "bond_price").reindex(index=index, columns=columns)
    prem = _wide(p, "premium_em_pct").reindex(index=index, columns=columns)
    floor = _wide(p, "bond_floor").reindex(index=index, columns=columns).replace(0, np.nan)
    dl = _wide(p, "double_low").reindex(index=index, columns=columns)
    daily_ret = close_wide.reindex(index=index, columns=columns).pct_change()
    return {
        "double_low": dl,
        "low_premium": prem,
        "debt_floor": price / floor,
        # 低波：过去 60 日日收益标准差（min 30），只用 ≤t 数据，引擎 t+1 成交，无未来函数
        "cb_lowvol": daily_ret.rolling(60, min_periods=30).std(),
    }


def is_window_vol(nav: pd.Series) -> float:
    """IS 段（≤2022）周收益年化波动，用于风险平价配比——只用历史段，无前视。"""
    is_nav = nav[nav.index <= IS_END]
    wk = is_nav.resample("W").last().dropna().pct_change().dropna()
    return float(wk.std() * np.sqrt(52)) if len(wk) > 5 else np.nan


def risk_parity_coeffs(leg_navs: dict, names=RP_THREE_LEGS) -> list:
    """风险平价配比 = 各腿 IS 段波动倒数归一化。配比对结果不敏感（±30%扰动 std 0.015），
    等权亦可；此处用风险平价是为口径一致、可解释。"""
    vols = np.array([is_window_vol(leg_navs[n]) for n in names])
    inv = 1.0 / vols
    return (inv / inv.sum()).tolist()


def build_rp_three_weights(
    leg_sigs: dict,
    eligible_wide: pd.DataFrame | None,
    leg_navs: dict | None = None,
    *,
    n_hold: int = 20,
    buffer_mult: float = 2.0,
    coeffs: list | None = None,
) -> pd.DataFrame:
    """构造 RP_three 逐日目标权重表（喂引擎执行一次，不做净值事后混合）。

    leg_sigs   : leg_signals() 的输出
    leg_navs   : 各腿单独净值（仅在 coeffs=None 时用于估风险平价配比）；
                 在线/纸面盘可省略并传 coeffs=RP_THREE_DEFAULT_COEFFS。
    coeffs     : 显式配比（按 RP_THREE_LEGS 顺序）；None 则用 leg_navs 现算风险平价
    """
    if coeffs is None:
        if leg_navs is None:
            raise ValueError("coeffs=None 时必须提供 leg_navs 以估算风险平价配比")
        coeffs = risk_parity_coeffs(leg_navs, RP_THREE_LEGS)
    weights = [topn_weights(leg_sigs[name], eligible_wide, n_hold, buffer_mult)
               for name in RP_THREE_LEGS]
    return combine_weights(weights, coeffs)

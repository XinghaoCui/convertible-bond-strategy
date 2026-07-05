"""多腿组合策略：进攻+防守+债底风险平价（RP_three），与双低并行跟踪的候选策略。

口径（2026-07-05 真全历史面板，935 只券含全部爆雷券，旧幸存者面板数字作废）：
    low_premium  纯低溢价率进攻腿，收益猛但全样本回撤 -31%
    cb_lowvol    转债低波防守腿，OOS 回撤 -6.6%，跨波动窗口稳健
    debt_floor   债底溢价率价值腿
  RP_three 全样本 12.1%/-13.7%/夏普 1.41，IS 1.79 / OOS 0.96 / 50bp OOS 0.72；
  对双低（OOS 0.68 / 50bp 0.47 / 回撤 -16.0%）的优势在回撤与成本韧性，不在收益。
  参数网格无孤峰（OOS [0.84, 1.12]），配比不敏感（等权 1.02 相当）。

诚实边界（2026-07-05 重写）：黄金期在 2019~2021（滚动夏普最高 2.34），近年收敛到
1.0~1.3。旧叙事"IS 弱、吃 2023+ regime"是幸存者面板假象，已作废；regime 信号灯
相关结论一并作废。作为与双低【并行】的候选进纸面盘，不无条件替换主策略。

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
# 在线场景直接用此固定配比，无需每次重跑各腿回测估配比。研究/回测仍可用 risk_parity_coeffs 现算。
# 2026-07-05 按真全历史面板重估（含退市券，935 只）。幸存者面板时代的旧值
# (0.288, 0.356, 0.356) 严重低估了 low_premium 腿在 2019~2021 的真实波动，
# 全域口径下进攻腿只配 14.5%。旧配比作废，与旧面板的一切结论一起重校准。
RP_THREE_DEFAULT_COEFFS = (0.145, 0.458, 0.397)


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
    if not np.isfinite(vols).all() or (vols <= 0).any():
        # NaN/0 波动会顺着倒数归一化变成全 NaN 配比，再经 combine_weights 静默
        # 变成全零权重表（引擎全程空仓）——必须在源头炸出来
        raise ValueError(f"风险平价配比不可得：各腿 IS 段波动 {dict(zip(names, vols))}，"
                         "请检查净值序列是否覆盖 IS 段且长度足够（>5 周）")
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


def build_dl_rp_blend_weights(
    dl_score: pd.DataFrame,
    leg_sigs: dict,
    eligible_wide: pd.DataFrame | None,
    *,
    dl_weight: float = 0.5,
    n_hold: int = 20,
    buffer_mult: float = 2.0,
    coeffs: list | None = None,
) -> pd.DataFrame:
    """双低主腿 与 RP_three 组合的凸混合（默认各半），合成一张权重表走引擎一次。

    动机（2026-07-05 组合层实验，见 docs/factor_scan_2026-07.md 第四节）：主策略偏进攻、
    RP_three 偏防御，二者是收益/风险前沿上的两点。凸混合把双低的高收益与 RP_three 的
    低回撤各取一半：真全域实测（20bp）相对纯双低把回撤从 -18% 砍到 -12%、样本外夏普
    0.73→0.90、50bp 样本外 0.49→0.65，只让出约 1.7 个点年化。作为防御候选并行跟踪，
    不替换主策略——它换的是收益、买的是稳，属策略性格选择而非免费增量。

    dl_score  : 双低分 wide（越小越优），走 topn_weights 选券
    leg_sigs  : leg_signals() 的输出，供 RP_three 用
    dl_weight : 双低主腿占比（默认 0.5），RP_three 占 1-dl_weight
    coeffs    : RP_three 的三腿配比（默认 RP_THREE_DEFAULT_COEFFS）
    """
    if coeffs is None:
        coeffs = list(RP_THREE_DEFAULT_COEFFS)
    dl_w = topn_weights(dl_score, eligible_wide, n_hold, buffer_mult)
    rp3_w = build_rp_three_weights(leg_sigs, eligible_wide, coeffs=coeffs,
                                   n_hold=n_hold, buffer_mult=buffer_mult)
    return combine_weights([dl_w, rp3_w], [dl_weight, 1.0 - dl_weight])


def build_dl_dv_blend_weights(
    dl_score: pd.DataFrame,
    deep_value_score: pd.DataFrame,
    eligible_wide: pd.DataFrame | None,
    *,
    dl_weight: float = 0.5,
    n_hold: int = 20,
    buffer_mult: float = 2.0,
) -> pd.DataFrame:
    """双低主腿 + 深度价值篮子 的凸混合（默认各半），合成一张权重表走引擎一次。

    深度价值篮子 = 低转股价值(深度OTM) + 价格贴近债底（signals.deep_value_signal）。
    2026-07-05 组合层实验（docs/factor_scan_2026-07.md 第五节）：本 blend 全面优于
    RP_three 版 dl_rp_blend——target-weight 路径全 14.5/夏普1.40、样本外夏普 1.01、
    50bp 样本外 0.80，对 dl_rp_blend 14.13/1.37/0.90/0.65，仅回撤略逊。作为更优的防御
    候选并行跟踪，不替换主策略（它抬夏普/样本外但让全样本年化，是滑块更优点、非两指标齐升）。
    注意：deep_value 依赖东财价值序列字段（conv_value_em/bond_floor），与 RP_three 同有
    两周滞后风险，纸面盘用前需过字段覆盖度护栏（generate_signals 已接 _rp_three_signal_date）。
    """
    dl_w = topn_weights(dl_score, eligible_wide, n_hold, buffer_mult)
    dv_w = topn_weights(deep_value_score, eligible_wide, n_hold, buffer_mult)
    return combine_weights([dl_w, dv_w], [dl_weight, 1.0 - dl_weight])

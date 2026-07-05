"""可转债交易规则配置（沪深交易所）。

把交易所、券商、税务规则集中成一个可配置对象，喂给回测引擎。所有费率默认非 0，
任何想把费用调成 0 的做法都要显式传参，避免"默认零成本"造成回测虚高。

规则来源（2024 年口径，若交易所调整需在此更新）：
    - 可转债 T+0 回转交易：上交所/深交所均允许可转债当日买入当日卖出（与股票 T+1 不同）。
    - 印花税：可转债买卖【免征证券交易印花税】，不能套用股票千分之一卖出印花税。
    - 经手费：沪深交易所对可转债现券交易按成交金额双边收取，费率很低（约 0.004%，万 0.4 级别）。
    - 佣金：券商佣金，可转债通常较股票低，按券商实际约定，默认给一个保守值。
    - 涨跌幅：可转债上市【首日】实行临时停牌的盘中阶段限制，非首日日内涨跌幅按交易所规则
      （深市 20%、沪市无单日涨跌幅但有盘中临停机制）。这里用可配置的对称比例做保守近似，
      真实首日/临停规则数据不足，详见 docs/engine_realism.md。
    - 最小交易单位：可转债 1 手 = 10 张，申报数量为 10 张的整数倍。
    - 报价精度（tick）：可转债价格最小变动单位 0.001 元（沪市部分 0.01，按券种不同，可配）。

下游引擎只认这个对象的字段；换规则、做敏感性分析都改这里或传新实例，不在引擎里硬编码。
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CBTradingRules:
    """可转债交易规则与成本配置。费率均为小数（1bp = 0.0001）。"""

    # ---- 交易费用（分项，便于报告拆解；默认非 0）----
    commission_rate: float = 0.0002      # 券商佣金，双边，默认 2bp（保守，按券商实际可下调）
    exchange_fee_rate: float = 0.00004   # 交易所经手费，双边，约万 0.4
    regulatory_fee_rate: float = 0.00002  # 监管/结算等其它规费，双边，保守预留
    stamp_tax_rate: float = 0.0          # 可转债免征印花税，单列以示与股票区别，默认 0 且不应改非 0

    # ---- 滑点 / 价差 / 冲击成本（合并为单边 bp）----
    slippage_bps: float = 5.0            # 单边滑点，买入价上抬、卖出价下压各 slippage_bps

    # ---- 成交约束 ----
    min_lot: int = 10                    # 最小交易单位：1 手 = 10 张，下单数量取整到 min_lot 张
    tick_size: float = 0.001             # 报价最小变动单位（元）
    volume_cap_pct: float | None = None  # 单券单日成交额 ≤ 当日成交额 × 该比例；None 表示不约束
    # 预留字段，当前引擎并未接线：涨跌停约束只认外部传入的 limit_up_wide/limit_down_wide
    # 价格表（见 engine._blocked_by_limit 与 docs/engine_realism.md）。设置本字段暂无效果。
    price_limit_pct: float | None = None

    # ---- 市场制度 ----
    t_plus_zero: bool = True             # 可转债支持 T+0 回转；正股转股所得为 T+1，不套用此项

    @property
    def total_fee_rate(self) -> float:
        """单边总费率（佣金+经手+监管+印花），用于不区分分项时的快速口径。"""
        return (self.commission_rate + self.exchange_fee_rate
                + self.regulatory_fee_rate + self.stamp_tax_rate)

    def fee_on(self, traded_value: float) -> dict[str, float]:
        """对一笔成交金额拆出各项费用。印花税对可转债恒为 0。"""
        v = abs(float(traded_value))
        return {
            "commission": v * self.commission_rate,
            "exchange_fee": v * self.exchange_fee_rate,
            "regulatory_fee": v * self.regulatory_fee_rate,
            "stamp_tax": v * self.stamp_tax_rate,
        }


# 默认规则实例：贴近散户小资金可转债账户的保守成本口径。
DEFAULT_CB_RULES = CBTradingRules()

# 零成本规则：仅用于单元测试或与历史无成本结果对齐，绝不用于实盘前评估。
ZERO_COST_RULES = CBTradingRules(
    commission_rate=0.0, exchange_fee_rate=0.0, regulatory_fee_rate=0.0,
    stamp_tax_rate=0.0, slippage_bps=0.0, min_lot=1, volume_cap_pct=None,
    price_limit_pct=None,
)

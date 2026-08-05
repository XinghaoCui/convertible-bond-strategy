"""主策略现实执行实验。

保持正式仪表盘口径不变，单独把冻结目标、整手、滑点、容量、涨跌停、
未成交重试和保守终值情景接入统一引擎，供私人学习仪表盘预览。
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from src.backtest.benchmark import load_cbond_index
from src.backtest.loader import aligned_wides
from src.backtest.metrics import compute_metrics, trade_metrics
from src.backtest.portfolio import topn_target_builder
from src.backtest.runner import run_cb_backtest
from src.backtest.trading_rules import CBTradingRules
from src.config import DATA_DIR
from src.data.panel import load_all
from src.strategy.filters import main_strategy_eligible
from src.strategy.signals import make_score


@dataclass(frozen=True)
class RealisticConfig:
    initial_capital: float = 100_000.0
    n_hold: int = 20
    buffer_mult: float = 2.0
    volume_cap_pct: float = 0.01
    retry_unfilled_days: int = 2
    fallback_slippage_bps: float = 12.0
    distress_terminal_threshold: float = 90.0
    distress_recovery_pct: float = 0.0


def calibrate_spot_slippage(open_wide: pd.DataFrame,
                            fallback_bps: float = 12.0) -> dict:
    """用09:35盘口代理价相对当日开盘价估计额外执行摩擦。

    AUTO_OPEN 与历史引擎本来就是同一个开盘价，不提供额外信息，因此只使用
    AUTO_SPOT。它仍不是真实券商回报，只能作为跨策略的暂定校准样本。
    """
    path = DATA_DIR / "paper" / "trades.csv"
    empty = {
        "n": 0, "raw_n": 0, "valid_n": 0, "unique_n": 0,
        "median_bps": fallback_bps, "p75_bps": fallback_bps,
        "used_bps": fallback_bps,
        "note": "无足够09:35盘口样本，使用保守兜底值",
    }
    realistic_path = DATA_DIR / "paper" / "fills_realistic.csv"
    trades = pd.DataFrame()
    source = "legacy"
    if realistic_path.exists():
        real = pd.read_csv(realistic_path, dtype={"bond_code": str})
        if not real.empty and {"notes", "price_source", "price"}.issubset(real.columns):
            real = real[
                real["notes"].astype(str).str.startswith("REALISTIC_PAPER_SPOT")
                & real["price_source"].astype(str).isin(["ask", "bid"])
                & real["status"].astype(str).str.upper().isin(["FILLED", "PARTIAL"])
            ].copy()
            if not real.empty:
                trades = pd.DataFrame({
                    "execution_date": real["execution_date"],
                    "bond_code": real["bond_code"],
                    "action": real["action"],
                    "actual_price": real["price"],
                })
                source = "realistic_account"
    if trades.empty:
        if not path.exists():
            return empty
        trades = pd.read_csv(path, dtype={"bond_code": str})
        if trades.empty or "notes" not in trades:
            return empty
        trades = trades[
            trades["notes"].astype(str).str.match(r"^AUTO_SPOT\((ask|bid)@")
            & trades["status"].astype(str).str.upper().eq("FILLED")
        ].copy()
    if trades.empty:
        return empty
    raw_n = int(len(trades))
    trades["date"] = pd.to_datetime(trades["execution_date"], errors="coerce")
    trades["bond_code"] = trades["bond_code"].astype(str).str.zfill(6)
    trades = trades.drop_duplicates(["date", "bond_code", "action", "actual_price"])
    open_long = (open_wide.rename_axis("date").rename_axis("bond_code", axis=1)
                 .stack(future_stack=True)
                 .rename("open").reset_index())
    trades = trades.merge(open_long, on=["date", "bond_code"], how="left")
    actual = pd.to_numeric(trades["actual_price"], errors="coerce")
    opening = pd.to_numeric(trades["open"], errors="coerce")
    valid = actual.notna() & opening.gt(0)
    if not valid.any():
        return empty
    sell = trades["action"].astype(str).str.upper().eq("SELL")
    adverse = pd.Series(
        np.where(sell, (opening - actual) / opening, (actual - opening) / opening),
        index=trades.index,
    )[valid] * 10_000
    median = float(adverse.median())
    p75 = float(adverse.quantile(0.75))
    used = max(float(fallback_bps), round(max(median, 0.0), 1))
    return {
        "n": int(len(adverse)),
        "raw_n": raw_n,
        "valid_n": int(valid.sum()),
        "unique_n": int(len(trades)),
        "median_bps": round(median, 2),
        "p75_bps": round(p75, 2),
        "used_bps": used,
        "note": f"{source} 09:35买一/卖一代理价相对当日开盘，不是真实券商回报",
    }


def execution_wides(open_wide: pd.DataFrame,
                    close_wide: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """构造日成交量和开盘涨跌停近似表。

    普通交易日按前收盘±20%；历史首个可见日缺前收盘时使用上市首日上下限。
    这仍是日线近似，不含盘中临停和集合竞价队列。
    """
    cb = load_all("cb")
    volume = cb.pivot_table(index="date", columns="bond_code", values="volume")
    volume = volume.reindex(index=close_wide.index, columns=close_wide.columns).shift(1)
    # 订单在开盘成交时，当日完整成交量尚不可知。容量上限只能使用上一交易日
    # 已收盘的成交量；缺失值由引擎按“无可靠容量，不成交”处理。
    prev = close_wide.ffill().shift(1)
    limit_up = prev * 1.20
    limit_down = prev * 0.80
    first_visible = close_wide.notna() & prev.isna()
    limit_up = limit_up.mask(first_visible, 157.30)
    limit_down = limit_down.mask(first_visible, 56.70)
    return volume, limit_up, limit_down


def _last_trade_dates() -> dict[str, pd.Timestamp]:
    path = DATA_DIR / "cb_universe" / "cb_universe_latest.csv"
    if not path.exists():
        return {}
    uni = pd.read_csv(path, dtype={"bond_code": str})
    if "last_trade_date" not in uni:
        return {}
    dates = pd.to_datetime(uni["last_trade_date"], errors="coerce")
    return {
        str(code).zfill(6): pd.Timestamp(day)
        for code, day in zip(uni["bond_code"], dates)
        if pd.notna(day)
    }


def run_realistic_baseline(config: RealisticConfig | None = None) -> dict:
    """同时运行正式研究口径和私人预览的现实执行口径。"""
    cfg = config or RealisticConfig()
    score, open_wide, close_wide = aligned_wides()
    raw = make_score("raw").reindex(index=score.index, columns=score.columns)
    eligible = main_strategy_eligible(raw)
    benchmark = load_cbond_index()

    research = run_cb_backtest(
        raw, open_wide, close_wide, n_hold=cfg.n_hold, freq="W",
        cost_bps=10.0, eligible_wide=eligible, buffer_mult=cfg.buffer_mult,
    )

    # 目标权重在信号日生成，执行日不再根据开盘可交易性临时换候补。
    target_builder = topn_target_builder(
        raw, eligible, cfg.n_hold, cfg.buffer_mult, coverage_floor=0.6,
    )
    volume, limit_up, limit_down = execution_wides(open_wide, close_wide)
    calibration = calibrate_spot_slippage(
        open_wide, fallback_bps=cfg.fallback_slippage_bps,
    )
    rules = CBTradingRules(
        slippage_bps=float(calibration["used_bps"]),
        min_lot=10,
        volume_cap_pct=cfg.volume_cap_pct,
    )
    realistic = run_cb_backtest(
        raw, open_wide, close_wide, n_hold=cfg.n_hold, freq="W",
        target_weight_builder=target_builder,
        rules=rules,
        volume_wide=volume,
        limit_up_wide=limit_up,
        limit_down_wide=limit_down,
        initial_capital=cfg.initial_capital,
        last_trade_date=_last_trade_dates(),
        freeze_targets=True,
        retry_unfilled_days=cfg.retry_unfilled_days,
        terminal_value_policy="distress_zero",
        distress_terminal_threshold=cfg.distress_terminal_threshold,
        distress_recovery_pct=cfg.distress_recovery_pct,
    )
    reasons = Counter(e.get("reason", "unknown") for e in realistic.exec_log)
    risk_events = Counter(e.get("event", "unknown") for e in realistic.risk_log)
    cash = realistic.cash_ledger
    diagnostics = {
        "execution_reasons": dict(reasons),
        "risk_events": dict(risk_events),
        "trade_metrics": trade_metrics(realistic),
        "avg_execution_cash_pct": round(float(cash.mean()) * 100, 2) if len(cash) else None,
        "max_execution_cash_pct": round(float(cash.max()) * 100, 2) if len(cash) else None,
        "min_execution_cash_pct": round(float(cash.min()) * 100, 2) if len(cash) else None,
        "slippage_calibration": calibration,
        "known_boundary": (
            "历史公司行为不完整：最后交易日仅少量覆盖；终值采用“最后价<90元则零回收”"
            "压力情景，正常终止仍按最后有效收盘近似。"
        ),
    }
    return {
        "config": asdict(cfg),
        "rules": asdict(rules),
        "research": research,
        "realistic": realistic,
        "research_metrics": compute_metrics(research.nav, research.turnover, benchmark),
        "realistic_metrics": compute_metrics(realistic.nav, realistic.turnover, benchmark),
        "benchmark": benchmark,
        "diagnostics": diagnostics,
    }

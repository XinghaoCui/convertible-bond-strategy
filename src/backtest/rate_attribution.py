"""Pure weekly attribution helpers for rates, the CB index, and the main strategy."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

WEEKS_PER_YEAR = 52.0


def _weekly_last(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").dropna().sort_index()
    values = values[~values.index.duplicated(keep="last")]
    return values.resample("W-FRI").last().dropna()


def build_weekly_frame(
    strategy_nav: pd.Series,
    cb_index: pd.Series,
    cgb_10y_yield_pct: pd.Series,
    equity_index: pd.Series,
) -> pd.DataFrame:
    """Align Friday observations and exclude the still-open current week."""
    levels = pd.concat({
        "strategy_nav": _weekly_last(strategy_nav),
        "cb_index": _weekly_last(cb_index),
        "yield_pct": _weekly_last(cgb_10y_yield_pct),
        "equity_index": _weekly_last(equity_index),
    }, axis=1, join="inner").dropna()
    if levels.empty:
        raise ValueError("No common weekly observations across attribution series")
    last_raw = min(
        pd.Timestamp(s.dropna().index.max()).normalize()
        for s in (strategy_nav, cb_index, cgb_10y_yield_pct, equity_index)
    )
    last_complete_friday = pd.offsets.Week(weekday=4).rollback(last_raw)
    levels = levels.loc[levels.index <= last_complete_friday]
    frame = levels.copy()
    frame["strategy_return"] = frame["strategy_nav"].pct_change()
    frame["cb_return"] = frame["cb_index"].pct_change()
    frame["equity_return"] = frame["equity_index"].pct_change()
    # Yield values are percentage numbers (for example 1.74); 0.01 percentage
    # point equals one basis point.
    frame["yield_change_bp"] = frame["yield_pct"].diff() * 100.0
    frame["active_return"] = frame["strategy_return"] - frame["cb_return"]
    return frame.dropna().sort_index()


def hac_ols(
    frame: pd.DataFrame,
    dependent: str,
    factors: list[str],
    *,
    max_lag: int = 4,
) -> dict:
    """OLS with a Bartlett-kernel Newey-West covariance estimate."""
    data = frame[[dependent, *factors]].replace([np.inf, -np.inf], np.nan).dropna()
    n = len(data)
    k = len(factors) + 1
    if n <= k + max_lag:
        raise ValueError("Not enough observations for HAC regression")
    y = data[dependent].to_numpy(dtype=float)
    x_raw = data[factors].to_numpy(dtype=float)
    x = np.column_stack([np.ones(n), x_raw])
    xtx_inv = np.linalg.pinv(x.T @ x)
    beta = xtx_inv @ x.T @ y
    residual = y - x @ beta

    xu = x * residual[:, None]
    meat = xu.T @ xu
    lag_cap = min(int(max_lag), n - 1)
    for lag in range(1, lag_cap + 1):
        weight = 1.0 - lag / (lag_cap + 1.0)
        gamma = xu[lag:].T @ xu[:-lag]
        meat += weight * (gamma + gamma.T)
    covariance = xtx_inv @ meat @ xtx_inv
    covariance *= n / max(n - k, 1)
    stderr = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    tstat = np.divide(beta, stderr, out=np.full_like(beta, np.nan), where=stderr > 0)

    centered = y - y.mean()
    sst = float(centered @ centered)
    sse = float(residual @ residual)
    r2 = 1.0 - sse / sst if sst > 0 else np.nan
    names = ["intercept", *factors]
    terms = {}
    for idx, name in enumerate(names):
        terms[name] = {
            "coefficient": float(beta[idx]),
            "hac_se": float(stderr[idx]),
            "hac_t": float(tstat[idx]) if np.isfinite(tstat[idx]) else None,
        }
    return {
        "dependent": dependent,
        "factors": factors,
        "n": int(n),
        "max_lag": int(lag_cap),
        "r_squared": float(r2) if np.isfinite(r2) else None,
        "terms": terms,
        "intercept_annualized_pct": float(beta[0] * WEEKS_PER_YEAR * 100.0),
    }


def _compound(values: pd.Series) -> float:
    return float((1.0 + values.dropna()).prod() - 1.0)


def annual_attribution(frame: pd.DataFrame) -> pd.DataFrame:
    """Calendar-year accounting table; the first and last years may be partial."""
    records = []
    for year, group in frame.groupby(frame.index.year):
        if "yield_change_bp" in group:
            # The first weekly row of a calendar year already contains the move
            # from the final observation of the prior year.  Subtracting the
            # first in-year level from the last silently drops that first move.
            # Summing weekly changes preserves the same return window used by
            # the strategy and index columns.
            yield_change_bp = float(group["yield_change_bp"].sum())
            yield_end_pct = float(group["yield_pct"].iloc[-1])
            yield_start_pct = yield_end_pct - yield_change_bp / 100.0
        else:
            yield_start_pct = float(group["yield_pct"].iloc[0])
            yield_end_pct = float(group["yield_pct"].iloc[-1])
            yield_change_bp = (yield_end_pct - yield_start_pct) * 100.0
        strat = _compound(group["strategy_return"])
        cb = _compound(group["cb_return"])
        equity = _compound(group["equity_return"])
        active_geo = (1.0 + strat) / (1.0 + cb) - 1.0 if cb > -1 else np.nan
        active_log = math.log1p(strat) - math.log1p(cb) if strat > -1 and cb > -1 else np.nan
        records.append({
            "year": int(year),
            "weeks": int(len(group)),
            "yield_start_pct": yield_start_pct,
            "yield_end_pct": yield_end_pct,
            "yield_change_bp": yield_change_bp,
            "cb_index_return_pct": cb * 100.0,
            "strategy_return_pct": strat * 100.0,
            "geometric_active_pct": active_geo * 100.0,
            "active_log_contribution_pct": active_log * 100.0,
            "equity_return_pct": equity * 100.0,
        })
    return pd.DataFrame(records)


def rate_regime_summary(frame: pd.DataFrame, *, threshold_bp: float = 5.0) -> pd.DataFrame:
    """Describe returns in falling, stable, and rising weekly-rate regimes."""
    regime = pd.Series("stable", index=frame.index, dtype=object)
    regime.loc[frame["yield_change_bp"] <= -abs(threshold_bp)] = "falling"
    regime.loc[frame["yield_change_bp"] >= abs(threshold_bp)] = "rising"
    records = []
    for label in ("falling", "stable", "rising"):
        group = frame.loc[regime.eq(label)]
        records.append(_regime_record(label, group))
    return pd.DataFrame(records)


def joint_regime_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Four-way rate/equity sign table to expose omitted-variable stories."""
    rate_side = np.where(frame["yield_change_bp"] <= 0, "rates_down", "rates_up")
    equity_side = np.where(frame["equity_return"] >= 0, "equity_up", "equity_down")
    labels = pd.Series(
        [f"{r}_{e}" for r, e in zip(rate_side, equity_side, strict=True)],
        index=frame.index,
    )
    order = [
        "rates_down_equity_up", "rates_down_equity_down",
        "rates_up_equity_up", "rates_up_equity_down",
    ]
    return pd.DataFrame([
        _regime_record(label, frame.loc[labels.eq(label)]) for label in order
    ])


def _regime_record(label: str, group: pd.DataFrame) -> dict:
    def mean_pct(column: str) -> float | None:
        return float(group[column].mean() * 100.0) if len(group) else None

    return {
        "regime": label,
        "weeks": int(len(group)),
        "mean_yield_change_bp": (
            float(group["yield_change_bp"].mean()) if len(group) else None
        ),
        "cb_mean_weekly_pct": mean_pct("cb_return"),
        "strategy_mean_weekly_pct": mean_pct("strategy_return"),
        "active_mean_weekly_pct": mean_pct("active_return"),
        "equity_mean_weekly_pct": mean_pct("equity_return"),
        "cb_positive_week_pct": (
            float(group["cb_return"].gt(0).mean() * 100.0) if len(group) else None
        ),
    }


def rolling_exposures(frame: pd.DataFrame, *, window: int = 52) -> pd.DataFrame:
    """Rolling controlled rate betas and simple strategy market beta."""
    min_periods = max(26, window // 2)
    cb_var = frame["cb_return"].rolling(window, min_periods=min_periods).var()
    strategy_cb_cov = frame["strategy_return"].rolling(window, min_periods=min_periods).cov(
        frame["cb_return"],
    )
    out = pd.DataFrame(index=frame.index)
    out["cb_rate_beta_pct_per_10bp"] = _rolling_controlled_rate_beta(
        frame, "cb_return", window, min_periods,
    )
    out["active_rate_beta_pct_per_10bp"] = _rolling_controlled_rate_beta(
        frame, "active_return", window, min_periods,
    )
    out["strategy_cb_beta"] = strategy_cb_cov / cb_var
    out["cb_rate_correlation"] = frame["cb_return"].rolling(
        window, min_periods=min_periods,
    ).corr(frame["yield_change_bp"])
    return out.replace([np.inf, -np.inf], np.nan)


def _rolling_controlled_rate_beta(
    frame: pd.DataFrame,
    dependent: str,
    window: int,
    min_periods: int,
) -> pd.Series:
    values = pd.Series(np.nan, index=frame.index, dtype=float)
    columns = [dependent, "yield_change_bp", "equity_return"]
    for pos in range(len(frame)):
        left = max(0, pos - window + 1)
        sample = frame.iloc[left:pos + 1][columns].dropna()
        if len(sample) < min_periods:
            continue
        y = sample[dependent].to_numpy(dtype=float)
        x = np.column_stack([
            np.ones(len(sample)),
            sample["yield_change_bp"].to_numpy(dtype=float),
            sample["equity_return"].to_numpy(dtype=float),
        ])
        beta = np.linalg.pinv(x.T @ x) @ x.T @ y
        values.iloc[pos] = beta[1] * 10.0 * 100.0
    return values


def active_performance(frame: pd.DataFrame) -> dict:
    """Tracking-error and capture diagnostics against the CB index."""
    active = frame["active_return"].dropna()
    tracking_error = float(active.std(ddof=1) * math.sqrt(WEEKS_PER_YEAR))
    information_ratio = (
        float(active.mean() * WEEKS_PER_YEAR / tracking_error) if tracking_error > 0 else np.nan
    )
    up = frame.loc[frame["cb_return"] > 0]
    down = frame.loc[frame["cb_return"] < 0]
    return {
        "weeks": int(len(frame)),
        "annualized_arithmetic_active_pct": float(active.mean() * WEEKS_PER_YEAR * 100.0),
        "tracking_error_pct": tracking_error * 100.0,
        "information_ratio": information_ratio if np.isfinite(information_ratio) else None,
        "active_positive_week_pct": float(active.gt(0).mean() * 100.0),
        "up_market_weeks": int(len(up)),
        "up_market_strategy_mean_pct": float(up["strategy_return"].mean() * 100.0),
        "up_market_index_mean_pct": float(up["cb_return"].mean() * 100.0),
        "down_market_weeks": int(len(down)),
        "down_market_strategy_mean_pct": float(down["strategy_return"].mean() * 100.0),
        "down_market_index_mean_pct": float(down["cb_return"].mean() * 100.0),
    }


def model_term_scaled(model: dict, term: str, scale: float) -> dict:
    """Scale a coefficient and HAC error for human-readable units."""
    raw = model["terms"][term]
    return {
        "effect": raw["coefficient"] * scale,
        "hac_se": raw["hac_se"] * scale,
        "hac_t": raw["hac_t"],
    }

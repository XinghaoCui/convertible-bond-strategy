# -*- coding: utf-8 -*-
"""JoinQuant paper-trading version of the baseline convertible-bond strategy.

Copy this file into the JoinQuant strategy editor.

Strategy mapping from the local repo:
    baseline_buffer = raw double-low score + turnover buffer x2

Execution design:
    - 09:05 on the first trading day of each week:
      use the previous trading day's convertible-bond data to build targets.
    - 09:35 on the same day:
      rebalance to target weights in the JoinQuant simulation account.

Notes:
    1. This script is intentionally self-contained. It cannot import the local
       repo's src modules inside JoinQuant.
    2. The local repo applies a maturity>=1Y filter. JoinQuant's public
       convertible-bond daily conversion table does not expose the same
       maturity field in the trading script, so this first version keeps the
       core double-low + buffer logic and logs all targets for manual review.
    3. Keep the local data/paper workflow as the audit ledger. Use JoinQuant
       for external timed execution and simulated fills.

Version:
    2026-06-08 v2: use bond.CONBOND_DAILY_CONVERT directly as the convertible
    universe. Some JoinQuant environments do not support
    get_all_securities(types="conbond"), which would leave the portfolio in
    cash forever.
    2026-06-08 v3: if the account is still empty, retry initial entry on the
    next trading day instead of waiting until the next weekly rebalance day.
    2026-06-08 v4: merge conversion data and price data by 6-digit bond_code.
    JoinQuant get_price(panel=False) may return code formats that do not
    exactly match "110xxx.XSHG", which caused merged_candidates=0.
    2026-06-08 v5: clean numeric fields after merge. Some JoinQuant fields may
    come back as strings with percent signs, commas or spaces; plain
    pd.to_numeric would turn them into NaN and drop all candidates.
"""

from jqdata import *  # noqa: F401,F403 - JoinQuant strategy environment
from jqdata import bond

import pandas as pd


def initialize(context):
    set_option("avoid_future_data", True)
    set_option("use_real_price", True)

    try:
        set_benchmark("000832.XSHG")  # 中证转债指数；若平台不可用则忽略
    except Exception as exc:
        log.warn("benchmark skipped: %s" % exc)

    # Conservative execution assumptions for small-cap convertible bonds.
    g.slippage_rate = 0.005  # 50bp price-related slippage
    try:
        set_slippage(PriceRelatedSlippage(g.slippage_rate))
    except Exception as exc:
        log.warn("slippage setup skipped: %s" % exc)

    g.n_hold = 20
    g.buffer_mult = 2.0
    g.trade_time = "09:35"
    g.min_trade_value = 1000.0
    g.target_weights = {}
    g.should_trade_today = False
    g.signal_date = None
    g.last_candidates = pd.DataFrame()

    run_daily(prepare_targets, time="09:05")
    run_daily(rebalance, time=g.trade_time)
    run_daily(observe, time="14:55")


def prepare_targets(context):
    today = context.current_dt.date()
    signal_date = previous_trading_day(today)
    g.should_trade_today = False
    g.target_weights = {}
    g.signal_date = signal_date
    current = current_convertible_positions(context)
    has_cb_position = len(current) > 0

    if not is_first_trading_day_of_week(today, signal_date) and has_cb_position:
        log.info("not weekly rebalance day: today=%s signal_date=%s" % (today, signal_date))
        return
    if not is_first_trading_day_of_week(today, signal_date) and not has_cb_position:
        log.info("no convertible position yet, retry initial entry: today=%s signal_date=%s" %
                 (today, signal_date))

    candidates = load_double_low_candidates(signal_date)
    g.last_candidates = candidates.copy()
    if candidates.empty:
        log.warn("no candidates on %s" % signal_date)
        return

    ranked = list(candidates["security"])
    band = set(ranked[: int(round(g.n_hold * g.buffer_mult))])

    target = [code for code in ranked if code in current and code in band][: g.n_hold]
    for code in ranked:
        if len(target) >= g.n_hold:
            break
        if code not in target:
            target.append(code)

    if not target:
        log.warn("empty target list on %s" % signal_date)
        return

    weight = 1.0 / len(target)
    g.target_weights = {code: weight for code in target}
    g.should_trade_today = True

    turnover = estimate_turnover(context, g.target_weights)
    log.info("signal_date=%s target_count=%d planned_turnover=%.2f%%" %
             (signal_date, len(target), turnover * 100))
    log.info("top10 double-low: %s" %
             candidates[["security", "name", "close", "premium", "double_low"]].head(10).to_dict("records"))
    log.info("target: %s" % target)
    record(target_count=len(target), planned_turnover=turnover)


def rebalance(context):
    if not g.should_trade_today or not g.target_weights:
        return

    total_value = context.portfolio.total_value
    targets = set(g.target_weights)

    for security in list(context.portfolio.positions.keys()):
        if security not in targets and is_convertible_code(security):
            pos_value = position_value(context, security)
            if pos_value >= g.min_trade_value:
                log.info("SELL target zero: %s value=%.2f" % (security, pos_value))
                order_target_value(security, 0)

    for security, weight in sorted(g.target_weights.items()):
        target_value = total_value * weight
        cur_value = position_value(context, security)
        if abs(target_value - cur_value) < g.min_trade_value:
            continue
        log.info("ORDER %s target_weight=%.2f%% target_value=%.2f current_value=%.2f" %
                 (security, weight * 100, target_value, cur_value))
        order_target_value(security, target_value)

    g.should_trade_today = False


def observe(context):
    total_value = context.portfolio.total_value
    positions = []
    for security, pos in context.portfolio.positions.items():
        if not is_convertible_code(security):
            continue
        value = position_value(context, security)
        if value <= 0:
            continue
        positions.append({
            "security": security,
            "value": round(value, 2),
            "weight_pct": round(value / total_value * 100, 2) if total_value else 0,
            "amount": getattr(pos, "total_amount", 0),
        })
    positions = sorted(positions, key=lambda x: x["weight_pct"], reverse=True)
    log.info("observe total_value=%.2f cash=%.2f cb_positions=%d" %
             (context.portfolio.total_value, context.portfolio.available_cash, len(positions)))
    log.info("positions: %s" % positions[:30])
    record(cb_count=len(positions), cash_pct=context.portfolio.available_cash / total_value if total_value else 0)


def after_trading_end(context):
    log.info("end of day: %s total_value=%.2f cash=%.2f" %
             (context.current_dt.date(), context.portfolio.total_value, context.portfolio.available_cash))


def load_double_low_candidates(signal_date):
    conv = query_convertible_premium(signal_date)
    if conv.empty:
        log.warn("empty CONBOND_DAILY_CONVERT on %s" % signal_date)
        return pd.DataFrame()
    conv["security"] = conv.apply(to_jq_security, axis=1)
    conv["bond_code"] = conv["code"].astype(str).str.zfill(6)
    conv = conv[conv["security"].map(is_convertible_code)].copy()
    conv = conv.drop_duplicates("security")
    if conv.empty:
        log.warn("no convertible securities after code mapping on %s" % signal_date)
        return pd.DataFrame()

    prices = get_price_frame(list(conv["security"]), signal_date)
    if prices.empty:
        log.warn("empty price frame on %s, sample securities=%s" %
                 (signal_date, list(conv["security"].head(5))))
        return pd.DataFrame()

    df = conv.merge(prices, on="bond_code", how="inner", suffixes=("", "_price"))
    raw_merge_rows = len(df)
    raw_sample = df[["bond_code", "security", "close", "premium"]].head(5).to_dict("records") if raw_merge_rows else []

    df["close"] = clean_number_series(df["close"])
    df["premium"] = clean_number_series(df["premium"])
    close_notna = int(df["close"].notna().sum())
    premium_notna = int(df["premium"].notna().sum())
    positive_close_rows = int((df["close"] > 0).sum())
    df = df.dropna(subset=["close", "premium"])
    df = df[(df["close"] > 0)]

    # Some data vendors store rates as decimals. The JoinQuant table is
    # documented as a rate field; this guard keeps the score sane if the unit
    # changes in the platform.
    if not df["premium"].empty and df["premium"].abs().quantile(0.75) < 1:
        df["premium"] = df["premium"] * 100.0

    df["double_low"] = df["close"] + df["premium"]
    df = df.sort_values(["double_low", "security"]).reset_index(drop=True)
    log.info("candidate build: convert_rows=%d price_rows=%d raw_merge_rows=%d "
             "close_notna=%d premium_notna=%d positive_close_rows=%d merged_candidates=%d" %
             (len(conv), len(prices), raw_merge_rows, close_notna, premium_notna,
              positive_close_rows, len(df)))
    if len(df) == 0:
        log.warn("merge sample conv=%s price=%s" %
                 (conv[["bond_code", "security"]].head(5).to_dict("records"),
                  prices[["bond_code", "security"]].head(5).to_dict("records")
                  if "security" in prices.columns else prices[["bond_code"]].head(5).to_dict("records")))
        log.warn("raw numeric sample after merge=%s" % raw_sample)
    return df[["security", "code", "name", "close", "premium", "double_low"]]


def query_convertible_premium(signal_date):
    # The conversion table occasionally lags the trading calendar. Try the
    # signal date first, then walk back a few trading days.
    dates = list(get_trade_days(end_date=signal_date, count=5))
    dates = sorted(dates, reverse=True)
    for d in dates:
        q = query(
            bond.CONBOND_DAILY_CONVERT.code,
            bond.CONBOND_DAILY_CONVERT.name,
            bond.CONBOND_DAILY_CONVERT.exchange_code,
            bond.CONBOND_DAILY_CONVERT.convert_premium_rate,
        ).filter(
            bond.CONBOND_DAILY_CONVERT.date == d
        )
        df = bond.run_query(q)
        if df is None or df.empty:
            continue
        df = df.rename(columns={"convert_premium_rate": "premium"})
        df["code"] = df["code"].astype(str).str.zfill(6)
        if d != signal_date:
            log.warn("CONBOND_DAILY_CONVERT fallback: signal_date=%s data_date=%s" %
                     (signal_date, d))
        return df
    return pd.DataFrame()


def get_price_frame(securities, signal_date):
    rows = []
    batch_size = 200
    for i in range(0, len(securities), batch_size):
        batch = securities[i: i + batch_size]
        try:
            px = get_price(
                batch,
                end_date=signal_date,
                count=1,
                frequency="daily",
                fields=["close"],
                skip_paused=False,
                fq="none",
                panel=False,
            )
        except Exception as exc:
            log.warn("get_price failed on batch %s: %s" % (i, exc))
            continue
        if px is None or len(px) == 0:
            continue
        part = normalize_price_result(px, batch)
        if not part.empty:
            rows.append(part)
    if not rows:
        return pd.DataFrame(columns=["security", "close"])
    return pd.concat(rows, ignore_index=True).drop_duplicates("security")


def normalize_price_result(px, batch):
    df = px.copy()
    if isinstance(df.index, pd.MultiIndex):
        df = df.reset_index()
    if "code" in df.columns:
        df = df.rename(columns={"code": "security"})
    elif "security" not in df.columns:
        # JoinQuant may return one row per requested security without an
        # explicit code column in some environments.
        if len(batch) == len(df):
            df["security"] = batch
        elif len(batch) == 1:
            df["security"] = batch[0]
    if "security" not in df.columns or "close" not in df.columns:
        return pd.DataFrame(columns=["security", "close"])
    df["security"] = df["security"].astype(str)
    df["bond_code"] = df["security"].map(to_bond_code)
    df = df.dropna(subset=["bond_code"])
    return df[["bond_code", "security", "close"]]


def clean_number_series(s):
    """Convert JoinQuant numeric-like values to float robustly."""
    out = s.astype(str)
    out = out.str.replace("\ufeff", "", regex=False)
    out = out.str.replace(",", "", regex=False)
    out = out.str.replace("%", "", regex=False)
    out = out.str.replace("％", "", regex=False)
    out = out.str.replace(" ", "", regex=False)
    out = out.str.replace("\t", "", regex=False)
    out = out.replace({
        "": None,
        "None": None,
        "none": None,
        "nan": None,
        "NaN": None,
        "NULL": None,
        "--": None,
        "-": None,
    })
    return pd.to_numeric(out, errors="coerce")


def to_jq_security(row):
    code = str(row["code"]).zfill(6)
    exchange = str(row.get("exchange_code", "")).upper()
    if exchange in ("XSHG", "SH", "SHSE", "SSE") or code.startswith("11"):
        return code + ".XSHG"
    if exchange in ("XSHE", "SZ", "SZSE") or code.startswith("12"):
        return code + ".XSHE"
    return code + ".XSHG"


def to_bond_code(security):
    s = str(security)
    code = s.split(".")[0].strip()
    if code.isdigit():
        return code.zfill(6)
    return None


def previous_trading_day(today):
    days = list(get_trade_days(end_date=today, count=2))
    if len(days) == 1:
        return days[0]
    if days[-1] == today:
        return days[-2]
    return days[-1]


def is_first_trading_day_of_week(today, signal_date):
    return (today.isocalendar()[0], today.isocalendar()[1]) != (
        signal_date.isocalendar()[0],
        signal_date.isocalendar()[1],
    )


def current_convertible_positions(context):
    return {
        security
        for security, pos in context.portfolio.positions.items()
        if is_convertible_code(security) and getattr(pos, "total_amount", 0) > 0
    }


def estimate_turnover(context, target_weights):
    total_value = context.portfolio.total_value
    if total_value <= 0:
        return 0.0
    securities = set(target_weights) | set(context.portfolio.positions.keys())
    turnover = 0.0
    for security in securities:
        if not is_convertible_code(security):
            continue
        current_weight = position_value(context, security) / total_value
        target_weight = target_weights.get(security, 0.0)
        turnover += abs(target_weight - current_weight)
    return turnover


def position_value(context, security):
    pos = context.portfolio.positions.get(security)
    if pos is None:
        return 0.0
    value = getattr(pos, "value", None)
    if value is not None:
        return float(value)
    price = getattr(pos, "price", 0.0) or 0.0
    amount = getattr(pos, "total_amount", 0.0) or 0.0
    return float(price) * float(amount)


def is_convertible_code(security):
    code = str(security).split(".")[0]
    return code.startswith(("11", "12"))

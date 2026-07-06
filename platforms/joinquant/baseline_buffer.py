# -*- coding: utf-8 -*-
"""JoinQuant baseline convertible-bond paper strategy.

Copy this whole file into the JoinQuant strategy editor.

Goal of this version:
    1. First make JoinQuant data, target generation and orders work.
    2. Keep the strategy simple: double-low score + buffer x2.
    3. Log every important row count so a failed run is easy to diagnose.

Local repo mapping:
    baseline_buffer = double-low + turnover buffer x2

Important difference:
    The local repo also has a maturity>=1Y filter. This JoinQuant version does
    not add it yet. After the simulation account can build positions reliably,
    add stronger risk filters step by step.

2026-07-06 两轮实测最终结论：聚宽回测不支持可转债成交，本脚本降级为候选池对照。
    第一轮（分钟级、10 万资金）：SECINFO 证实 type='conbond' 识别正确、Security 无
      交易单位属性；下单被包装成 StockOrder 强制 100 整数倍（10 张一手的张数全砍成 0）；
      20 只全报"今日停牌"（akshare 核实当天巨量成交）。
    第二轮（天级、1000 万资金）：取整问题消失（4000~5300 张、100 整数倍全被接受），
      但 20 只依然全部"今日停牌"拒单。"天级绕开假停牌"假设证伪。
    证据链闭合：结合 2026-06-10 的旧发现（get_price 对可转债返回全 NaN，被迫改用
      bond 研究库取价），聚宽撮合引擎的行情库里没有可转债数据，研究库
      CONBOND_DAILY_PRICE 有数据但引擎不读它，引擎拿不到报价就把一切可转债判停牌，
      与频率无关。这不是本方代码问题，是平台能力边界。
    处置（按 2026-07-06 预先写死的决策规则）：g.diagnostic_only 默认 True，
      本脚本只跑 09:05 候选池与目标生成（与本地信号交叉对照），不再发注定失败的订单；
      执行证据全部走本地手工记录（src/paper_trading/prepare_fills，见
      docs/paper_trading.md）。若将来要试聚宽模拟交易（实时行情、与回测不同数据路径），
      把 diagnostic_only 改回 False 一试即可，预期不高。
"""

from jqdata import *  # noqa: F401,F403

try:
    from jqdata import bond
except Exception:
    bond = None

import pandas as pd


def initialize(context):
    safe_set_option("avoid_future_data", True)
    safe_set_option("use_real_price", True)

    # 可转债在聚宽里走 'stock' 类型账户（它和股票一样在交易所挂牌、走股票子账户结算，
    # 没有单独的可转债 type；之前误用 type='bond' 会让 set_subportfolios 抛异常回退）。
    # 默认主组合（pindex=0）就是 stock 账户，可转债直接打到主组合即可，无需额外配子账户。
    g.bond_pindex = 0

    try:
        set_benchmark("000832.XSHG")
    except Exception as exc:
        log.warn("set_benchmark skipped: %s" % exc)

    try:
        set_slippage(PriceRelatedSlippage(0.005))
    except Exception as exc:
        log.warn("set_slippage skipped: %s" % exc)

    # 费率必须显式配：可转债免印花税、佣金远低于股票默认值。不配的话聚宽会套用
    # 股票默认费率（含卖出印花税千一），周度换手策略的模拟成本被系统性高估，
    # 与本地回测口径（万2佣金+万0.4经手+免印花税）对不上。
    try:
        set_order_cost(OrderCost(open_tax=0, close_tax=0,
                                 open_commission=0.0002, close_commission=0.0002,
                                 close_today_commission=0.0002, min_commission=1),
                       type="stock")  # 可转债走 stock 账户，费率按可转债口径覆盖
    except Exception as exc:
        log.warn("set_order_cost skipped: %s" % exc)

    g.n_hold = 20
    g.buffer_mult = 2.0
    g.min_order_value = 1000.0
    # 2026-07-06 SECINFO 实测：聚宽回测撮合引擎把可转债当 StockOrder、强制 100 整数倍，
    # 按真实市场 10 张一手下单会被引擎砍成 0。这里迁就引擎设 100；真实市场规则仍是
    # 10 张一手，迁移到真实盘/其他平台时改回 10。
    g.lot_size = 100
    # 2026-07-06 起默认只做诊断：两轮实测（分钟级+天级）证实聚宽回测引擎无可转债行情、
    # 一切可转债订单被判"今日停牌"拒单，发单只会刷屏失败日志。候选池/TOP10/TARGET 日志
    # 照常输出，用于和本地信号交叉对照。要试模拟交易实时路径时改回 False。
    g.diagnostic_only = True
    g.target_weights = {}
    g.candidate_prices = {}
    g.should_trade = False
    g.signal_date = None
    g.last_target = []

    run_daily(prepare_targets, time="09:05")
    run_daily(rebalance, time="09:35")
    run_daily(observe, time="14:55")


def safe_set_option(name, value):
    try:
        set_option(name, value)
    except Exception as exc:
        log.warn("set_option %s skipped: %s" % (name, exc))


def bond_account(context):
    """返回交易可转债用的账户。当前不配任何子账户（'bond' 不是聚宽合法
    subportfolio type，2026-06-29 已回退），g.bond_pindex 固定 0＝主组合；
    保留 subportfolios 读取逻辑只为将来真要分账户时少改代码。

    下单/持仓/估值都从这里取，保证和 g.bond_pindex 指向同一个账户。
    """
    pindex = getattr(g, "bond_pindex", 0)
    try:
        subs = getattr(context, "subportfolios", None)
        if subs is not None and len(subs) > pindex:
            return subs[pindex]
    except Exception:  # noqa: BLE001
        pass
    return context.portfolio


def prepare_targets(context):
    today = as_date(context.current_dt.date())
    signal_date = previous_trading_day(today)
    g.signal_date = signal_date
    g.should_trade = False
    g.target_weights = {}

    current = current_cb_positions(context)
    if current and not is_weekly_rebalance_day(today, signal_date):
        log.info("skip non-weekly day: today=%s signal_date=%s current_cb=%d" %
                 (today, signal_date, len(current)))
        return
    if not current and not is_weekly_rebalance_day(today, signal_date):
        log.info("no cb position yet, retry initial entry on non-weekly day: today=%s signal_date=%s" %
                 (today, signal_date))

    candidates = build_candidates(signal_date)
    if candidates.empty:
        log.warn("no candidates built for signal_date=%s" % signal_date)
        return
    if len(candidates) < g.n_hold:
        log.warn("too few candidates: %d < %d" % (len(candidates), g.n_hold))
        return

    ranked = list(candidates["security"])
    band = set(ranked[: int(round(g.n_hold * g.buffer_mult))])
    target = [s for s in ranked if s in current and s in band][: g.n_hold]
    for security in ranked:
        if len(target) >= g.n_hold:
            break
        if security not in target:
            target.append(security)

    weight = 1.0 / len(target)
    g.target_weights = dict((s, weight) for s in target)
    g.last_target = target
    g.should_trade = not g.diagnostic_only
    # Signal-day close per security, used as a fallback to size lots when the live
    # price is unavailable at execution time.
    g.candidate_prices = dict(zip(candidates["security"], candidates["close"]))

    turnover = estimate_turnover(context, g.target_weights)
    log.info("TARGET_READY signal_date=%s target_count=%d planned_turnover=%.2f%% diagnostic_only=%s" %
             (signal_date, len(target), turnover * 100, g.diagnostic_only))
    log.info("TOP10 %s" %
             candidates[["security", "name", "close", "premium_rate", "double_low"]].head(10).to_dict("records"))
    log.info("TARGET %s" % target)
    dump_security_info_once(target[:3])
    record(target_count=len(target), planned_turnover=turnover)


def dump_security_info_once(securities):
    """One-time introspection: print get_security_info for the first few targets.

    诊断"开仓数量必须是100的整数倍 + StockOrder 停牌"：聚宽似乎把可转债当股票撮合。
    打印 type（应为 'convertible_bond'）和交易单位，确认聚宽这个环境到底把它识别成什么，
    以及最小下单单位是 10 张还是 100 股。一次性打印，不刷屏。
    """
    if getattr(g, "_secinfo_dumped", False):
        return
    g._secinfo_dumped = True
    for security in securities:
        try:
            info = get_security_info(security)
            fields = {}
            for attr in ("type", "name", "start_date", "end_date"):
                fields[attr] = getattr(info, attr, None)
            # 不同版本交易单位属性名可能不同，多探几个
            for attr in ("min_volume", "lot", "trade_unit", "round_lot"):
                val = getattr(info, attr, None)
                if val is not None:
                    fields[attr] = val
            log.info("SECINFO %s -> %s" % (security, fields))
        except Exception as exc:  # noqa: BLE001
            log.warn("SECINFO %s failed: %s" % (security, exc))


def dump_bond_tables_once():
    """One-time introspection: print bond-DB table names and price-table columns.

    close_notna=0 means get_price returns all-nan close for convertible bonds, so
    we switch to the bond price DB table. Table/column names vary across JoinQuant
    versions, so dump what this environment actually exposes to pin it down in one run.
    """
    if getattr(g, "_bond_tables_dumped", False):
        return
    g._bond_tables_dumped = True
    if bond is None:
        log.warn("BOND_TABLES bond module unavailable")
        return
    names = [n for n in dir(bond) if n.isupper() and ("BOND" in n or "CONV" in n)]
    log.info("BOND_TABLES candidates=%s" % names)
    for name in names:
        table = getattr(bond, name, None)
        cols = [c for c in dir(table) if not c.startswith("_")] if table is not None else []
        price_like = [c for c in cols if any(k in c.lower() for k in ("close", "price"))]
        if price_like:
            log.info("BOND_TABLE %s price_like_columns=%s" % (name, price_like))


def build_candidates(signal_date):
    dump_bond_tables_once()
    conv = query_convert_table(signal_date)
    if conv.empty:
        return pd.DataFrame()

    conv["bond_code"] = conv["code"].map(normalize_bond_code)
    conv = conv.dropna(subset=["bond_code"]).copy()
    conv["security"] = conv.apply(to_jq_security, axis=1)
    conv = conv[conv["security"].map(is_cb_security)].drop_duplicates("security")

    conv["premium_rate"] = clean_number_series(conv["premium_rate"])
    valid_premium = int(conv["premium_rate"].notna().sum())
    conv = conv.dropna(subset=["premium_rate"])
    if not conv.empty and conv["premium_rate"].abs().quantile(0.75) < 1:
        conv["premium_rate"] = conv["premium_rate"] * 100.0

    prices = query_close_prices(list(conv["security"]), signal_date)
    if prices.empty:
        log.warn("price query returned empty on %s" % signal_date)
        return pd.DataFrame()

    df = conv.merge(prices, on="security", how="inner", suffixes=("", "_px"))
    raw_merge_rows = len(df)
    df["close"] = clean_number_series(df["close"])
    close_notna = int(df["close"].notna().sum())
    positive_close = int((df["close"] > 0).sum())
    df = df.dropna(subset=["close", "premium_rate"])
    df = df[df["close"] > 0].copy()
    df["double_low"] = df["close"] + df["premium_rate"]
    df = df.sort_values(["double_low", "security"]).reset_index(drop=True)

    log.info("CANDIDATE_BUILD signal_date=%s conv_rows=%d premium_notna=%d price_rows=%d "
             "raw_merge_rows=%d close_notna=%d positive_close=%d final_candidates=%d" %
             (signal_date, len(conv), valid_premium, len(prices), raw_merge_rows,
              close_notna, positive_close, len(df)))
    if len(df) == 0:
        log.warn("conv_sample=%s" %
                 conv[["code", "security", "premium_rate"]].head(8).to_dict("records"))
        log.warn("price_sample=%s" %
                 prices[["security", "close"]].head(8).to_dict("records"))
    return df[["security", "code", "name", "close", "premium_rate", "double_low"]]


def query_convert_table(signal_date):
    if bond is None:
        log.warn("jqdata.bond is unavailable in this JoinQuant environment")
        return pd.DataFrame()

    dates = list(get_trade_days(end_date=signal_date, count=7))
    dates = [as_date(d) for d in dates]
    for d in sorted(dates, reverse=True):
        try:
            q = query(
                bond.CONBOND_DAILY_CONVERT.code,
                bond.CONBOND_DAILY_CONVERT.name,
                bond.CONBOND_DAILY_CONVERT.exchange_code,
                bond.CONBOND_DAILY_CONVERT.convert_premium_rate,
            ).filter(
                bond.CONBOND_DAILY_CONVERT.date == d
            )
            df = bond.run_query(q)
        except Exception as exc:
            log.warn("CONBOND_DAILY_CONVERT query failed on %s: %s" % (d, exc))
            continue
        if df is None or df.empty:
            continue
        df = df.rename(columns={"convert_premium_rate": "premium_rate"})
        if d != signal_date:
            log.warn("convert table fallback: signal_date=%s data_date=%s" % (signal_date, d))
        log.info("CONVERT_TABLE date=%s rows=%d columns=%s sample=%s" %
                 (d, len(df), list(df.columns), df.head(3).to_dict("records")))
        return df
    log.warn("CONBOND_DAILY_CONVERT empty in recent 7 trading days before %s" % signal_date)
    return pd.DataFrame()


def query_close_prices(securities, signal_date):
    # Primary: pull close from the bond daily-price DB table. JoinQuant get_price
    # on convertible bonds for a single day often returns all-nan close (this was
    # the actual cause of close_notna=0). The bond DB table is the same source and
    # date convention as the convert-premium table that already works.
    table_px = query_convert_price_table(securities, signal_date)
    if not table_px.empty and int(table_px["close"].notna().sum()) > 0:
        return table_px

    rows = []
    for i in range(0, len(securities), 200):
        batch = securities[i: i + 200]
        part = query_price_batch(batch, signal_date)
        if not part.empty:
            rows.append(part)
    if rows:
        merged = pd.concat(rows, ignore_index=True).drop_duplicates("security")
        if int(pd.to_numeric(merged["close"], errors="coerce").notna().sum()) > 0:
            return merged

    # Fallback: slower but easier to diagnose when batch get_price shape changes.
    # Iterate the FULL list ， the old [:300] cap silently dropped the tail of the
    # universe in DB row order, shifting the candidate pool by whatever the DB
    # happened to return first.
    log.warn("PRICE_FALLBACK one-by-one get_price for %d securities (slow path)" %
             len(securities))
    rows = []
    for security in securities:
        one = query_price_one(security, signal_date)
        if one is not None:
            rows.append(one)
    if rows:
        return pd.DataFrame(rows).drop_duplicates("security")
    return pd.DataFrame(columns=["security", "close"])


def query_convert_price_table(securities, signal_date):
    """Pull convertible-bond close from the bond daily-price DB table.

    Tries the known JoinQuant bond price tables and close-like columns. Returns a
    DataFrame with columns [security, close]; empty if nothing usable is found.
    """
    if bond is None:
        return pd.DataFrame(columns=["security", "close"])

    table_names = ["CONBOND_DAILY_PRICE", "CONBOND_DAILY", "BOND_DAILY_PRICE"]
    close_fields = ["close", "close_price", "closeprice", "pre_close"]

    dates = sorted({as_date(d) for d in get_trade_days(end_date=signal_date, count=7)}, reverse=True)
    for table_name in table_names:
        table = getattr(bond, table_name, None)
        if table is None:
            continue
        code_attr = getattr(table, "code", None)
        date_attr = getattr(table, "date", None)
        if code_attr is None or date_attr is None:
            continue
        close_attr = None
        close_name = None
        for fname in close_fields:
            attr = getattr(table, fname, None)
            if attr is not None:
                close_attr, close_name = attr, fname
                break
        if close_attr is None:
            continue

        for d in dates:
            try:
                q = query(code_attr, close_attr).filter(date_attr == d)
                df = bond.run_query(q)
            except Exception as exc:
                log.warn("%s query failed on %s: %s" % (table_name, d, exc))
                break  # table exists but query shape is wrong; try next table
            if df is None or df.empty:
                continue
            df = df.rename(columns={close_name: "close", "code": "raw_code"})
            df["bond_code"] = df["raw_code"].map(normalize_bond_code)
            df = df.dropna(subset=["bond_code"])
            df["security"] = df["raw_code"].astype(str).map(_code_to_security)
            df["close"] = clean_number_series(df["close"])
            df = df[df["security"].isin(set(securities))]
            notna = int(df["close"].notna().sum())
            log.info("PRICE_TABLE table=%s field=%s date=%s rows=%d close_notna=%d" %
                     (table_name, close_name, d, len(df), notna))
            if close_name == "pre_close":
                log.warn("PRICE_TABLE using pre_close as close on %s -- prices lag one day" % d)
            if notna > 0:
                if d != signal_date:
                    log.warn("price table fallback: signal_date=%s data_date=%s" % (signal_date, d))
                return df[["security", "close"]].drop_duplicates("security")
    return pd.DataFrame(columns=["security", "close"])


def _code_to_security(raw_code):
    """JoinQuant security id from a bond table code, e.g. '123114.XSHE' or '123114'."""
    text = str(raw_code).strip()
    if "." in text and text.split(".")[-1].upper() in ("XSHE", "XSHG"):
        code = normalize_bond_code(text)
        return code + "." + text.split(".")[-1].upper() if code else text
    code = normalize_bond_code(text)
    if not code:
        return text
    if code.startswith(("12", "123", "127", "128")):
        return code + ".XSHE"
    return code + ".XSHG"


def query_price_batch(batch, signal_date):
    try:
        px = get_price(
            batch,
            start_date=signal_date,
            end_date=signal_date,
            frequency="daily",
            fields=["close"],
            skip_paused=False,
            fq=None,
            panel=False,
        )
    except Exception as exc:
        log.warn("batch get_price failed: start=%s size=%d err=%s" % (batch[:3], len(batch), exc))
        return pd.DataFrame(columns=["security", "close"])
    return normalize_price_frame(px, batch)


def query_price_one(security, signal_date):
    try:
        px = get_price(
            security,
            start_date=signal_date,
            end_date=signal_date,
            frequency="daily",
            fields=["close"],
            skip_paused=False,
            fq=None,
            panel=False,
        )
        df = normalize_price_frame(px, [security])
        if not df.empty:
            return df.iloc[0].to_dict()
    except Exception as exc:
        log.warn("single get_price failed: %s %s" % (security, exc))
    return None


def normalize_price_frame(px, batch):
    if px is None or len(px) == 0:
        return pd.DataFrame(columns=["security", "close"])
    df = px.copy()
    if isinstance(df.index, pd.MultiIndex):
        df = df.reset_index()
    else:
        df = df.reset_index()
    if "code" in df.columns:
        df = df.rename(columns={"code": "security"})
    if "security" not in df.columns:
        if len(df) == len(batch):
            df["security"] = batch
        elif len(batch) == 1:
            df["security"] = batch[0]
    if "close" not in df.columns or "security" not in df.columns:
        log.warn("unexpected price frame columns=%s sample=%s" %
                 (list(df.columns), df.head(3).to_dict("records")))
        return pd.DataFrame(columns=["security", "close"])
    df["security"] = df["security"].astype(str)
    return df[["security", "close"]]


def rebalance(context):
    if not g.should_trade or not g.target_weights:
        return
    account = bond_account(context)
    pindex = getattr(g, "bond_pindex", 0)
    total_value = account.total_value
    targets = set(g.target_weights)

    # Sell: anything held that is no longer a target. order_target(.,0) closes the
    # full position regardless of lot rounding or value, so always clear ， the old
    # min_order_value gate left sub-1000-yuan leftovers in the account forever.
    for security in list(account.positions.keys()):
        if security not in targets and is_cb_security(security):
            cur_value = position_value(context, security)
            log.info("ORDER_SELL %s target=0 current_value=%.2f" % (security, cur_value))
            order_target(security, 0, pindex=pindex)

    # Size all target orders first, then execute reductions BEFORE additions:
    # the target weights sum to 100% with no cash buffer, so if an underweight
    # bond (early in code order) is bought before an overweight one is trimmed,
    # the buy gets cut by insufficient cash and the freed cash idles for a week.
    planned = []
    n_tiny = 0
    for security, weight in sorted(g.target_weights.items()):
        target_value = total_value * weight
        cur_value = position_value(context, security)
        if abs(target_value - cur_value) < g.min_order_value:
            continue
        # 不再用 get_current_data().paused 硬跳过：聚宽回测里可转债的 paused 字段不可靠，
        # 会对正常交易的活跃券系统性误报停牌（实测 2026-05-06 三房/闻泰/旺能/新港等 20 只
        # 目标券全被误判 paused=True，但 akshare 行情显示当天成交量数百万至千万张、根本没停牌），
        # 一旦硬跳过会导致整组目标券被拦、账户一直全现金。真停牌的券由下游两道真护栏兜底：
        # 拿不到价 -> SKIP_NO_PRICE，下单量不足一手 -> SKIP_TINY；order_target 对真停牌券本就不会成交。
        if is_paused(security):
            log.info("PAUSED_FLAG %s（聚宽 paused 标记，仅记录不跳过）" % security)
        price = live_price(security)
        if price is None or price <= 0:
            log.warn("SKIP_NO_PRICE %s" % security)
            continue
        target_shares = _round_lot(target_value / price, g.lot_size)
        if target_shares <= 0:
            n_tiny += 1
            log.info("SKIP_TINY %s target_value=%.2f price=%.3f -> 0 lots" %
                     (security, target_value, price))
            continue
        cur_shares = current_shares(context, security)
        planned.append((security, weight, target_value, price, target_shares, cur_shares))

    if n_tiny and not planned:
        # 全部目标都被 lot 取整砍成 0：不是策略问题，是初始资金买不起一手（lot_size × 价格）。
        # 聚宽引擎按 100 整数倍时，10 万资金 20 只等权每只 5 千连一手约 1.2 万都不够。
        log.warn("ALL_SKIP_TINY %d 只目标全部不足一手（lot_size=%d），初始资金买不起最小交易单位，"
                 "建议把回测初始资金提高到 1,000,000 以上再测" % (n_tiny, g.lot_size))

    reductions = [p for p in planned if p[4] < p[5]]
    additions = [p for p in planned if p[4] >= p[5]]
    for security, weight, target_value, price, target_shares, _cur in reductions + additions:
        side = "TRIM" if target_shares < _cur else "BUY"
        log.info("ORDER_%s %s target_weight=%.2f%% target_value=%.2f price=%.3f shares=%d" %
                 (side, security, weight * 100, target_value, price, target_shares))
        order_target(security, target_shares, pindex=pindex)
    g.should_trade = False


def _round_lot(shares, lot_size):
    """Floor a desired share count to a whole number of lots."""
    try:
        lots = int(float(shares) // lot_size)
    except Exception:  # noqa: BLE001
        return 0
    return max(0, lots) * lot_size


def is_paused(security):
    """读取聚宽 paused 标记，仅供诊断记录用，不再用于硬跳过下单。

    聚宽回测里可转债的 paused 字段不可靠（对正常交易券系统性误报 True），所以
    rebalance 里只 log 不拦单，真停牌由 live_price/_round_lot/order_target 兜底。
    """
    try:
        cd = get_current_data()
        info = cd[security]
        return bool(getattr(info, "paused", False))
    except Exception:  # noqa: BLE001 - if unknown, don't block the order
        return False


def live_price(security):
    """Best-effort execution price: live snapshot first, signal-day close as fallback."""
    try:
        cd = get_current_data()
        info = cd[security]
        for attr in ("last_price", "day_open", "pre_close"):
            val = getattr(info, attr, None)
            if val is not None and float(val) > 0:
                return float(val)
    except Exception:  # noqa: BLE001
        pass
    val = g.candidate_prices.get(security)
    try:
        return float(val) if val is not None and float(val) > 0 else None
    except Exception:  # noqa: BLE001
        return None


def observe(context):
    account = bond_account(context)
    total_value = account.total_value
    positions = []
    for security, pos in account.positions.items():
        if not is_cb_security(security):
            continue
        value = position_value(context, security)
        if value <= 0:
            continue
        positions.append({
            "security": security,
            "value": round(value, 2),
            "weight_pct": round(value / total_value * 100, 2) if total_value else 0.0,
            "amount": getattr(pos, "total_amount", 0),
        })
    positions = sorted(positions, key=lambda x: x["weight_pct"], reverse=True)
    log.info("OBSERVE total_value=%.2f cash=%.2f cb_positions=%d positions=%s" %
             (account.total_value, account.available_cash,
              len(positions), positions[:30]))
    record(cb_count=len(positions), cash_pct=account.available_cash / total_value if total_value else 0.0)


def after_trading_end(context):
    account = bond_account(context)
    log.info("END total_value=%.2f cash=%.2f last_target_count=%d" %
             (account.total_value, account.available_cash, len(g.last_target)))


def clean_number_series(s):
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
    code = normalize_bond_code(row.get("code"))
    if not code:
        return ""
    exchange = str(row.get("exchange_code", "")).upper()
    if exchange in ("XSHE", "SZ", "SZSE") or code.startswith(("12", "123", "127", "128")):
        return code + ".XSHE"
    return code + ".XSHG"


def normalize_bond_code(value):
    text = str(value).split(".")[0].strip()
    digits = "".join(ch for ch in text if ch.isdigit())
    if not digits:
        return None
    return digits.zfill(6)[-6:]


def is_cb_security(security):
    code = str(security).split(".")[0]
    return code.startswith(("11", "12"))


def as_date(value):
    try:
        return value.date()
    except Exception:
        return value


def previous_trading_day(today):
    days = [as_date(d) for d in get_trade_days(end_date=today, count=3)]
    days = sorted(days)
    if not days:
        return today
    if days[-1] == today and len(days) >= 2:
        return days[-2]
    return days[-1]


def is_weekly_rebalance_day(today, signal_date):
    return (today.isocalendar()[0], today.isocalendar()[1]) != (
        signal_date.isocalendar()[0],
        signal_date.isocalendar()[1],
    )


def current_shares(context, security):
    positions = bond_account(context).positions
    if security not in positions:
        return 0
    return getattr(positions[security], "total_amount", 0) or 0


def current_cb_positions(context):
    out = set()
    for security, pos in bond_account(context).positions.items():
        if is_cb_security(security) and getattr(pos, "total_amount", 0) > 0:
            out.add(security)
    return out


def estimate_turnover(context, target_weights):
    account = bond_account(context)
    total_value = account.total_value
    if total_value <= 0:
        return 0.0
    securities = set(target_weights) | set(account.positions.keys())
    turnover = 0.0
    for security in securities:
        if not is_cb_security(security):
            continue
        turnover += abs(target_weights.get(security, 0.0) - position_value(context, security) / total_value)
    return turnover


def position_value(context, security):
    # JoinQuant's positions.get(missing_key) returns an empty Position AND logs a
    # compat warning, flooding the log. Check membership first so we only touch
    # keys that genuinely exist.
    positions = bond_account(context).positions
    if security not in positions:
        return 0.0
    pos = positions[security]
    if pos is None:
        return 0.0
    value = getattr(pos, "value", None)
    if value is not None:
        return float(value)
    price = getattr(pos, "price", 0.0) or 0.0
    amount = getattr(pos, "total_amount", 0.0) or 0.0
    return float(price) * float(amount)

"""阶段 1 第二步：批量抓取转债与正股日线，存本地，做覆盖检查。

用法（仓库根）：
    python -m src.data.fetch_daily            # 抓当前可交易全域
    python -m src.data.fetch_daily --limit 20 # 只抓前 20 只（按双低分），用于验证
    python -m src.data.fetch_daily --refresh   # 忽略已存在文件，强制重抓

特点：
    - 增量续传：已抓且足够新的标的直接跳过，断了重跑只补缺的
    - 单券失败不致命：记下来继续，最后汇总失败清单
    - 礼貌限速，避开 SSL 不稳的 eastmoney 行情主机
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from src.config import REPORTS_DIR, ensure_dirs
from src.data.daily import (
    fetch_cb_daily,
    fetch_stock_daily,
    polite_sleep,
)
from src.data.quality import is_active
from src.data.storage import daily_exists_fresh, load_latest_universe, save_daily


def _select_targets(limit: int | None) -> pd.DataFrame:
    """从最新全域快照里选当前可交易券，按双低分升序（策略关心的优先）。"""
    uni = load_latest_universe()
    active = uni[is_active(uni)].copy()
    active = active.sort_values("double_low_score", na_position="last")
    if limit:
        active = active.head(limit)
    return active


MAX_FETCH_WORKERS = 8


def run(limit: int | None = None, refresh: bool = False, workers: int = 1) -> dict:
    if not 1 <= workers <= MAX_FETCH_WORKERS:
        raise ValueError(f"workers must be between 1 and {MAX_FETCH_WORKERS}")
    ensure_dirs()
    targets = _select_targets(limit)
    # 探测新鲜度必须用全量活跃券挑最活跃的：--limit 截断后的目标集是"双低分最低
    # 的前 N 只"，退化回 06-24 教训里被禁止的按双低分挑探测券（低双低分高度集中在
    # 退市/停牌区，会把 floor 错钉在旧日期）。
    probe_pool = _select_targets(None) if limit else targets
    fresh_floor, _ = (None, False) if refresh else _source_freshness_floor(probe_pool)

    bond_codes = targets["bond_code"].dropna().astype(str).tolist()
    stock_codes = sorted(set(targets["stock_code"].dropna().astype(str).tolist()))
    print(f"[fetch_daily] 目标：{len(bond_codes)} 只转债 / {len(stock_codes)} 只正股"
          + (f"（limit={limit}）" if limit else ""))

    cb_ok, cb_skip, cb_fail = _fetch_loop(
        "cb", bond_codes, fetch_cb_daily, refresh, fresh_floor, workers=workers,
    )
    stk_ok, stk_skip, stk_fail = _fetch_loop(
        "stock", stock_codes, fetch_stock_daily, refresh, fresh_floor, workers=workers,
    )

    summary = {
        "run_date": dt.date.today().isoformat(),
        "n_bonds_target": len(bond_codes),
        "n_stocks_target": len(stock_codes),
        "cb": {"ok": cb_ok, "skip": cb_skip, "fail": cb_fail},
        "stock": {"ok": stk_ok, "skip": stk_skip, "fail": stk_fail},
    }
    _write_summary(summary)
    _print_summary(summary)
    return summary


def _fetch_one(kind, code, fetcher) -> bool:
    try:
        df = fetcher(code)
        if df is None or df.empty:
            return False
        save_daily(kind, code, df)
        return True
    except Exception:  # noqa: BLE001 - 单券失败不致命
        return False
    finally:
        polite_sleep()


def _fetch_loop(kind, codes, fetcher, refresh, fresh_floor, workers: int = 1):
    ok, skipped, failed = 0, 0, []
    pending = []
    for code in codes:
        if not refresh and daily_exists_fresh(kind, code, fresh_floor):
            skipped += 1
            continue
        pending.append(code)

    if workers == 1:
        results = (_fetch_one(kind, code, fetcher) for code in pending)
    else:
        pool = ThreadPoolExecutor(max_workers=min(workers, len(pending) or 1))
        results = pool.map(lambda code: _fetch_one(kind, code, fetcher), pending)

    try:
        for completed, (code, succeeded) in enumerate(zip(pending, results), 1):
            if succeeded:
                ok += 1
            else:
                failed.append(code)
            processed = skipped + completed
            if processed % 25 == 0 or processed == len(codes):
                print(
                    f"    [{kind}] 进度 {processed}/{len(codes)}  "
                    f"成功{ok} 跳过{skipped} 失败{len(failed)}"
                )
    finally:
        if workers != 1:
            pool.shutdown(wait=True)

    # Keep failure reports deterministic even when fetches ran concurrently.
    if failed:
        failed_set = set(failed)
        failed = [code for code in codes if code in failed_set]
    if not pending and codes:
        print(
            f"    [{kind}] 进度 {len(codes)}/{len(codes)}  "
            f"成功0 跳过{skipped} 失败0"
        )
    return ok, skipped, failed


def _source_freshness_floor(targets: pd.DataFrame, probe_n: int = 12) -> tuple[str, bool]:
    """增量新鲜度下限：探测数据源真实最新交易日，本地没到这天的才重抓。

    旧逻辑用固定的"今天-7天"做下限：一旦数据源滞后几天，本地最后日期会持续
    落在这个窗口里被判定为"够新"而跳过，新数据永远补不进来（信号日因此冻住）。
    改为探测若干只活跃券，取它们日线的最大日期当下限，既保留增量续传省时，
    又能在数据源出新数据时自动补齐。探测全失败再回退到旧的 7 天窗口。

    探测券必须按成交额挑，不能按双低分挑（2026-06-24 的教训）：双低分最低的券
    高度集中在退市/强赎/停牌/低流动性区，这些券数据源给的"最新日期"本就偏旧
    （可能停在几个月前），用它们探测会把 floor 错误地拽到很旧的日期，导致所有
    活跃券被误判"已够新"而跳过真实新数据。按成交额降序挑最活跃的券，它们的
    日线几乎一定更新到数据源真实最新交易日。

    返回 (floor, probed)：probed=True 表示 floor 来自探测成功（即真实全市场
    最新交易日，可用作裁剪上限）；probed=False 表示回退窗口，不可当真实最新日。
    """
    probe_df = targets.copy()
    if "amount" in probe_df.columns and probe_df["amount"].notna().any():
        probe_df = probe_df.sort_values("amount", ascending=False, na_position="last")
    codes = probe_df["bond_code"].dropna().astype(str).head(probe_n).tolist()
    latest: pd.Timestamp | None = None
    for code in codes:
        try:
            df = fetch_cb_daily(code)
        except Exception:  # noqa: BLE001 - 探测失败不致命
            continue
        finally:
            polite_sleep()
        if df is None or df.empty:
            continue
        # 探测抓到的就是最新日线，顺手入库；主循环随后按新鲜度跳过它们，
        # 避免同一只券一天抓两遍（探测抓完丢弃、循环再抓的旧浪费）
        save_daily("cb", code, df)
        last = pd.to_datetime(df["date"], errors="coerce").max()
        if pd.notna(last) and (latest is None or last > latest):
            latest = last
    if latest is None:
        floor = _recent_trading_floor()
        print(f"[fetch_daily] 数据源最新日期探测失败，回退新鲜度下限：{floor}")
        return floor, False
    floor = latest.date().isoformat()
    # 注意措辞：floor 只用于"跳过已够新的标的"，不做任何裁剪，新券的领先日线照常入库
    #（旧打印宣称"领先数据不入库"与实现不符，06-17 已决定 fetch 层不裁剪、护栏放信号层）。
    print(f"[fetch_daily] 数据源最新交易日：{floor}（本地未达此日期的标的将重抓）")
    return floor, True


def _recent_trading_floor() -> str:
    """兜底新鲜度下限：最近 7 天内有数据就算新（粗略覆盖周末与假期）。"""
    return (dt.date.today() - dt.timedelta(days=7)).isoformat()


def _write_summary(summary: dict) -> None:
    path = REPORTS_DIR / f"daily_fetch_{summary['run_date']}.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[fetch_daily] 抓取汇总：{path}")


def _print_summary(s: dict) -> None:
    print("\n===== 日线抓取摘要 =====")
    print(f"转债：成功 {s['cb']['ok']} / 跳过 {s['cb']['skip']} / 失败 {len(s['cb']['fail'])}")
    print(f"正股：成功 {s['stock']['ok']} / 跳过 {s['stock']['skip']} / 失败 {len(s['stock']['fail'])}")
    if s["cb"]["fail"]:
        print("转债失败样例：", s["cb"]["fail"][:10])
    if s["stock"]["fail"]:
        print("正股失败样例：", s["stock"]["fail"][:10])
    print("========================\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="只抓前 N 只（按双低分）")
    ap.add_argument("--refresh", action="store_true", help="忽略已存在文件，强制重抓")
    ap.add_argument(
        "--workers", type=int, default=1,
        help=f"并发抓取数（1-{MAX_FETCH_WORKERS}，默认1；公共接口建议不超过4）",
    )
    args = ap.parse_args()
    run(limit=args.limit, refresh=args.refresh, workers=args.workers)

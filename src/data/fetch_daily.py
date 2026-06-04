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


def run(limit: int | None = None, refresh: bool = False) -> dict:
    ensure_dirs()
    targets = _select_targets(limit)
    fresh_floor = None if refresh else _recent_trading_floor()

    bond_codes = targets["bond_code"].dropna().astype(str).tolist()
    stock_codes = sorted(set(targets["stock_code"].dropna().astype(str).tolist()))
    print(f"[fetch_daily] 目标：{len(bond_codes)} 只转债 / {len(stock_codes)} 只正股"
          + (f"（limit={limit}）" if limit else ""))

    cb_ok, cb_skip, cb_fail = _fetch_loop("cb", bond_codes, fetch_cb_daily, refresh, fresh_floor)
    stk_ok, stk_skip, stk_fail = _fetch_loop("stock", stock_codes, fetch_stock_daily, refresh, fresh_floor)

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


def _fetch_loop(kind, codes, fetcher, refresh, fresh_floor):
    ok, skipped, failed = 0, 0, []
    for i, code in enumerate(codes, 1):
        if not refresh and daily_exists_fresh(kind, code, fresh_floor):
            skipped += 1
            continue
        try:
            df = fetcher(code)
            if df is None or df.empty:
                failed.append(code)
            else:
                save_daily(kind, code, df)
                ok += 1
        except Exception as exc:  # noqa: BLE001 - 单券失败不致命
            failed.append(code)
        polite_sleep()
        if i % 25 == 0:
            print(f"    [{kind}] 进度 {i}/{len(codes)}  成功{ok} 跳过{skipped} 失败{len(failed)}")
    return ok, skipped, failed


def _recent_trading_floor() -> str:
    """增量新鲜度下限：最近 7 天内有数据就算新（粗略覆盖周末与假期）。"""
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
    args = ap.parse_args()
    run(limit=args.limit, refresh=args.refresh)

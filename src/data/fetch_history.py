"""历史全域回补：把已退市券的日线、价值序列、下修记录一次性补进本地。

背景（2026-07-04）：历史面板只回溯当前可交易券，2019 年中横截面只剩 1 只券，
2018~2019 回测实际只持有 1 只券。涨到强赎退市的赢家全不在样本里，早年数字被
系统性压低。实测数据源对退市券完整提供三类历史（日线/价值序列/下修记录），
本模块把 universe 快照里的历史券批量补齐。

已退市券的数据是最终态：日线文件存在即跳过，价值序列与下修记录用永久缓存，
所以本模块天然可断点续跑，跑多少次都只补缺的。

用法（仓库根）：
    py -3.14 -B -m src.data.fetch_history            # 全部历史券
    py -3.14 -B -m src.data.fetch_history --limit 20 # 试跑
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from src.config import DATA_DIR, REPORTS_DIR, ensure_dirs
from src.data.daily import cb_symbol, fetch_cb_daily
from src.data.double_low import fetch_adj_logs, fetch_value_analysis
from src.data.quality import is_active
from src.data.storage import daily_exists_fresh, load_latest_universe, save_daily

# "已定稿"名册：只有经本模块全量抓取过的历史券日线才算最终态、可跳过。
# 旧逻辑"文件存在即跳过"有个洞：券在存续期内由 fetch_daily 写过日线，退市后
# 文件还停在退市前最后一次抓取，末段（含强赎末期行情）永远补不进来。
FINALIZED_REGISTRY = DATA_DIR / "daily" / "cb_history_finalized.json"

# 项目每日抓取流程的启用日。早于此日退市的券，其日线文件只可能来自本模块的
# 全量回补（fetch_daily 只抓活跃券），首次建名册时可直接视为定稿。
PROJECT_DAILY_OPS_START = "2026-06-01"


def _history_codes(uni) -> list[str]:
    """历史券代码清单：非可交易、已上市过、且能映射到沪深交易所（11x/12x）。

    "已公告未上市"的待发新券也会落进 ~is_active（无行情无溢价率），但它们不是
    退市券：抓必失败、还会提前吃进永久口径缓存，故按 is_listed 排除。
    """
    hist = uni[~is_active(uni)]
    if "is_listed" in hist.columns:
        hist = hist[hist["is_listed"].fillna(False).astype(bool)]
    codes = hist["bond_code"].dropna().astype(str).str.zfill(6)
    return sorted(c for c in codes.unique() if cb_symbol(c) is not None)


def _load_finalized() -> set[str]:
    if not FINALIZED_REGISTRY.exists():
        return set()
    try:
        return set(json.loads(FINALIZED_REGISTRY.read_text(encoding="utf-8")))
    except Exception:  # noqa: BLE001 - 名册损坏当空处理，最多多抓一轮
        return set()


def _save_finalized(codes: set[str]) -> None:
    FINALIZED_REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    tmp = FINALIZED_REGISTRY.with_suffix(".tmp")
    tmp.write_text(json.dumps(sorted(codes), ensure_ascii=False, indent=0),
                   encoding="utf-8")
    tmp.replace(FINALIZED_REGISTRY)


def _seed_finalized(codes: list[str]) -> set[str]:
    """首次建名册：日线尾日早于每日抓取启用日的存量文件只可能来自全量回补，视为定稿。

    尾日落在项目运营期内的（=运营期内退市、文件由 fetch_daily 写下的中途态）
    不入名册，会被重抓一次补齐退市前最后几天。
    """
    from src.data.storage import load_daily

    seeded = set()
    ops_start = pd.Timestamp(PROJECT_DAILY_OPS_START)
    for code in codes:
        df = load_daily("cb", code)
        if df is None or df.empty:
            continue
        if pd.to_datetime(df["date"], errors="coerce").max() < ops_start:
            seeded.add(code)
    return seeded


def _fetch_daily_one(code: str, finalized: set[str]) -> tuple[str, str]:
    """抓单只历史券日线。必须串行调用：sina 日线接口经 py_mini_racer(V8) 解 token，
    V8 隔离区不是线程安全的，4 线程并发会让整个 Python 进程原生崩溃
    （2026-07-05 实测 HIST_RC=3 + mini_racer.dll 栈转储）。"""
    if daily_exists_fresh("cb", code, None) and code in finalized:
        return code, "skip"
    try:
        df = fetch_cb_daily(code)
    except Exception as exc:  # noqa: BLE001 - 单券失败不致命
        return code, f"err:{str(exc)[:80]}"
    if df is None or df.empty:
        return code, "fail"
    save_daily("cb", code, df)
    finalized.add(code)
    return code, f"ok:{len(df)}"


def _warm_caches_one(code: str) -> dict:
    """价值序列 + 下修记录（requests 通道，线程安全，可并行）。永久缓存口径。"""
    out = {"code": code, "va_rows": 0, "adj_rows": 0}
    try:
        va = fetch_value_analysis(code, min_last_date=None)
        out["va_rows"] = 0 if va is None else int(len(va))
    except Exception as exc:  # noqa: BLE001
        out["error"] = str(exc)[:120]
    try:
        adj = fetch_adj_logs(code, max_age_days=None)
        out["adj_rows"] = 0 if adj is None else int(len(adj))
    except Exception as exc:  # noqa: BLE001
        out.setdefault("error", str(exc)[:120])
    return out


def run(limit: int | None = None, workers: int = 4) -> dict:
    ensure_dirs()
    uni = load_latest_universe()
    codes = _history_codes(uni)
    if limit:
        codes = codes[:limit]
    print(f"[fetch_history] 历史券目标 {len(codes)} 只（universe 非可交易、已上市、11x/12x）")

    finalized = _load_finalized()
    if not finalized and FINALIZED_REGISTRY.exists() is False:
        finalized = _seed_finalized(codes)
        if finalized:
            print(f"[fetch_history] 首次建定稿名册：{len(finalized)} 只存量回补文件视为最终态；"
                  f"运营期内退市的券将重抓一次补齐尾段")

    # 阶段一：日线串行（mini_racer 线程不安全，见 _fetch_daily_one 注释）
    daily_status: dict[str, str] = {}
    for i, code in enumerate(codes, 1):
        _, status = _fetch_daily_one(code, finalized)
        daily_status[code] = status
        if i % 50 == 0:
            ok = sum(1 for s in daily_status.values() if s.startswith("ok"))
            print(f"    [fetch_history] 日线进度 {i}/{len(codes)}（新抓 {ok}）")
    _save_finalized(finalized)

    # 阶段二：价值序列 + 下修记录并行（requests 通道线程安全）
    rows, done = [], 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_warm_caches_one, c) for c in codes]
        for fut in as_completed(futures):
            r = fut.result()
            r["daily"] = daily_status.get(r["code"], "skip")
            rows.append(r)
            done += 1
            if done % 50 == 0:
                print(f"    [fetch_history] 缓存进度 {done}/{len(codes)}")

    n_daily_ok = sum(1 for r in rows if str(r["daily"]).startswith("ok"))
    n_daily_skip = sum(1 for r in rows if r["daily"] == "skip")
    n_daily_fail = sum(1 for r in rows
                       if r["daily"] == "fail" or str(r["daily"]).startswith("err"))
    n_va = sum(1 for r in rows if r["va_rows"] > 0)
    errors = [r for r in rows if r.get("error")]
    summary = {
        "run_date": dt.date.today().isoformat(),
        "n_targets": len(codes),
        "daily": {"ok": n_daily_ok, "skip": n_daily_skip, "fail": n_daily_fail},
        "va_covered": n_va,
        "errors": errors[:20],
        "n_errors": len(errors),
    }
    path = REPORTS_DIR / f"history_backfill_{summary['run_date']}.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[fetch_history] 日线 新抓{n_daily_ok} 已有跳过{n_daily_skip} 失败{n_daily_fail}；"
          f"价值序列覆盖 {n_va}/{len(codes)}；异常 {len(errors)}")
    print(f"[fetch_history] 汇总：{path}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    run(limit=args.limit, workers=args.workers)

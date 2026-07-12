"""阶段 1 入口：拉全市场可转债列表，多源合并，存快照，跑质量检查并出报告。

用法（在仓库根目录）：
    python -m src.data.fetch_cb_list

流程：
    1. 逐个数据源抓取（akshare 基准、集思录补风控、新浪补流动性）；
       集思录是执行守门关键源，失败或覆盖塌缩时保留旧快照并停止本轮
    2. 合并成规范全域表，计算双低分
    3. 存本地快照（CSV + parquet）
    4. 跑数据质量检查，把报告写到 reports/，并在终端打印摘要
"""
from __future__ import annotations

import datetime as dt
import json
import math

import pandas as pd

from src.config import CB_UNIVERSE_DIR, REPORTS_DIR, ensure_dirs
from src.data.merge import merge_universe
from src.data.quality import render_report, run_quality_checks
from src.data.sources.akshare_source import AkshareSource
from src.data.sources.jisilu_source import JisiluSource
from src.data.sources.ninwin_source import NinwinSource
from src.data.storage import save_universe_snapshot


MIN_JSL_ROWS = 50
MIN_JSL_COVERAGE_RATIO = 0.8
MIN_AK_ROWS = 500
MIN_AK_COVERAGE_RATIO = 0.8


def _previous_universe_count() -> int | None:
    latest = CB_UNIVERSE_DIR / "cb_universe_latest.csv"
    if not latest.exists():
        return None
    try:
        old = pd.read_csv(latest, usecols=["bond_code"], dtype={"bond_code": str})
        return int(old["bond_code"].dropna().astype(str).nunique())
    except (OSError, ValueError, pd.errors.ParserError):
        return None


def _previous_jsl_count() -> int | None:
    latest = CB_UNIVERSE_DIR / "cb_universe_latest.csv"
    if not latest.exists():
        return None
    try:
        old = pd.read_csv(latest, usecols=["in_redeem_universe"])
    except (OSError, ValueError, pd.errors.ParserError):
        return None
    values = old["in_redeem_universe"]
    if values.dtype == bool:
        active = values.fillna(False)
    else:
        active = values.fillna("").astype(str).str.strip().str.lower().isin(
            {"true", "1", "yes"}
        )
    return int(active.sum())


def _validate_jsl_snapshot(frame: pd.DataFrame | None,
                           previous_count: int | None = None) -> None:
    """JSL is execution-critical; an empty/partial snapshot must not replace the last good one."""
    required = {"bond_code", "redeem_status", "maturity_date"}
    if frame is None or frame.empty or not required.issubset(frame.columns):
        raise RuntimeError("集思录强赎快照为空或缺关键字段，保留上一版全域表并停止本轮")
    count = int(frame["bond_code"].dropna().astype(str).nunique())
    floor = MIN_JSL_ROWS
    if previous_count:
        floor = max(floor, math.ceil(previous_count * MIN_JSL_COVERAGE_RATIO))
    if count < floor:
        raise RuntimeError(f"集思录强赎快照异常塌缩：{count} < 安全下限 {floor}，拒绝覆盖")


def _validate_ak_snapshot(frame: pd.DataFrame | None,
                          previous_count: int | None = None) -> None:
    """The primary universe must not silently collapse before a latest-file write."""
    required = {"bond_code", "bond_name", "stock_code"}
    if frame is None or frame.empty or not required.issubset(frame.columns):
        raise RuntimeError("东财可转债全域快照为空或缺关键字段，保留上一版并停止本轮")
    count = int(frame["bond_code"].dropna().astype(str).nunique())
    floor = MIN_AK_ROWS
    if previous_count:
        floor = max(floor, math.ceil(previous_count * MIN_AK_COVERAGE_RATIO))
    if count < floor:
        raise RuntimeError(f"东财可转债全域快照异常塌缩：{count} < 安全下限 {floor}，拒绝覆盖")


def _today() -> str:
    return dt.date.today().isoformat()


def fetch_and_check(snapshot_date: str | None = None) -> dict:
    """执行完整的拉取-合并-存档-检查流程，返回质量检查结果。"""
    ensure_dirs()
    snapshot_date = snapshot_date or _today()
    print(f"[fetch_cb_list] 快照日期：{snapshot_date}")

    # --- 1. 各源抓取 ---
    akshare = AkshareSource()
    jisilu = JisiluSource()
    ninwin = NinwinSource()  # 当前 available=False，仅占位

    print("[fetch_cb_list] 抓取 akshare（东财一览表 + 新浪实时）...")
    ak_df = akshare.fetch_universe()
    _validate_ak_snapshot(ak_df, _previous_universe_count())
    print(f"    -> {len(ak_df)} 行")

    try:
        print("[fetch_cb_list] 抓取集思录（强赎/到期/规模）...")
        jsl_df = jisilu.fetch_universe()
        _validate_jsl_snapshot(jsl_df, _previous_jsl_count())
        print(f"    -> {len(jsl_df)} 行")
    except Exception as exc:  # noqa: BLE001 - execution-critical source fails closed
        raise RuntimeError(f"集思录强赎/到期数据不可用，本轮拒绝覆盖最新快照：{exc!r}") from exc

    if not ninwin.available:
        print("[fetch_cb_list] 宁稳网未接入，跳过（交叉校验源，留作后续）")

    # --- 2. 合并 ---
    universe = merge_universe(ak_df, jsl_df, snapshot_date)
    print(f"[fetch_cb_list] 合并后全域表：{len(universe)} 行 x {universe.shape[1]} 列")

    # --- 3. 存档 ---
    written = save_universe_snapshot(universe, snapshot_date)
    for kind, path in written.items():
        print(f"    存档[{kind}]：{path}")

    # --- 4. 质量检查 + 报告 ---
    res = run_quality_checks(universe, snapshot_date)
    report_md = render_report(res)
    report_path = REPORTS_DIR / f"data_quality_{snapshot_date}.md"
    report_path.write_text(report_md, encoding="utf-8")
    json_path = REPORTS_DIR / f"data_quality_{snapshot_date}.json"
    json_path.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[fetch_cb_list] 质量报告：{report_path}")

    _print_summary(res)
    return res


def _print_summary(res: dict) -> None:
    print("\n===== 数据质量摘要 =====")
    print(f"全域记录：{res['n_rows']}（含历史券 {res['n_historical']}） 当前可交易：{res['n_active']} 重复主键：{res['duplicate_bond_code']}")
    print(f"双低分可算（可交易口径）：{res.get('double_low_computable_pct_active', 'NA')}%")
    cov = res["coverage"]
    print(f"覆盖：已上市 {cov['listed']} / 集思录 {cov['in_redeem_universe']} / 新浪 {cov['in_spot_universe']}")
    print("关键列缺失率（可交易口径）：", res.get("missing_pct_active", {}))
    print("========================\n")


if __name__ == "__main__":
    fetch_and_check()

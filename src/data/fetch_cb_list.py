"""阶段 1 入口：拉全市场可转债列表，多源合并，存快照，跑质量检查并出报告。

用法（在仓库根目录）：
    python -m src.data.fetch_cb_list

流程：
    1. 逐个数据源抓取（akshare 基准、集思录补风控、新浪补流动性），单源失败不致命
    2. 合并成规范全域表，计算双低分
    3. 存本地快照（CSV + parquet）
    4. 跑数据质量检查，把报告写到 reports/，并在终端打印摘要
"""
from __future__ import annotations

import datetime as dt
import json

from src.config import REPORTS_DIR, ensure_dirs
from src.data.merge import merge_universe
from src.data.quality import render_report, run_quality_checks
from src.data.sources.akshare_source import AkshareSource
from src.data.sources.jisilu_source import JisiluSource
from src.data.sources.ninwin_source import NinwinSource
from src.data.storage import save_universe_snapshot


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
    print(f"    -> {len(ak_df)} 行")

    jsl_df = None
    try:
        print("[fetch_cb_list] 抓取集思录（强赎/到期/规模）...")
        jsl_df = jisilu.fetch_universe()
        print(f"    -> {len(jsl_df)} 行")
    except Exception as exc:  # noqa: BLE001 - 单源失败降级
        print(f"    !! 集思录抓取失败，降级跳过：{exc!r}")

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

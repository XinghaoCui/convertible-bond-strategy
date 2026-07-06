"""把待成交订单汇成一张待填表，并把填好的真实成交并进总台账。

用法（仓库根）：
    # 1. 汇总各策略最新待成交订单，生成待填表 data/paper/fills_todo.csv
    python -m src.paper_trading.prepare_fills

    # 2. 在 fills_todo.csv 里填好 actual_price / actual_amount / status 后并入总台账
    python -m src.paper_trading.prepare_fills --commit

本工具只搬运本地台账，不连券商、不真实下单。它解决的是执行证据期的填写门槛：
不用再手工从各策略目录里逐个抄 order_id 和计划价，一条命令把所有待成交行汇到一处，
用户只需填实际成交价和金额，再一条命令并回 data/paper/trades.csv 供复盘/周报算真实滑点。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.paper_trading.generate_signals import PAPER_DIR, TRADE_COLUMNS, TRADES_PATH
from src.paper_trading.run_daily import DEFAULT_STRATEGIES

FILLED_STATUSES = {"FILLED", "PARTIAL"}
SKIPPED_STATUSES = {"SKIPPED", "CANCELLED", "FAILED"}
DEFAULT_STAGING = PAPER_DIR / "fills_todo.csv"
# 待填表里由用户填写的列：汇总时统一清空，保证是干净的"待填"状态
BLANK_FOR_FILL = ["execution_date", "actual_price", "actual_amount", "reason", "slippage_bp", "notes"]


def _logged_order_ids(trades_path: Path) -> set[str]:
    """已写进总台账的 order_id 集合（这些订单不再重复汇进待填表）。"""
    trades_path = Path(trades_path)
    if not trades_path.exists():
        return set()
    df = pd.read_csv(trades_path, dtype=str)
    if df.empty or "order_id" not in df.columns:
        return set()
    return set(df["order_id"].dropna().astype(str))


def _template_hits(paper_dir: Path):
    """遍历 paper_dir 下所有 <日期>/<策略>/trades_template.csv，产出 (日期串, 策略, 路径)。"""
    for tmpl in Path(paper_dir).glob("*/*/trades_template.csv"):
        date_name = tmpl.parent.parent.name
        try:
            pd.Timestamp(date_name)
        except ValueError:
            continue  # 非日期目录（如 weekly/）跳过
        yield date_name, tmpl.parent.name, tmpl


def _latest_template(paper_dir: Path, strategy: str) -> Path | None:
    """某策略按信号日期取最新一份 trades_template.csv；没有则 None。"""
    hits = [(date, path) for date, strat, path in _template_hits(paper_dir) if strat == strategy]
    if not hits:
        return None
    return max(hits, key=lambda x: x[0])[1]


def gather_pending(strategies: list[str] | None = None, paper_dir: Path = PAPER_DIR,
                   trades_path: Path = TRADES_PATH) -> pd.DataFrame:
    """汇总各策略最新 trades_template.csv 的待成交行，剔除已记录 order_id。

    返回列即 TRADE_COLUMNS：保留 order_id / 计划价 / 计划金额等，把待填列统一清空、
    status 置 PLANNED，交给用户填实际成交价。已写进 trades.csv 的订单不再出现。
    """
    paper_dir = Path(paper_dir)
    strategies = strategies or list(DEFAULT_STRATEGIES)
    logged = _logged_order_ids(trades_path)
    frames = []
    for strat in strategies:
        tmpl = _latest_template(paper_dir, strat)
        if tmpl is None:
            continue
        frames.append(pd.read_csv(tmpl, dtype={"order_id": str, "bond_code": str}))
    if not frames:
        return pd.DataFrame(columns=TRADE_COLUMNS)
    out = pd.concat(frames, ignore_index=True).reindex(columns=TRADE_COLUMNS)
    out = out[~out["order_id"].astype(str).isin(logged)].reset_index(drop=True)
    for col in BLANK_FOR_FILL:
        out[col] = ""
    out["status"] = "PLANNED"
    return out


def _is_ready(row: pd.Series) -> bool:
    """这一行是否已经定性、可以进总台账。

    可进账的两种情形：填了正的实际成交价（真成交了），或状态标为未成交类
    （SKIPPED/CANCELLED/FAILED，记录未成交原因）。仍是 PLANNED 且没填价的行不进账。
    """
    status = str(row.get("status", "")).strip().upper()
    if status in SKIPPED_STATUSES:
        return True
    ap = row.get("actual_price")
    if ap is None or ap == "" or pd.isna(ap):
        return False
    try:
        return float(ap) > 0
    except (TypeError, ValueError):
        return False


def commit_fills(staging_path, trades_path: Path = TRADES_PATH) -> int:
    """把待填表里已定性的行并进 trades.csv：按 order_id 去重替换、原子写。返回并入行数。

    staging_path 接受 CSV 路径或现成 DataFrame（auto_fills 直接传表、免中转文件）。
    """
    if isinstance(staging_path, pd.DataFrame):
        staging = staging_path.copy()
    else:
        staging = pd.read_csv(staging_path, dtype={"order_id": str, "bond_code": str})
    if staging.empty:
        return 0
    ready = staging[staging.apply(_is_ready, axis=1)].reindex(columns=TRADE_COLUMNS)
    if ready.empty:
        return 0
    trades_path = Path(trades_path)
    if trades_path.exists():
        existing = pd.read_csv(trades_path, dtype={"order_id": str, "bond_code": str})
    else:
        existing = pd.DataFrame(columns=TRADE_COLUMNS)
    if not existing.empty and "order_id" in existing.columns:
        existing = existing[~existing["order_id"].astype(str).isin(set(ready["order_id"].astype(str)))]
    merged = pd.concat([existing, ready], ignore_index=True).reindex(columns=TRADE_COLUMNS)
    # 先写临时文件再原子替换：中途崩溃不会留下半截的 trades.csv
    tmp = trades_path.with_suffix(".tmp")
    merged.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(trades_path)
    return int(len(ready))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="汇总待填成交行 / 把填好的真实成交并进 trades.csv")
    parser.add_argument("--commit", nargs="?", const=str(DEFAULT_STAGING), default=None,
                        help="把填好的待填表并进 trades.csv（默认读 data/paper/fills_todo.csv）")
    parser.add_argument("--out", default=str(DEFAULT_STAGING),
                        help="待填表输出路径（默认 data/paper/fills_todo.csv）")
    parser.add_argument("--strategies", nargs="+", default=None,
                        help="只汇总指定策略；缺省自动发现全部有信号的策略")
    args = parser.parse_args()

    if args.commit is not None:
        n = commit_fills(args.commit)
        print(f"[prepare_fills] 已并入 trades.csv：{n} 行（来源 {args.commit}）")
        print("[prepare_fills] 现在可跑 review_daily（不带 --assume-paper-filled）和 weekly_report 看真实滑点。")
        return

    pending = gather_pending(strategies=args.strategies)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pending.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[prepare_fills] 待填成交行 {len(pending)} 条 -> {out_path}")
    if len(pending):
        print("[prepare_fills] 请在该文件填 actual_price（真实成交价）、actual_amount（成交金额），"
              "把 status 改成 FILLED/PARTIAL/SKIPPED，再跑 --commit 并入台账。")
    else:
        print("[prepare_fills] 没有待填成交行（可能所有最新订单已在 trades.csv，或当日无调仓）。")


if __name__ == "__main__":
    main()

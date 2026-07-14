"""晚间闭环编排器：一条命令跑完 数据更新 -> 面板重建 -> 信号/日报/仪表盘。

用法（仓库根）：
    python -m src.paper_trading.evening_loop           # 交易日跑全链，非交易日退出
    python -m src.paper_trading.evening_loop --force   # 忽略交易日守门强制跑

配套 Windows 计划任务（每个交易日 20:00 自动跑），见 docs/paper_trading.md。

为什么交易日必须是完整六步链：信号读的 data/daily/double_low_panel.csv 只有
build_double_low 会写；只跑 fetch_daily 不重建面板，信号就建在旧面板上
（本项目反复踩过的新鲜度病）。JSL 状态快照和三家官方公告源会分别刷新；其中任一
失败都不再进入行情和信号链。后续步骤仍按首个非零返回码立即停链，坏数据不往下传。
"""
from __future__ import annotations

import argparse
import datetime as dt
import subprocess
import sys
import time
from pathlib import Path

from src.paper_trading.auto_fills import _is_trading_day, _load_calendar

REPO_ROOT = Path(__file__).resolve().parents[2]

# 完整六步链，顺序即依赖顺序
STEPS = [
    ("src.data.fetch_cb_list", []),
    ("src.data.fetch_redemption_announcements", []),
    ("src.data.fetch_daily", []),
    ("src.data.build_panel", []),
    # --include-historical 必带：不带就只用现存券重建面板，935 只真全历史面板会塌回
    # 315 只、2019 年只剩 1 只，幸存者灾难复发、回测数字全假（2026-07-06 实测踩雷）。
    # 历史券缓存是永久最终态，带上它只是多读缓存、不重抓，代价很小。
    ("src.data.build_double_low", ["--include-historical"]),
    ("src.paper_trading.run_daily", ["--assume-paper-filled", "--update-positions"]),
]

# 公司公告会在周末发布。非交易日晚间也刷新发现源与官方证据，但不重建行情面板、
# 不做常规调仓；下一交易日早盘成交前还会再刷新一次并执行守门。
RISK_STEPS = STEPS[:2]


def _subprocess_runner(module: str, args: list[str]) -> int:
    """默认执行器：同解释器子进程跑模块，返回退出码。"""
    cmd = [sys.executable, "-B", "-m", module, *args]
    return subprocess.call(cmd, cwd=REPO_ROOT)


def run(force: bool = False, trading_day: bool | None = None, runner=None) -> dict:
    """跑晚间闭环。trading_day/runner 参数供测试注入；生产用默认值。"""
    if trading_day is None:
        today = dt.date.today()
        calendar = _load_calendar()
        if calendar is None:
            print("[evening] 警告：无交易日历，退化为工作日判断")
        trading_day = _is_trading_day(today, calendar)
    runner = runner or _subprocess_runner
    reason = None
    if not trading_day and not force:
        reason = "risk_refresh_only"
        print("[evening] 非交易日：只刷新强赎发现与官方证据")

    def execute(module: str, args: list[str]) -> int:
        t0 = time.time()
        print(f"[evening] 开始 {module} {' '.join(args)}".rstrip())
        rc = runner(module, args)
        elapsed = time.time() - t0
        print(f"[evening] 结束 {module} rc={rc} 耗时 {elapsed:.0f}s")
        return rc

    # JSL 快照是一条发现线；fetch_redemption_announcements 内部独立查询 CNInfo、SSE、SZSE
    # 三家官方源。即使 JSL 失败，也必须用上一版 universe 尝试官方源；全部尝试后再决定停链。
    risk_failures = []
    for module, args in RISK_STEPS:
        rc = execute(module, args)
        if rc != 0:
            risk_failures.append((module, rc))
    if risk_failures:
        failed_step, rc = risk_failures[0]
        print(f"[evening] 强赎刷新未完整成功，停链：{risk_failures}；"
              "修复后重跑本命令即可（各步均可安全重跑）")
        return {"ok": False, "failed_step": failed_step, "rc": rc,
                "risk_failures": risk_failures}

    if reason:
        print("[evening] 非交易日强赎刷新完成")
        return {"ok": True, "reason": reason}

    for module, args in STEPS[len(RISK_STEPS):]:
        rc = execute(module, args)
        if rc != 0:
            print(f"[evening] {module} 失败（rc={rc}），停链：坏数据不往下传，"
                  "修复后重跑本命令即可（各步均可安全重跑）")
            return {"ok": False, "failed_step": module, "rc": rc}
    print("[evening] 全链完成：数据、面板、信号、日报、仪表盘都已更新")
    return {"ok": True}


def main() -> None:
    parser = argparse.ArgumentParser(description="晚间闭环：数据更新到出信号一条命令")
    parser.add_argument("--force", action="store_true", help="非交易日也强制跑全链")
    args = parser.parse_args()
    result = run(force=args.force)
    sys.exit(0 if result.get("ok") else 1)


if __name__ == "__main__":
    main()

"""拼面板 + 日线质量检查入口。在日线批量抓取完成后运行。

用法（仓库根）：
    python -m src.data.build_panel
"""
from __future__ import annotations

import datetime as dt
import json

from src.config import REPORTS_DIR, ensure_dirs
from src.data.panel import (
    build_cb_close_panel,
    daily_quality,
    load_all,
    render_daily_report,
)


def run() -> dict:
    ensure_dirs()
    print("[build_panel] 读取转债与正股日线...")
    cb = load_all("cb")
    stock = load_all("stock")
    print(f"    转债 {cb['bond_code'].nunique() if not cb.empty else 0} 只 / 正股 {stock['stock_code'].nunique() if not stock.empty else 0} 只")

    print("[build_panel] 拼转债收盘价面板...")
    panel = build_cb_close_panel()
    print(f"    面板行数：{len(panel)}")

    print("[build_panel] 跑日线质量检查...")
    res = daily_quality(cb, stock)
    report = render_daily_report(res)
    today = dt.date.today().isoformat()
    md = REPORTS_DIR / f"daily_quality_{today}.md"
    md.write_text(report, encoding="utf-8")
    (REPORTS_DIR / f"daily_quality_{today}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[build_panel] 日线质量报告：{md}")
    print("\n" + report)
    return res


if __name__ == "__main__":
    run()

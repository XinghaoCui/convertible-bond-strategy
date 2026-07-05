"""全局配置：路径、数据源优先级、风控阈值。

集中放配置，避免散落在各脚本里改不一致。路径全部相对仓库根，
任何脚本都能用 `from src.config import ...` 拿到一致的设置。
"""
from __future__ import annotations

from pathlib import Path

# 仓库根目录（本文件在 src/ 下，往上一级即仓库根）
REPO_ROOT = Path(__file__).resolve().parent.parent

# 本地数据与报告目录（默认不进 Git，见 .gitignore）
DATA_DIR = REPO_ROOT / "data"
REPORTS_DIR = REPO_ROOT / "reports"
DOCS_ASSETS_DIR = REPO_ROOT / "docs" / "assets"

# 可转债全域快照存放处，按日期分目录
CB_UNIVERSE_DIR = DATA_DIR / "cb_universe"

# 日线历史存放处，转债与正股分开存，每个标的一个文件
CB_DAILY_DIR = DATA_DIR / "daily" / "cb"
STOCK_DAILY_DIR = DATA_DIR / "daily" / "stock"

# 转股价下修记录缓存目录（集思录），用于重建历史转股价
ADJ_LOGS_DIR = DATA_DIR / "adj_logs"

# 东财历史价值分析缓存目录（转股价值、转股溢价率、纯债价值/债底的官方历史序列）
VALUE_ANALYSIS_DIR = DATA_DIR / "value_analysis"

# 正股复权口径：默认不复权（""），用于历史转股溢价率重算（转股价值用当时真实股价）。
# 算正股动量等因子时再单独取前复权序列。
STOCK_ADJUST = ""

# 历史双低面板的起始日。退市老券的日线可以回溯到 2015 年，但那几年可取到的横截面
# 又会薄回去；统一裁剪到本项目一贯的回测窗口起点，与全部既有文档口径一致。
PANEL_START = "2018-09-04"

# 日线采集相邻请求间隔（秒），礼貌限速，避免被源限流
DAILY_SLEEP_SEC = 0.3

# 数据源优先级：合并字段冲突时，靠前的源优先。
# akshare(东财) 覆盖最广，作为基准；集思录补风控字段；新浪补实时行情与流动性。
SOURCE_PRIORITY = ["akshare", "jisilu", "sina"]

# 集思录登录 cookie（可选）。设了能拿更全的字段（bond_cb_jsl），
# 不设也能用免登录的强赎接口（bond_cb_redeem_jsl）。优先从环境变量读，不写进仓库。
import os

JISILU_COOKIE = os.environ.get("JISILU_COOKIE", "").strip() or None

# 风控阈值，先放默认值，回测阶段再做敏感性分析。
THRESHOLDS = {
    "min_rating": "AA-",            # 低于该评级剔除
    "min_remaining_years": 1.0,     # 距到期不足该年限剔除
    "max_bond_price": 130.0,        # 价格过高（偏股、溢价压缩空间小）谨慎
    "redeem_buffer_pct": 0.10,      # 距强赎触发价不足该比例视为强赎风险区
    "min_amount_wan": 500.0,        # 日成交额低于该值（万元）视为流动性不足
    "min_stock_price": 1.5,         # 正股价低于该值有面值退市风险
}

# 网络请求重试与超时，给 akshare 调用兜底。
REQUEST_RETRY = 3
REQUEST_SLEEP_SEC = 2.0


def ensure_dirs() -> None:
    """确保本地数据与报告目录存在。"""
    for d in (DATA_DIR, REPORTS_DIR, CB_UNIVERSE_DIR, CB_DAILY_DIR, STOCK_DAILY_DIR,
              ADJ_LOGS_DIR, VALUE_ANALYSIS_DIR, DOCS_ASSETS_DIR):
        d.mkdir(parents=True, exist_ok=True)

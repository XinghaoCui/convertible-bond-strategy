"""可转债全域表的规范 schema 与各数据源的列名映射。

不同源给的中文列名不统一，这里统一翻译成英文 snake_case 的规范列，
后续所有代码只认规范列，换源或加源不影响下游。中文释义见 docs/data_sources.md。
"""
from __future__ import annotations

# 规范列名（canonical）。下游代码只依赖这些名字。
CANONICAL_COLUMNS = [
    "bond_code",            # 转债代码，6 位，主键
    "bond_name",            # 转债简称
    "stock_code",           # 正股代码
    "stock_name",           # 正股简称
    "bond_price",           # 转债现价
    "stock_price",          # 正股价
    "conv_price",           # 转股价
    "conv_value",           # 转股价值 = 100 / 转股价 * 正股价
    "conv_premium_rate",    # 转股溢价率（%）
    "double_low_score",     # 双低分 = bond_price + conv_premium_rate（计算列）
    "rating",               # 信用评级
    "issue_size",           # 发行规模（亿元）
    "outstanding_size",     # 剩余规模（亿元）
    "maturity_date",        # 到期日
    "conv_start_date",      # 转股起始日
    "last_trade_date",      # 最后交易日
    "redeem_trigger_price",  # 强赎触发价
    "redeem_status",        # 强赎状态
    "redeem_count_days",    # 强赎天计数
    "volume",               # 成交量
    "amount",               # 成交额（流动性参考）
    "list_date",            # 上市时间
]

# 来源覆盖标记与计算/元数据列
META_COLUMNS = [
    "is_listed",            # 是否已上市（list_date 非空）
    "in_redeem_universe",   # 是否出现在集思录强赎表（即在转股期、可交易）
    "in_spot_universe",     # 是否出现在新浪实时行情表
    "outstanding_size_source",  # JISILU_CURRENT / ISSUE_SIZE_FALLBACK / MISSING
    "outstanding_size_is_fallback",  # 剩余规模是否只是发行规模兜底
    "snapshot_date",        # 快照日期
]

# ---- 东财 bond_zh_cov（基准全域表）----
AKSHARE_COV_RENAME = {
    "债券代码": "bond_code",
    "债券简称": "bond_name",
    "正股代码": "stock_code",
    "正股简称": "stock_name",
    "正股价": "stock_price",
    "转股价": "conv_price",
    "转股价值": "conv_value",
    "债现价": "bond_price",
    "转股溢价率": "conv_premium_rate",
    "发行规模": "issue_size",
    "上市时间": "list_date",
    "信用评级": "rating",
}

# ---- 集思录 bond_cb_redeem_jsl（强赎与到期/规模字段）----
JISILU_REDEEM_RENAME = {
    "代码": "bond_code",
    "名称": "bond_name",
    "现价": "bond_price",
    "正股代码": "stock_code",
    "正股名称": "stock_name",
    "规模": "issue_size",
    "剩余规模": "outstanding_size",
    "转股起始日": "conv_start_date",
    "最后交易日": "last_trade_date",
    "到期日": "maturity_date",
    "转股价": "conv_price",
    "强赎触发价": "redeem_trigger_price",
    "正股价": "stock_price",
    "强赎天计数": "redeem_count_days",
    "强赎状态": "redeem_status",
}

# ---- 新浪 bond_zh_hs_cov_spot（实时价与流动性）----
SINA_SPOT_RENAME = {
    "code": "bond_code",
    "name": "bond_name",
    "trade": "bond_price",
    "volume": "volume",
    "amount": "amount",
}


def normalize_bond_code(code) -> str:
    """把各源的转债代码统一成 6 位纯数字字符串。

    新浪用 sh113703 / sz123271，东财和集思录用纯 6 位。统一去掉交易所前缀。
    """
    if code is None:
        return ""
    s = str(code).strip().lower()
    for prefix in ("sh", "sz", "bj"):
        if s.startswith(prefix):
            s = s[len(prefix):]
            break
    return s.zfill(6) if s.isdigit() else s

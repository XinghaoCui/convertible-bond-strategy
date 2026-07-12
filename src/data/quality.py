"""数据质量检查：缺失、重复、异常值、源覆盖率、字段可靠性分级。

回测前先看数据干不干净。这里既返回结构化结果，也生成一份给人看的 Markdown 报告。
"""
from __future__ import annotations

import pandas as pd

# 关键列：缺这些会直接影响双低分和风控
KEY_COLUMNS = ["bond_code", "bond_price", "conv_premium_rate", "double_low_score", "rating"]

# 价格合理区间（可转债极少跌破 70 或站上 400，越界视为异常待查）
PRICE_MIN, PRICE_MAX = 70.0, 400.0


def is_active(df: pd.DataFrame, *, require_positive_price: bool = False) -> pd.Series:
    """识别当前活跃券；质量报告可额外要求快照里存在正价格。

    全域表故意保留已退市/已摘牌的历史转债以缓解幸存者偏差，但它们没有现价和溢价率。
    面板重建、日线更新和历史回补只需要知道券是否仍活跃，不能因快照价格短暂缺失
    就误分到历史券；质量报告展示“当前可交易”时才要求正价格，避免零价残留虚增数量。
    """
    missing = pd.Series(float("nan"), index=df.index, dtype=float)
    price = pd.to_numeric(df.get("bond_price", missing), errors="coerce")
    prem = pd.to_numeric(df.get("conv_premium_rate", missing), errors="coerce")
    in_spot = df.get("in_spot_universe", pd.Series(False, index=df.index)).fillna(False).astype(bool)
    in_redeem = df.get("in_redeem_universe", pd.Series(False, index=df.index)).fillna(False).astype(bool)
    has_current_evidence = prem.notna() | in_spot | in_redeem
    return price.gt(0) & has_current_evidence if require_positive_price else has_current_evidence


def run_quality_checks(df: pd.DataFrame, snapshot_date: str) -> dict:
    """对全域表跑一组检查，返回结构化结果字典。区分全域与可交易两个口径。"""
    n = len(df)
    active_mask = is_active(df, require_positive_price=True)
    active = df[active_mask]
    res: dict = {
        "snapshot_date": snapshot_date,
        "n_rows": n,
        "n_active": int(active_mask.sum()),
        "n_historical": int(n - active_mask.sum()),
    }

    # 1) 主键重复
    dup = df["bond_code"].duplicated().sum()
    res["duplicate_bond_code"] = int(dup)

    # 2) 关键列缺失率：分全域与可交易两个口径
    res["missing_pct"] = {
        col: round(float(df[col].isna().mean()) * 100, 2)
        for col in KEY_COLUMNS if col in df.columns
    }
    res["missing_pct_active"] = {
        col: round(float(active[col].isna().mean()) * 100, 2)
        for col in KEY_COLUMNS if col in active.columns and len(active)
    }

    # 3) 源覆盖
    res["coverage"] = {
        "listed": int(df.get("is_listed", pd.Series(dtype=bool)).fillna(False).sum()),
        "in_redeem_universe": int(df.get("in_redeem_universe", pd.Series(dtype=bool)).fillna(False).sum()),
        "in_spot_universe": int(df.get("in_spot_universe", pd.Series(dtype=bool)).fillna(False).sum()),
    }

    # 4) 价格异常（可交易口径才有意义，历史券价格多为陈旧值）
    price = pd.to_numeric(active.get("bond_price"), errors="coerce") if len(active) else pd.Series(dtype=float)
    flagged = active[(price < PRICE_MIN) | (price > PRICE_MAX) | (price <= 0)] if len(active) else active
    res["price_anomalies"] = {
        "below_min": int((price < PRICE_MIN).sum()),
        "above_max": int((price > PRICE_MAX).sum()),
        "non_positive": int((price <= 0).sum()),
        "samples": flagged[["bond_code", "bond_name", "bond_price"]].head(15).to_dict("records")
        if len(flagged) else [],
    }

    # 5) 双低分可算比例（现价和溢价率都在）：可交易口径才是策略关心的
    dl = pd.to_numeric(df.get("double_low_score"), errors="coerce")
    res["double_low_computable_pct"] = round(float(dl.notna().mean()) * 100, 2)
    if len(active):
        dl_a = pd.to_numeric(active.get("double_low_score"), errors="coerce")
        res["double_low_computable_pct_active"] = round(float(dl_a.notna().mean()) * 100, 2)

    # 6) 评级分布
    if "rating" in df.columns:
        res["rating_distribution"] = df["rating"].value_counts(dropna=False).head(20).to_dict()

    # 7) 字段可靠性分级（在可交易口径上算，否则历史券会把风控字段误判为低）
    res["field_reliability"] = _grade_fields(active if len(active) else df)

    return res


def _grade_fields(df: pd.DataFrame) -> dict:
    """按缺失率给字段打可靠性标签：高 / 中 / 低。"""
    grades = {}
    for col in df.columns:
        cov = 1 - float(df[col].isna().mean())
        if cov >= 0.95:
            grades[col] = "高"
        elif cov >= 0.6:
            grades[col] = "中"
        else:
            grades[col] = "低"
    return grades


def render_report(res: dict) -> str:
    """把检查结果渲染成 Markdown 报告。"""
    lines = []
    lines.append(f"# 可转债全域数据质量检查报告（{res['snapshot_date']}）\n")
    lines.append(f"- 全域记录数：**{res['n_rows']}**（含已退市/已摘牌历史券 {res['n_historical']} 只，刻意保留以缓解幸存者偏差）")
    lines.append(f"- 当前可交易：**{res['n_active']}** 只（策略实际选券范围）")
    lines.append(f"- 主键（转债代码）重复：**{res['duplicate_bond_code']}**")
    lines.append(
        f"- 双低分可计算比例：全域 {res['double_low_computable_pct']}%，"
        f"**可交易口径 {res.get('double_low_computable_pct_active', 'NA')}%**\n"
    )

    lines.append("## 源覆盖")
    cov = res["coverage"]
    lines.append(f"- 已上市：{cov['listed']}")
    lines.append(f"- 集思录强赎表覆盖（在转股期/可交易）：{cov['in_redeem_universe']}")
    lines.append(f"- 新浪实时行情覆盖：{cov['in_spot_universe']}\n")

    lines.append("## 关键列缺失率（可交易口径 / 全域口径）")
    active_missing = res.get("missing_pct_active", {})
    for col, pct in res["missing_pct"].items():
        a = active_missing.get(col, "NA")
        lines.append(f"- {col}: 可交易 {a}% / 全域 {pct}%")
    lines.append("")

    lines.append("## 价格异常（可交易口径）")
    pa = res["price_anomalies"]
    lines.append(f"- 低于 {PRICE_MIN}：{pa['below_min']}")
    lines.append(f"- 高于 {PRICE_MAX}：{pa['above_max']}")
    lines.append(f"- 非正价：{pa['non_positive']}")
    if pa.get("samples"):
        lines.append("- 待核对清单：")
        for r in pa["samples"]:
            lines.append(f"    - {r.get('bond_code')} {r.get('bond_name')} @ {r.get('bond_price')}")
    lines.append("")

    if "rating_distribution" in res:
        lines.append("## 评级分布（前 20）")
        for k, v in res["rating_distribution"].items():
            lines.append(f"- {k}: {v}")
        lines.append("")

    lines.append("## 字段可靠性分级")
    grades = res["field_reliability"]
    for label in ("高", "中", "低"):
        cols = [c for c, g in grades.items() if g == label]
        if cols:
            lines.append(f"- **{label}**：{', '.join(cols)}")
    lines.append("")

    lines.append("> 说明：免费接口默认不含已退市/已摘牌转债，存在幸存者偏差，回测结论需保守解读。")
    return "\n".join(lines)

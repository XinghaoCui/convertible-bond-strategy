"""阶段 1 收尾：重算历史双低面板（双口径互验），作为回测直接输入。

两套独立方法算转股溢价率，逐日交叉验证：
    主口径：东财历史价值分析 bond_zh_cov_value_analysis（官方序列，含债底，自动含下修与分红）
    校验口径：自建转股价阶梯（集思录下修记录）+ 不复权正股价手算

双低分（主）= 转债收盘价 + 官方转股溢价率。两口径逐日吻合即互证可信。

用法（仓库根）：
    python -m src.data.build_double_low            # 全可交易券
    python -m src.data.build_double_low --limit 30 # 取样
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_DIR, PANEL_START, REPORTS_DIR, ensure_dirs
from src.data.double_low import (
    ADJ_CACHE_TTL_DAYS,
    fetch_adj_logs,
    fetch_value_analysis,
    polite_sleep,
    reconstruct_bond,
)
from src.data.quality import is_active
from src.data.storage import load_daily, load_latest_universe


MIN_PANEL_BOND_COVERAGE_RATIO = 0.80


def _targets(limit, include_historical: bool = False):
    """重算目标券。默认只取当前可交易券（老口径）。

    include_historical=True 时把 universe 里的历史/退市券也并进来（is_hist=True）：
    它们的快照没有 conv_price，校验口径无法重建，但主口径（东财价值序列）对退市券
    完整可得，双低分照算。这是修复"早年只剩幸存者"反向偏差的关键（2026-07-04）。
    """
    uni = load_latest_universe()
    a = uni[is_active(uni)].copy()
    a["conv_price"] = pd.to_numeric(a["conv_price"], errors="coerce")
    # 不再按 conv_price/stock_code dropna：主口径（东财价值序列）不需要转股价。
    # 老实现把缺 conv_price 的"活跃"券静默丢弃，搜特转债（强退后新浪实时表仍挂着它、
    # 判为活跃但 conv_price 空）就这样从面板消失，爆雷样本少一只，收益被高估
    # （2026-07-05 发现，同病还有 110072/128114/128085）。conv_price 缺失只影响
    # 校验口径，_build_one 会自动跳过重建。
    a = a.sort_values("double_low_score", na_position="last")
    a["is_hist"] = False
    if include_historical:
        h = uni[~is_active(uni)].copy()
        h["bond_code"] = h["bond_code"].astype(str).str.zfill(6)
        h = h[h["bond_code"].str.match(r"1[12]")]   # 只留能映射沪深交易所的
        h["conv_price"] = pd.to_numeric(h.get("conv_price"), errors="coerce")
        h["is_hist"] = True
        a = pd.concat([a, h], ignore_index=True)
    return a.head(limit) if limit else a


def _clip_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """裁掉 PANEL_START 之前的行。退市老券的日线可回溯到 2015，不裁剪会把回测
    日历拖回横截面更薄的早年，窗口与全部既有文档口径保持一致。"""
    return panel[panel["date"] >= pd.Timestamp(PANEL_START)].copy()


def _unique_bond_count(frame: pd.DataFrame, label: str) -> int:
    """Count usable bond identifiers, rejecting structurally invalid panels."""
    if "bond_code" not in frame.columns:
        raise RuntimeError(f"{label}缺少 bond_code 列，拒绝覆盖生产面板")
    codes = frame["bond_code"].dropna().astype(str).str.strip()
    count = int(codes[codes.ne("")].nunique())
    if count <= 0:
        raise RuntimeError(f"{label}没有有效转债代码，拒绝覆盖生产面板")
    return count


def _validate_panel_replacement(panel: pd.DataFrame, out_csv: Path) -> None:
    """Fail closed when a rebuild is materially smaller than the last good panel."""
    candidate_count = _unique_bond_count(panel, "本轮面板")
    if not out_csv.exists():
        return
    try:
        existing = pd.read_csv(
            out_csv,
            usecols=["bond_code"],
            dtype={"bond_code": "string"},
        )
        existing_count = _unique_bond_count(existing, "现有生产面板")
    except Exception as exc:  # noqa: BLE001 - an unreadable baseline must not be overwritten
        raise RuntimeError(f"现有生产面板无法校验，拒绝覆盖：{out_csv}") from exc

    minimum = max(1, math.ceil(existing_count * MIN_PANEL_BOND_COVERAGE_RATIO))
    if candidate_count < minimum:
        raise RuntimeError(
            "历史双低面板异常塌缩："
            f"本轮 {candidate_count} 只 < 安全下限 {minimum} 只 "
            f"（现有 {existing_count} 只的 {MIN_PANEL_BOND_COVERAGE_RATIO:.0%}），"
            "保留现有生产面板"
        )


def _persist_panel_csv(
    panel: pd.DataFrame,
    out_csv: Path,
    *,
    limit: int | None,
) -> bool:
    """Persist a full panel atomically; limited sample runs are report-only."""
    if limit is not None:
        return False

    out_csv = Path(out_csv)
    _validate_panel_replacement(panel, out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=out_csv.parent,
        prefix=f".{out_csv.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        tmp_path = Path(handle.name)
    try:
        panel.to_csv(tmp_path, index=False, encoding="utf-8-sig")
        tmp_path.replace(out_csv)
    finally:
        tmp_path.unlink(missing_ok=True)
    return True


def _value_freshness_floor(targets, probe_n: int = 8) -> str | None:
    """探测东财价值序列的真实最新日期，作为缓存新鲜度下限。

    探测券按成交额降序挑（06-24 教训：按双低分挑会选中退市/停牌券，把下限
    错钉在旧日期）。对探测券强制绕过缓存重抓，取最大日期。全部失败返回 None，
    此时退回永久缓存行为并打印警告，宁可字段旧也不放弃本次重建。
    """
    probe = targets.copy()
    if "amount" in probe.columns and probe["amount"].notna().any():
        probe = probe.sort_values("amount", ascending=False, na_position="last")
    latest = None
    for code in probe["bond_code"].dropna().astype(str).head(probe_n):
        df = fetch_value_analysis(str(code).zfill(6), use_cache=False)
        polite_sleep()
        if df is None or df.empty:
            continue
        last = pd.to_datetime(df["date"], errors="coerce").max()
        if pd.notna(last) and (latest is None or last > latest):
            latest = last
    if latest is None:
        print("[build_double_low] 警告：价值序列新鲜度探测失败，本轮退回永久缓存口径"
              "（premium/floor 字段可能停在旧日期）")
        return None
    floor = latest.date().isoformat()
    print(f"[build_double_low] 价值序列数据源最新日：{floor}（缓存未达此日期的券将重抓）")
    return floor


def _prefetch_caches(targets, value_floor, workers: int = 4) -> None:
    """并行预热 value_analysis 与 adj_logs 缓存，把网络等待从串行主循环里拆出来。

    fetch_value_analysis / fetch_adj_logs 都是"缓存新鲜就直接读、不新鲜才联网"，
    所以这里只是把联网部分并行化（每只券写各自的缓存文件，无共享状态）；
    主循环随后按原有串行逻辑从缓存读取，计算路径完全不变。
    4 个线程约等于 3 到 4 倍提速，同时把请求速率控制在礼貌范围内。
    """
    pairs = [(str(r.bond_code).zfill(6), bool(getattr(r, "is_hist", False)))
             for r in targets.itertuples(index=False)]

    def _warm(code: str, hist: bool) -> None:
        try:
            # 历史券的序列是最终态，用永久缓存；活跃券按数据源新鲜度下限刷新
            fetch_value_analysis(code, min_last_date=None if hist else value_floor)
        except Exception:  # noqa: BLE001 - 预热失败不致命，主循环还会再试
            pass
        try:
            fetch_adj_logs(code, max_age_days=None if hist else ADJ_CACHE_TTL_DAYS)
        except Exception:  # noqa: BLE001
            pass

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_warm, c, h) for c, h in pairs]
        for _ in as_completed(futures):
            done += 1
            if done % 50 == 0:
                print(f"    [prefetch] 缓存预热 {done}/{len(pairs)}")


def _build_one(code, stock_code, conv_price, value_floor=None, is_hist=False):
    """拼单只券的历史双低，主口径 value_analysis + 校验口径自建。

    历史/退市券（is_hist=True）：序列是最终态，两类缓存永久有效；快照无转股价，
    校验口径无法重建，主口径单腿走（东财价值序列对退市券完整可得，已实测）。
    """
    cb = load_daily("cb", code)
    if cb is None or cb.empty:
        return None, None
    cb = cb[["date", "close"]].rename(columns={"close": "bond_price"})

    va = fetch_value_analysis(code, min_last_date=None if is_hist else value_floor)
    adj = fetch_adj_logs(code, max_age_days=None if is_hist else ADJ_CACHE_TTL_DAYS)
    # 校验口径需要快照转股价：历史券没有；个别活跃券（搜特型强退遗留）也没有，跳过
    can_recon = (not is_hist) and pd.notna(conv_price) and stock_code not in (None, "", "nan")
    recon = reconstruct_bond(code, stock_code, conv_price, adj) if can_recon else None

    df = cb.copy()
    if va is not None and not va.empty:
        # reindex 而非硬索引：缓存写盘时只保留数据源实际返回的列，缺列直接 df[[...]]
        # 会 KeyError 崩掉整轮重建；缺的列按 NaN 补，走覆盖率统计如实体现
        va_cols = va.reindex(columns=["date", "conv_value_em", "premium_em_pct", "bond_floor"])
        df = df.merge(va_cols, on="date", how="left")
    else:
        df["conv_value_em"] = np.nan
        df["premium_em_pct"] = np.nan
        df["bond_floor"] = np.nan

    if recon is not None and not recon.empty:
        df = df.merge(recon[["date", "premium_pct", "conv_price"]], on="date", how="left")
        df = df.rename(columns={"premium_pct": "premium_recon_pct"})
    else:
        df["premium_recon_pct"] = np.nan
        df["conv_price"] = np.nan

    df["bond_code"] = code
    # 双低分（主）：现价 + 官方溢价率；官方缺失时回退自建口径
    prem = df["premium_em_pct"].where(df["premium_em_pct"].notna(), df["premium_recon_pct"])
    df["double_low"] = df["bond_price"] + prem
    df["premium_pct"] = prem
    n_rev = 0 if adj is None or adj.empty else int(
        pd.to_datetime(adj.get("eff_date"), errors="coerce").notna().sum())
    df["n_downward_revisions"] = n_rev

    cols = ["date", "bond_code", "bond_price", "conv_price", "conv_value_em", "bond_floor",
            "premium_em_pct", "premium_recon_pct", "premium_pct", "double_low",
            "n_downward_revisions"]
    return df[cols], n_rev > 0


def run(limit=None, include_historical: bool = False) -> dict:
    ensure_dirs()
    targets = _targets(limit, include_historical=include_historical)
    n_hist = int(targets["is_hist"].sum())
    print(f"[build_double_low] 目标 {len(targets)} 只（可交易 {len(targets) - n_hist} + 历史 {n_hist}）")
    value_floor = _value_freshness_floor(targets[~targets["is_hist"]])
    _prefetch_caches(targets, value_floor)

    frames, no_data, n_revised = [], [], 0
    for i, row in enumerate(targets.itertuples(index=False), 1):
        code = str(row.bond_code).zfill(6)
        # 缺 stock_code 传 None，别把 NaN zfill 成 '000nan' 绕过 _build_one 的护栏
        stock_code = None if pd.isna(row.stock_code) else str(row.stock_code).zfill(6)
        df, revised = _build_one(code, stock_code, float(row.conv_price),
                                 value_floor=value_floor, is_hist=bool(row.is_hist))
        if df is None:
            no_data.append(code)
        else:
            frames.append(df)
            n_revised += int(bool(revised))
        if i % 25 == 0:
            print(f"    进度 {i}/{len(targets)}  成功{len(frames)} 缺数据{len(no_data)} 含下修{n_revised}")

    if not frames:
        print("[build_double_low] 无可重算数据"); return {}
    panel = _clip_panel(pd.concat(frames, ignore_index=True)).sort_values(["bond_code", "date"])
    out_csv = DATA_DIR / "daily" / "double_low_panel.csv"
    wrote_production = _persist_panel_csv(panel, out_csv, limit=limit)
    if wrote_production:
        try:
            panel.to_parquet(DATA_DIR / "daily" / "double_low_panel.parquet", index=False)
        except Exception:  # noqa: BLE001
            pass
        print(f"[build_double_low] 历史双低面板：{len(panel)} 行 / "
              f"{panel['bond_code'].nunique()} 只 -> {out_csv}")
    else:
        print(f"[build_double_low] --limit 样本完成：{len(panel)} 行 / "
              f"{panel['bond_code'].nunique()} 只；生产面板未改写")

    res = _quality_and_validate(panel, n_revised, len(no_data))
    today = dt.date.today().isoformat()
    rep = REPORTS_DIR / f"double_low_{today}.md"
    rep.write_text(_render(res), encoding="utf-8")
    (REPORTS_DIR / f"double_low_{today}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[build_double_low] 报告：{rep}")
    print("\n" + _render(res))
    return res


def _quality_and_validate(panel, n_revised, n_no_data) -> dict:
    res = {
        "n_rows": int(len(panel)),
        "n_bonds": int(panel["bond_code"].nunique()),
        "date_range": [str(panel["date"].min().date()), str(panel["date"].max().date())],
        "n_revised_bonds": n_revised,
        "n_missing": n_no_data,
        "primary_premium_coverage_pct": round(float(panel["premium_em_pct"].notna().mean()) * 100, 2),
        "bond_floor_coverage_pct": round(float(panel["bond_floor"].notna().mean()) * 100, 2),
        "double_low_coverage_pct": round(float(panel["double_low"].notna().mean()) * 100, 2),
    }
    # 双口径逐日交叉验证：官方溢价率 vs 自建溢价率
    both = panel.dropna(subset=["premium_em_pct", "premium_recon_pct"]).copy()
    if len(both):
        err = (both["premium_em_pct"] - both["premium_recon_pct"]).abs()
        res["cross_validation"] = {
            "n_obs": int(len(both)),
            "median_abs_err_pct": round(float(err.median()), 3),
            "p90_abs_err_pct": round(float(err.quantile(0.9)), 3),
            "p99_abs_err_pct": round(float(err.quantile(0.99)), 3),
            "within_1pct_share": round(float((err <= 1.0).mean()) * 100, 2),
        }
        # 逐年误差：自建口径在近年（回测关键区间）趋近官方，早期因分红微调偏大
        both["err"] = err.values
        by_year = both.groupby(both["date"].dt.year)["err"].median().round(2)
        res["cross_validation"]["median_err_by_year"] = {int(k): float(v) for k, v in by_year.items()}
        recent = both[both["date"] >= pd.Timestamp("2023-01-01")]["err"]
        if len(recent):
            res["cross_validation"]["within_1pct_share_since_2023"] = round(float((recent <= 1.0).mean()) * 100, 2)
    return res


def _render(res) -> str:
    L = ["# 历史双低面板 ， 重算与双口径互验报告\n"]
    L.append(f"- 面板规模：**{res['n_rows']} 行 / {res['n_bonds']} 只**，区间 {res['date_range'][0]} ~ {res['date_range'][1]}")
    L.append(f"- 含下修历史的券：{res['n_revised_bonds']}，缺数据无法重算：{res['n_missing']}")
    L.append(f"- 主口径溢价率覆盖：{res['primary_premium_coverage_pct']}%，债底覆盖：{res['bond_floor_coverage_pct']}%，双低分覆盖：{res['double_low_coverage_pct']}%\n")
    L.append(f"> 面板以东财官方价值序列为主口径（本轮覆盖 {res['primary_premium_coverage_pct']}%），"
             "是回测的直接输入。下面用自建转股价重算口径做独立交叉校验，并如实报告本轮误差分布。\n")
    cv = res.get("cross_validation")
    if cv:
        L.append("## 双口径逐日交叉校验（东财官方溢价率 vs 自建转股价重算溢价率）")
        L.append(f"- 对比观测：{cv['n_obs']} 个券-日，全样本绝对误差中位数 {cv['median_abs_err_pct']} 个百分点")
        L.append(f"- 全样本误差 P90 / P99：{cv['p90_abs_err_pct']} / {cv['p99_abs_err_pct']} 个百分点；"
                 f"误差 ≤1 个百分点占比：{cv['within_1pct_share']}%")
        if "within_1pct_share_since_2023" in cv:
            L.append(f"- **2023 年至今（回测关键区间）误差 ≤1 个百分点的占比：{cv['within_1pct_share_since_2023']}%**")
        by_year = cv.get("median_err_by_year", {})
        if by_year:
            L.append("- 逐年误差中位数（个百分点）：")
            for y in sorted(by_year):
                L.append(f"    - {y}：{by_year[y]}")
        L.append("")
        measured = (
            f"> 本轮实测一致率：全样本误差 ≤1 个百分点占比 {cv['within_1pct_share']}%，"
            f"绝对误差中位数 / P90 / P99 为 {cv['median_abs_err_pct']} / "
            f"{cv['p90_abs_err_pct']} / {cv['p99_abs_err_pct']} 个百分点。"
        )
        if "within_1pct_share_since_2023" in cv:
            measured += (
                "2023 年至今误差 ≤1 个百分点占比 "
                f"{cv['within_1pct_share_since_2023']}%。"
            )
        measured += "交叉校验用于量化两口径差异，不把一致率外推为管线正确性的证明。"
        L.append(measured)
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--include-historical", action="store_true",
                    help="把 universe 里的退市/历史券也纳入面板（真全历史口径）。")
    args = ap.parse_args()
    run(limit=args.limit, include_historical=args.include_historical)

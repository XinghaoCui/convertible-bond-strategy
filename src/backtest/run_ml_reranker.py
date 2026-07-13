"""ML 双低重排序实验：验证集选模型，2023+ 严格滚动样本外，统一引擎回测。

运行：
    py -3.14 -B -m src.backtest.run_ml_reranker

主版本在主策略过滤后的双低前 60 中，用 70% 双低排名 + 30% ML 排名重排，
仍持有 20 只、缓冲带 x2。研究产物只写 reports/，不接仪表盘和纸面盘。
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.backtest.loader import aligned_wides
from src.backtest.metrics import compute_metrics
from src.backtest.runner import run_cb_backtest
from src.config import DATA_DIR, REPORTS_DIR
from src.data.panel import load_all
from src.data.storage import load_latest_universe
from src.reports.fonts import setup_chinese_font
from src.strategy.filters import main_strategy_eligible
from src.strategy.ml_reranker import (
    FEATURE_COLUMNS,
    build_weekly_dataset,
    make_feature_wides,
    mean_rank_ic,
    scores_from_predictions,
    signal_scores_to_weights,
    strict_train_mask,
    validation_mask,
)
from src.strategy.signals import make_score


VALIDATION_YEAR = 2022
OOS_START_YEAR = 2023
CANDIDATE_POOL = 60
N_HOLD = 20
BUFFER_MULT = 2.0
ML_WEIGHT = 0.30
COSTS_BPS = (10.0, 20.0, 50.0)
RANDOM_STATE = 42


def _model(name: str) -> Pipeline:
    """两套预注册小模型；不在测试集扫超参数。"""
    if name == "ridge":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.5,
                                      add_indicator=True, keep_empty_features=True)),
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=10.0)),
        ])
    if name == "hgb":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.5,
                                      add_indicator=True, keep_empty_features=True)),
            ("model", HistGradientBoostingRegressor(
                learning_rate=0.05,
                max_iter=150,
                max_leaf_nodes=7,
                min_samples_leaf=50,
                l2_regularization=5.0,
                early_stopping=False,
                random_state=RANDOM_STATE,
            )),
        ])
    raise ValueError(f"未知模型：{name}")


def _sample_weights(rows: pd.DataFrame) -> np.ndarray:
    counts = rows.groupby("signal_date")["bond_code"].transform("count").clip(lower=1)
    weights = 1.0 / counts.to_numpy(dtype=float)
    return weights * (len(weights) / weights.sum())


def _fit(model: Pipeline, rows: pd.DataFrame) -> Pipeline:
    x = rows.loc[:, FEATURE_COLUMNS]
    y = pd.to_numeric(rows["target_rank"], errors="coerce")
    model.fit(x, y, model__sample_weight=_sample_weights(rows))
    return model


def _predict(model: Pipeline, rows: pd.DataFrame) -> pd.DataFrame:
    out = rows.copy()
    out["prediction"] = model.predict(out.loc[:, FEATURE_COLUMNS])
    return out


def validation_results(dataset: pd.DataFrame) -> tuple[dict, str, dict[str, Pipeline]]:
    cutoff = pd.Timestamp(f"{VALIDATION_YEAR}-01-01")
    train = dataset[strict_train_mask(dataset, cutoff)].copy()
    val = dataset[validation_mask(dataset, VALIDATION_YEAR)].copy()
    if train.empty or val.empty:
        raise RuntimeError(
            "ML reranker needs non-empty pre-2022 training data and 2022 validation labels"
        )
    results, fitted = {}, {}
    for name in ("ridge", "hgb"):
        model = _fit(_model(name), train)
        pred = _predict(model, val)
        results[name] = {
            **mean_rank_ic(pred),
            "n_train_rows": int(len(train)),
            "n_validation_rows": int(len(val)),
            "train_label_end_max": str(pd.to_datetime(train["exit_date"]).max().date()),
            "validation_label_end_max": str(
                pd.to_datetime(val["exit_date"]).max().date()
            ),
        }
        fitted[name] = model
    selected = max(results, key=lambda key: results[key]["mean_ic"]
                   if results[key]["mean_ic"] is not None else -np.inf)
    return results, selected, fitted


def walk_forward_predict(dataset: pd.DataFrame, model_name: str,
                         start_year: int = OOS_START_YEAR) -> tuple[pd.DataFrame, list[dict]]:
    years = sorted(y for y in pd.to_datetime(dataset["signal_date"]).dt.year.unique()
                   if y >= start_year)
    predictions, audit = [], []
    for year in years:
        cutoff = pd.Timestamp(f"{year}-01-01")
        train = dataset[strict_train_mask(dataset, cutoff)].copy()
        test = dataset[pd.to_datetime(dataset["signal_date"]).dt.year.eq(year)].copy()
        if train.empty or test.empty:
            continue
        train_end = pd.to_datetime(train["exit_date"]).max()
        test_start = pd.to_datetime(test["signal_date"]).min()
        if not train_end < test_start:
            raise AssertionError(
                f"walk-forward leakage: train label ends {train_end} "
                f"but test starts {test_start}"
            )
        model = _fit(_model(model_name), train)
        predictions.append(_predict(model, test))
        audit.append({
            "prediction_year": int(year),
            "n_train_rows": int(len(train)),
            "n_predict_rows": int(len(test)),
            "train_label_end_max": str(pd.to_datetime(train["exit_date"]).max().date()),
            "test_signal_start": str(pd.to_datetime(test["signal_date"]).min().date()),
            "test_signal_end": str(pd.to_datetime(test["signal_date"]).max().date()),
        })
    if not predictions:
        return pd.DataFrame(), audit
    return pd.concat(predictions, ignore_index=True), audit


def _volume_wide(index, columns) -> pd.DataFrame:
    cb = load_all("cb")
    if cb.empty or "volume" not in cb:
        return pd.DataFrame(np.nan, index=index, columns=columns)
    cb["bond_code"] = cb["bond_code"].astype(str).str.zfill(6)
    return cb.pivot_table(index="date", columns="bond_code", values="volume").reindex(
        index=index, columns=columns,
    )


def _stock_close_wide(index, columns) -> pd.DataFrame:
    uni = load_latest_universe()
    mapping = dict(zip(uni["bond_code"].astype(str).str.zfill(6),
                       uni["stock_code"].astype(str).str.zfill(6)))
    stock = load_all("stock")
    if stock.empty:
        return pd.DataFrame(np.nan, index=index, columns=columns)
    stock["stock_code"] = stock["stock_code"].astype(str).str.zfill(6)
    sw = stock.pivot_table(index="date", columns="stock_code", values="close")
    available = {b: mapping.get(str(b)) for b in columns}
    series = [sw[stock_code].rename(bond) for bond, stock_code in available.items()
              if stock_code in sw.columns]
    out = pd.concat(series, axis=1) if series else pd.DataFrame(index=sw.index)
    return out.reindex(index=index, columns=columns)


def load_dataset() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    score, open_w, close_w = aligned_wides()
    raw = make_score("raw").reindex(index=score.index, columns=score.columns)
    eligible = main_strategy_eligible(raw)
    panel = pd.read_csv(DATA_DIR / "daily" / "double_low_panel.csv",
                        dtype={"bond_code": str}, parse_dates=["date"])
    features = make_feature_wides(
        panel, raw, close_w,
        volume_wide=_volume_wide(raw.index, raw.columns),
        stock_close_wide=_stock_close_wide(raw.index, raw.columns),
    )
    dataset = build_weekly_dataset(
        raw, open_w, close_w, eligible, features, candidate_pool=CANDIDATE_POOL,
    )
    return dataset, raw, open_w, close_w, eligible


def _run_backtests(raw, open_w, close_w, eligible, base_weights, ml_weights) -> tuple[dict, dict]:
    metrics, navs = {}, {}
    for cost in COSTS_BPS:
        key = f"{int(cost)}bp"
        matched = run_cb_backtest(
            raw, open_w, close_w, n_hold=N_HOLD, freq="W", cost_bps=cost,
            start=f"{OOS_START_YEAR}-01-01", eligible_wide=eligible,
            target_weight_wide=base_weights,
        )
        ml = run_cb_backtest(
            raw, open_w, close_w, n_hold=N_HOLD, freq="W", cost_bps=cost,
            start=f"{OOS_START_YEAR}-01-01", eligible_wide=eligible,
            target_weight_wide=ml_weights,
        )
        canonical = run_cb_backtest(
            raw, open_w, close_w, n_hold=N_HOLD, freq="W", cost_bps=cost,
            start=f"{OOS_START_YEAR}-01-01", eligible_wide=eligible,
            buffer_mult=BUFFER_MULT,
        )
        metrics[key] = {
            "matched_double_low": compute_metrics(matched.nav, matched.turnover),
            "ml_reranker": compute_metrics(ml.nav, ml.turnover),
            "canonical_main": compute_metrics(canonical.nav, canonical.turnover),
        }
        navs[key] = {"matched_double_low": matched.nav, "ml_reranker": ml.nav,
                     "canonical_main": canonical.nav}
    return metrics, navs


def _importance(model: Pipeline, dataset: pd.DataFrame) -> list[dict]:
    val = dataset[validation_mask(dataset, VALIDATION_YEAR)].copy()
    if len(val) > 5000:
        val = val.sample(5000, random_state=RANDOM_STATE)
    p = permutation_importance(
        model, val.loc[:, FEATURE_COLUMNS], val["target_rank"],
        scoring="neg_mean_squared_error", n_repeats=5, random_state=RANDOM_STATE,
    )
    pairs = sorted(zip(FEATURE_COLUMNS, p.importances_mean, p.importances_std),
                   key=lambda item: item[1], reverse=True)
    return [{"feature": name, "importance": round(float(mean), 8),
             "std": round(float(std), 8)} for name, mean, std in pairs]


def _prediction_diagnostics(
    rows: pd.DataFrame,
    base_weights: pd.DataFrame,
    ml_weights: pd.DataFrame,
) -> dict:
    """Describe where rank IC does or does not reach the selected top-20 sleeve."""
    clean = rows[~rows["used_exit_fallback"].fillna(False)].copy()
    by_year = {}
    for year, group in rows.groupby(pd.to_datetime(rows["signal_date"]).dt.year):
        by_year[str(int(year))] = mean_rank_ic(group)

    weekly = []
    for day, group in rows.groupby("signal_date"):
        g = group.dropna(subset=["prediction", "double_low", "future_return"]).copy()
        if len(g) < N_HOLD:
            continue
        g["ml_rank"] = g["prediction"].rank(
            ascending=False, pct=True, method="average",
        )
        g["blend_score"] = (
            (1.0 - ML_WEIGHT) * g["double_low"] + ML_WEIGHT * g["ml_rank"]
        )
        base_codes = set(g.nsmallest(N_HOLD, "double_low")["bond_code"])
        blend_codes = set(g.nsmallest(N_HOLD, "blend_score")["bond_code"])
        base_ret = float(g[g["bond_code"].isin(base_codes)]["future_return"].mean())
        blend_ret = float(g[g["bond_code"].isin(blend_codes)]["future_return"].mean())
        weekly.append({
            "signal_date": pd.Timestamp(day),
            "base_return": base_ret,
            "blend_return": blend_ret,
            "spread": blend_ret - base_ret,
            "overlap": len(base_codes & blend_codes) / N_HOLD,
        })
    w = pd.DataFrame(weekly)
    if w.empty:
        top20_stats = {
            "base_mean_return_pct": None,
            "blend_mean_return_pct": None,
            "blend_minus_base_bp": None,
            "positive_spread_rate_pct": None,
            "mean_membership_overlap_pct": None,
        }
    else:
        top20_stats = {
            "base_mean_return_pct": round(float(w["base_return"].mean()) * 100, 4),
            "blend_mean_return_pct": round(float(w["blend_return"].mean()) * 100, 4),
            "blend_minus_base_bp": round(float(w["spread"].mean()) * 10000, 2),
            "positive_spread_rate_pct": round(float((w["spread"] > 0).mean()) * 100, 2),
            "mean_membership_overlap_pct": round(float(w["overlap"].mean()) * 100, 2),
        }

    buffered = []
    target_dates = 0
    excluded_incomplete = 0
    base_label_slots = 0
    ml_label_slots = 0
    base_valid_slots = 0
    ml_valid_slots = 0
    for day, group in rows.groupby("signal_date"):
        day = pd.Timestamp(day)
        if day not in base_weights.index or day not in ml_weights.index:
            continue
        future = group.set_index("bond_code")["future_return"]
        bw = base_weights.loc[day].dropna()
        mw = ml_weights.loc[day].dropna()
        bw = bw[bw > 0]
        mw = mw[mw > 0]
        if bw.empty or mw.empty:
            continue
        target_dates += 1
        base_future = future.reindex(bw.index)
        ml_future = future.reindex(mw.index)
        base_label_slots += len(base_future)
        ml_label_slots += len(ml_future)
        base_valid_slots += int(base_future.notna().sum())
        ml_valid_slots += int(ml_future.notna().sum())
        if base_future.isna().any() or ml_future.isna().any():
            excluded_incomplete += 1
            continue
        base_ret = float((bw * base_future).sum())
        ml_ret = float((mw * ml_future).sum())
        buffered.append({
            "base_return": base_ret,
            "blend_return": ml_ret,
            "spread": ml_ret - base_ret,
            "overlap": len(set(bw.index) & set(mw.index)) / N_HOLD,
        })
    b = pd.DataFrame(buffered)
    if b.empty:
        buffered_stats = {
            "base_mean_return_pct": None,
            "blend_mean_return_pct": None,
            "blend_minus_base_bp": None,
            "positive_spread_rate_pct": None,
            "mean_membership_overlap_pct": None,
        }
    else:
        buffered_stats = {
            "base_mean_return_pct": round(float(b["base_return"].mean()) * 100, 4),
            "blend_mean_return_pct": round(float(b["blend_return"].mean()) * 100, 4),
            "blend_minus_base_bp": round(float(b["spread"].mean()) * 10000, 2),
            "positive_spread_rate_pct": round(float((b["spread"] > 0).mean()) * 100, 2),
            "mean_membership_overlap_pct": round(float(b["overlap"].mean()) * 100, 2),
        }
    return {
        "ic_excluding_exit_fallback": mean_rank_ic(clean),
        "ic_by_prediction_year": by_year,
        "gross_one_cycle_top20": {
            "n_dates": int(len(w)),
            **top20_stats,
        },
        "gross_one_cycle_buffered_targets": {
            "n_dates": int(len(b)),
            "n_target_dates": int(target_dates),
            "n_excluded_incomplete_dates": int(excluded_incomplete),
            "base_label_coverage_pct": round(
                100.0 * base_valid_slots / base_label_slots, 2,
            ) if base_label_slots else None,
            "ml_label_coverage_pct": round(
                100.0 * ml_valid_slots / ml_label_slots, 2,
            ) if ml_label_slots else None,
            **buffered_stats,
        },
    }


def _verdict(metrics: dict, ic: dict) -> dict:
    base = metrics["10bp"]["matched_double_low"]
    ml = metrics["10bp"]["ml_reranker"]
    delta_sharpe = round(float(ml["sharpe"] - base["sharpe"]), 2)
    delta_cagr = round(float(ml["cagr_pct"] - base["cagr_pct"]), 2)
    delta_mdd = round(float(ml["max_drawdown_pct"] - base["max_drawdown_pct"]), 2)
    turn_ratio = (float(ml["annual_turnover_pct"]) / float(base["annual_turnover_pct"])
                  if base.get("annual_turnover_pct") else np.inf)
    gates = {
        "oos_mean_ic_positive": bool((ic.get("mean_ic") or 0) > 0),
        "sharpe_improves_at_least_0_10": bool(delta_sharpe >= 0.10),
        "max_drawdown_not_worse_over_1pp": bool(delta_mdd >= -1.0),
        "turnover_not_over_110pct": bool(turn_ratio <= 1.10),
        "20bp_sharpe_not_worse": bool(
            metrics["20bp"]["ml_reranker"]["sharpe"]
            >= metrics["20bp"]["matched_double_low"]["sharpe"]),
        "50bp_sharpe_not_worse": bool(
            metrics["50bp"]["ml_reranker"]["sharpe"]
            >= metrics["50bp"]["matched_double_low"]["sharpe"]),
    }
    passed = all(gates.values())
    return {
        "decision": "PASS_PAPER_CANDIDATE" if passed else "REJECT_KEEP_RESEARCH",
        "gates": gates,
        "delta_10bp": {"cagr_pp": delta_cagr, "sharpe": delta_sharpe,
                       "max_drawdown_pp": delta_mdd,
                       "turnover_ratio": round(turn_ratio, 3)},
    }


def _plot_nav(navs: dict, path: Path) -> None:
    setup_chinese_font()
    fig, ax = plt.subplots(figsize=(11, 5.5))
    series = navs["10bp"]
    ax.plot(series["matched_double_low"], label="同构双低基准", linewidth=1.8)
    ax.plot(series["ml_reranker"], label="ML双低重排序", linewidth=2.0)
    ax.plot(series["canonical_main"], label="现行主策略参考", linewidth=1.2, alpha=0.65)
    ax.set_title("ML双低重排序：2023年至今严格滚动样本外（10bp）")
    ax.set_ylabel("净值")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _fmt(value) -> str:
    return "NA" if value is None else str(value)


def _render_report(payload: dict, chart_name: str) -> str:
    validation = payload["validation"]
    oos = payload["oos_model_ic"]
    lines = [
        "# ML 双低重排序研究报告",
        "",
        f"生成日期：{payload['generated_on']}。本报告是独立研究，不修改主策略、纸面盘或仪表盘。",
        "",
        "## 预注册设计",
        "",
        f"- 候选池：主策略过滤后的双低前 {CANDIDATE_POOL}。",
        f"- 持仓：{N_HOLD} 只，缓冲带 x{BUFFER_MULT:g}。",
        f"- 主版本：{int((1-ML_WEIGHT)*100)}% 双低横截面排名 + {int(ML_WEIGHT*100)}% ML 排名。",
        "- 标签：信号日后的执行开盘到下一次执行开盘的收益横截面排名。",
        f"- 验证：{VALIDATION_YEAR} 只选 Ridge/HGB；{OOS_START_YEAR} 至今逐年滚动，训练标签结束日必须严格早于预测年。",
        "- 成本：10/20/50bp，全部走统一回测引擎。",
        "",
        "## 数据与样本",
        "",
        f"- 周度信号日：{payload['data']['n_signal_dates']}。",
        f"- 样本行：{payload['data']['n_rows']}；有标签行：{payload['data']['n_labeled_rows']}。",
        f"- 候选池平均数量：{payload['data']['avg_candidates_per_date']}。",
        f"- 退出开盘缺失、退回退出日前已知收盘的标签：{payload['data']['n_exit_fallback_labels']}。",
        "",
        "## 验证集选模型（2022，不属于最终样本外）",
        "",
        "| 模型 | 平均Rank IC | IC为正比例 | 日期数 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name in ("ridge", "hgb"):
        m = validation[name]
        lines.append(f"| {name} | {_fmt(m['mean_ic'])} | {_fmt(m['positive_rate_pct'])}% | {m['n_dates']} |")
    lines += [
        "",
        f"锁定模型：**{payload['selected_model']}**。选择发生在 2022，之后不根据 2023+ 结果改模型。",
        "",
        "## 2023年至今滚动样本外预测能力",
        "",
        "| 模型 | 平均Rank IC | IC中位数 | IC为正比例 | 日期数 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in ("ridge", "hgb"):
        m = oos[name]
        lines.append(f"| {name} | {_fmt(m['mean_ic'])} | {_fmt(m['median_ic'])} | {_fmt(m['positive_rate_pct'])}% | {m['n_dates']} |")
    diag = payload["prediction_diagnostics"]
    gross = diag["gross_one_cycle_top20"]
    buffered = diag["gross_one_cycle_buffered_targets"]
    no_fallback = diag["ic_excluding_exit_fallback"]
    lines += [
        "",
        "### 排序信息是否到达前20名",
        "",
        f"- 剔除退出价代理样本后，平均 Rank IC 为 {_fmt(no_fallback['mean_ic'])}，"
        f"IC 为正比例 {_fmt(no_fallback['positive_rate_pct'])}%。",
        f"- 不计成本的一周期标签诊断：纯双低前20平均收益 {gross['base_mean_return_pct']}%，"
        f"混合排序前20为 {gross['blend_mean_return_pct']}%，差 {gross['blend_minus_base_bp']:+.2f}bp。",
        f"- 两组名单平均重叠 {gross['mean_membership_overlap_pct']}%，"
        f"混合排序单周期胜率 {gross['positive_spread_rate_pct']}%。",
        f"- 加入 x{BUFFER_MULT:g} 缓冲带后的实际目标名单，ML 相对双低的标签收益差变为 "
        f"{buffered['blend_minus_base_bp']:+.2f}bp/期，名单重叠 "
        f"{buffered['mean_membership_overlap_pct']}%。",
        "- 这只是标签层诊断，不替代下方含缓冲带、停牌和成本的统一引擎回测。",
        "",
        "## 样本外回测",
        "",
    ]
    for cost in ("10bp", "20bp", "50bp"):
        lines += [f"### {cost}", "", "| 组合 | CAGR | 最大回撤 | 夏普 | 年化换手 |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for key, label in (("matched_double_low", "同构双低基准"),
                           ("ml_reranker", "ML双低重排序"),
                           ("canonical_main", "现行主策略参考")):
            m = payload["backtest"][cost][key]
            lines.append(f"| {label} | {m['cagr_pct']}% | {m['max_drawdown_pct']}% | {m['sharpe']} | {m.get('annual_turnover_pct')}% |")
        lines.append("")
    verdict = payload["verdict"]
    lines += [
        f"![样本外净值]({chart_name})",
        "",
        "## 判定",
        "",
        f"结论：**{verdict['decision']}**。",
        "",
        f"10bp 相对同构双低：CAGR {verdict['delta_10bp']['cagr_pp']:+.2f} 个百分点，"
        f"夏普 {verdict['delta_10bp']['sharpe']:+.2f}，最大回撤变化 "
        f"{verdict['delta_10bp']['max_drawdown_pp']:+.2f} 个百分点，换手倍数 "
        f"{verdict['delta_10bp']['turnover_ratio']:.3f}。",
        "",
        "通过门槛：",
        "",
    ]
    for gate, passed in verdict["gates"].items():
        lines.append(f"- {'通过' if passed else '未通过'}：`{gate}`")
    lines += [
        "",
        "## 重要边界",
        "",
        "- 这是约四百个周度市场截面的滚动实验，不能把数万券周行当成独立时间样本。",
        "- 标签退出开盘缺失时使用退出日前最后已知收盘，仍未完整接入经正文复核的强赎/到期现金事件。",
        "- 当前正股日线不复权，正股动量跨分红送转时可能受机械跳变影响。",
        "- 模型只在双低前60重排，结论不能外推为全市场黑箱选券能力。",
        "- 本报告没有使用2023+结果回头挑特征、模型或30%混合比例。",
        "",
        "## 可复现入口",
        "",
        "```text",
        "py -3.14 -B -m src.backtest.run_ml_reranker",
        "```",
    ]
    return "\n".join(lines) + "\n"


def _builtin(value):
    if isinstance(value, dict):
        return {str(k): _builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_builtin(v) for v in value]
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (pd.Timestamp, date)):
        return str(value)
    return value


def run() -> dict:
    dataset, raw, open_w, close_w, eligible = load_dataset()
    validation, selected, fitted = validation_results(dataset)
    oos_predictions, walk_audit = {}, {}
    for name in ("ridge", "hgb"):
        pred, audit = walk_forward_predict(dataset, name)
        oos_predictions[name] = pred
        walk_audit[name] = audit
    selected_rows = oos_predictions[selected]
    if selected_rows.empty:
        raise RuntimeError("ML reranker has no 2023+ walk-forward predictions")
    base_scores, ml_scores = scores_from_predictions(
        selected_rows, raw.columns, ml_weight=ML_WEIGHT,
    )
    base_weights = signal_scores_to_weights(
        base_scores, raw.index, n_hold=N_HOLD, buffer_mult=BUFFER_MULT,
    )
    ml_weights = signal_scores_to_weights(
        ml_scores, raw.index, n_hold=N_HOLD, buffer_mult=BUFFER_MULT,
    )
    metrics, navs = _run_backtests(
        raw, open_w, close_w, eligible, base_weights, ml_weights,
    )
    oos_ic = {name: mean_rank_ic(rows) for name, rows in oos_predictions.items()}
    signal_counts = dataset.groupby("signal_date")["bond_code"].count()
    payload = {
        "generated_on": str(date.today()),
        "config": {
            "validation_year": VALIDATION_YEAR,
            "oos_start_year": OOS_START_YEAR,
            "candidate_pool": CANDIDATE_POOL,
            "n_hold": N_HOLD,
            "buffer_mult": BUFFER_MULT,
            "ml_weight": ML_WEIGHT,
            "costs_bps": list(COSTS_BPS),
            "features": list(FEATURE_COLUMNS),
        },
        "data": {
            "start": str(pd.to_datetime(dataset["signal_date"]).min().date()),
            "end": str(pd.to_datetime(dataset["signal_date"]).max().date()),
            "n_signal_dates": int(dataset["signal_date"].nunique()),
            "n_rows": int(len(dataset)),
            "n_labeled_rows": int(dataset["target_rank"].notna().sum()),
            "avg_candidates_per_date": round(float(signal_counts.mean()), 2),
            "n_exit_fallback_labels": int(
                (dataset["used_exit_fallback"] & dataset["future_return"].notna()).sum()
            ),
        },
        "validation": validation,
        "selected_model": selected,
        "oos_model_ic": oos_ic,
        "prediction_diagnostics": _prediction_diagnostics(
            selected_rows, base_weights, ml_weights,
        ),
        "walk_forward_audit": walk_audit,
        "feature_importance_validation": _importance(fitted[selected], dataset),
        "backtest": metrics,
    }
    payload["verdict"] = _verdict(metrics, oos_ic[selected])
    payload = _builtin(payload)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = str(date.today())
    json_path = REPORTS_DIR / f"ml_reranker_{stamp}.json"
    report_path = REPORTS_DIR / f"ml_reranker_{stamp}.md"
    chart_path = REPORTS_DIR / f"ml_reranker_nav_{stamp}.png"
    _plot_nav(navs, chart_path)
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.write_text(_render_report(payload, chart_path.name), encoding="utf-8")
    print(f"[ml_reranker] selected={selected} decision={payload['verdict']['decision']}")
    print(f"[ml_reranker] report={report_path}")
    print(f"[ml_reranker] json={json_path}")
    return payload


if __name__ == "__main__":
    run()

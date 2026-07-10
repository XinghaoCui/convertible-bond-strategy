"""生成主策略现实执行私人预览仪表盘。"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio

from src.backtest.realistic import RealisticConfig, run_realistic_baseline
from src.config import REPORTS_DIR, ensure_dirs
from src.reports.dashboard import embed_plotlyjs


def _div(fig: go.Figure) -> str:
    return pio.to_html(fig, include_plotlyjs=False, full_html=False)


def _figures(result: dict) -> tuple[str, str, str, str]:
    research, realistic = result["research"].nav, result["realistic"].nav
    nav_fig, dd_fig = go.Figure(), go.Figure()
    for nav, name, color in (
        (research, "当前研究口径", "#2563eb"),
        (realistic, "10万元现实执行口径", "#dc2626"),
    ):
        base = nav / nav.iloc[0]
        nav_fig.add_trace(go.Scatter(x=base.index, y=base, name=name,
                                     line=dict(color=color)))
        dd = (base / base.cummax() - 1) * 100
        dd_fig.add_trace(go.Scatter(x=dd.index, y=dd, name=name,
                                    line=dict(color=color)))
    bench = result["benchmark"]
    if bench is not None and len(bench):
        b = bench.reindex(research.index).ffill().dropna()
        nav_fig.add_trace(go.Scatter(x=b.index, y=b / b.iloc[0],
                                     name="中证转债指数", line=dict(color="#64748b")))
    nav_fig.update_layout(title="净值对比（起点=1.0）", hovermode="x unified")
    dd_fig.update_layout(title="回撤对比", yaxis_title="回撤 %", hovermode="x unified")

    rm, xm = result["research_metrics"], result["realistic_metrics"]
    years = sorted(set(rm["by_year_pct"]) | set(xm["by_year_pct"]))
    year_fig = go.Figure()
    year_fig.add_bar(x=years, y=[rm["by_year_pct"].get(y) for y in years],
                     name="当前研究口径", marker_color="#2563eb")
    year_fig.add_bar(x=years, y=[xm["by_year_pct"].get(y) for y in years],
                     name="10万元现实执行口径", marker_color="#dc2626")
    year_fig.update_layout(title="分年收益", barmode="group", yaxis_title="收益 %")

    reasons = result["diagnostics"]["execution_reasons"]
    reason_fig = go.Figure(go.Bar(
        x=list(reasons) or ["无"], y=list(reasons.values()) or [0],
        marker_color="#f59e0b",
    ))
    reason_fig.update_layout(title="执行约束触发次数")
    return tuple(_div(f) for f in (nav_fig, dd_fig, year_fig, reason_fig))


def _card(name: str, m: dict) -> str:
    return (f"<div class='card'><b>{name}</b><br>CAGR {m.get('cagr_pct')}% ｜ "
            f"最大回撤 {m.get('max_drawdown_pct')}% ｜ 夏普 {m.get('sharpe')} ｜ "
            f"年化换手 {m.get('annual_turnover_pct')}%</div>")


def assemble(result: dict) -> str:
    nav, dd, years, reasons = _figures(result)
    cfg, rules = result["config"], result["rules"]
    rm, xm, diag = result["research_metrics"], result["realistic_metrics"], result["diagnostics"]
    cal, trade = diag["slippage_calibration"], diag["trade_metrics"]
    body = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>主策略现实执行私人预览</title><style>
body{{font-family:"Microsoft YaHei",sans-serif;margin:24px;background:#fafafa;color:#222}}
h1{{font-size:22px}} h2{{font-size:17px;border-left:4px solid #dc2626;padding-left:8px;margin-top:28px}}
.note{{color:#555;font-size:13px;line-height:1.7}} .cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:10px}}
.card{{background:#fff;border:1px solid #ddd;border-radius:6px;padding:12px;line-height:1.8}}
table{{border-collapse:collapse;width:100%;background:#fff}} td,th{{border:1px solid #ddd;padding:8px;text-align:left}}
</style></head><body><h1>主策略现实执行私人预览</h1>
<div class="note">生成于 {dt.date.today()}。私人学习实验，不替换正式仪表盘，不代表真实账户收益。</div>
<h2>结果</h2><div class="cards">{_card("当前研究口径", rm)}{_card("10万元现实执行口径", xm)}</div>
<h2>参数</h2><table>
<tr><th>资金</th><td>{cfg['initial_capital']:,.0f}元</td><th>整手</th><td>{rules['min_lot']}张</td></tr>
<tr><th>额外滑点</th><td>{rules['slippage_bps']}bp/边</td><th>显式费用</th><td>{(rules['commission_rate']+rules['exchange_fee_rate']+rules['regulatory_fee_rate'])*10000:.1f}bp/边</td></tr>
<tr><th>容量</th><td>上一交易日已完成成交量的{rules['volume_cap_pct']:.2%}</td><th>重试</th><td>{cfg['retry_unfilled_days']}个交易日，仅未解决券</td></tr>
<tr><th>执行</th><td>名单冻结、先卖后买</td><th>现金</th><td>不得为负</td></tr>
<tr><th>尾部压力</th><td colspan="3">长期无新价且末价低于{cfg['distress_terminal_threshold']:.0f}元，按零回收</td></tr>
</table><div class="note">滑点校准样本{cal['n']}笔，中位{cal['median_bps']}bp，P75 {cal['p75_bps']}bp，采用{cal['used_bps']}bp。{cal['note']}。</div>
<h2>净值与回撤</h2>{nav}{dd}<h2>分年收益</h2>{years}
<h2>执行诊断</h2><div class="cards"><div class="card">成交笔数 {trade.get('n_trades')}<br>成交率 {trade.get('fill_rate_pct')}%<br>部分成交 {trade.get('n_partial_fills')}</div>
<div class="card">执行后平均现金 {diag.get('avg_execution_cash_pct')}%<br>最高现金 {diag.get('max_execution_cash_pct')}%<br>最低现金 {diag.get('min_execution_cash_pct')}%</div></div>{reasons}
<div class="note"><b>诚实边界：</b>{diag['known_boundary']}；成交量只有日频，无法复原集合竞价队列和盘中临停。票息、强赎、回售和真实清偿时间线尚未完整进入引擎。</div>
</body></html>"""
    return embed_plotlyjs(body)


def run(output_dir: str | Path | None = None) -> dict[str, Path]:
    ensure_dirs()
    result = run_realistic_baseline(RealisticConfig())
    out = Path(output_dir) if output_dir else REPORTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    stem = f"realistic_dashboard_{dt.date.today().isoformat()}"
    html_path, json_path = out / f"{stem}.html", out / f"{stem}.json"
    html_path.write_text(assemble(result), encoding="utf-8")
    payload = {k: result[k] for k in ("config", "rules", "research_metrics",
                                      "realistic_metrics", "diagnostics")}
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[realistic_dashboard] {html_path}")
    return {"html": html_path, "json": json_path}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    run(args.output_dir)


if __name__ == "__main__":
    main()

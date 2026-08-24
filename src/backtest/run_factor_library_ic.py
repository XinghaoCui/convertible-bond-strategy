"""Build one auditable IC ledger for all reproducible factor scores.

Run from the repository root::

    python -B -m src.backtest.run_factor_library_ic

The command writes research reports only.  It does not update the dashboard,
paper accounts, or any production strategy configuration.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.calendar import rebalance_dates
from src.backtest.loader import aligned_wides
from src.backtest.recent_attribution import (
    build_opportunity_rows,
    complete_signal_windows,
)
from src.backtest.research_eligibility import observed_signal_day_mask
from src.config import DATA_DIR, REPO_ROOT, REPORTS_DIR, ensure_dirs
from src.data.panel import load_all
from src.data.storage import load_latest_universe
from src.strategy.external_alpha import build_external_alpha_signals
from src.strategy.filters import main_strategy_eligible
from src.strategy.hard_value import hard_value_residual_from_wides
from src.strategy.literature_ohlc_factors import build_literature_ohlc_signals
from src.strategy.literature_timeseries_factors import (
    build_literature_timeseries_signals,
)
from src.strategy.liquidity_return_factors import (
    FACTOR_NAMES as LIQUIDITY_RETURN_FACTOR_NAMES,
    build_liquidity_return_signals,
)
from src.strategy.microstructure_pattern_factors import (
    FACTOR_NAMES as MICROSTRUCTURE_FACTOR_NAMES,
    UnresolvedTerminalLabelsError,
    candle_pattern_codes,
    causal_kline_pattern_score,
    stock_amihud_score,
)
from src.strategy.option_linkage_factors import (
    FACTOR_NAMES as OPTION_FACTOR_NAMES,
    build_option_linkage_signals,
)
from src.strategy.recent_factors import (
    build_recent_factor_signals,
    simple_returns,
)
from src.strategy.downward import cumulative_revisions_wide
from src.strategy.signals import _zscore

START_2023 = pd.Timestamp("2023-01-01")
END_2024 = pd.Timestamp("2024-12-31")
START_2025 = pd.Timestamp("2025-01-01")
MIN_CROSS_SECTION = 20
N_HOLD = 20
BUFFER = 2.0
NEW_FACTOR_NAMES = (
    OPTION_FACTOR_NAMES
    + MICROSTRUCTURE_FACTOR_NAMES
    + LIQUIDITY_RETURN_FACTOR_NAMES
)

FACTOR_META = {
    "double_low": ("双低", "估值", "既有主策略"),
    "low_price": ("低价", "估值", "已探索"),
    "low_premium": ("低转股溢价", "估值", "已探索"),
    "debt_floor_ratio": ("债底溢价", "债性", "已探索"),
    "deep_value": ("深度价值", "债性", "纸面研究候选"),
    "zscore_double_low_cross_section": ("截面ZScore双低", "估值", "已否决"),
    "issue_size": ("小发行规模", "供给", "已否决"),
    "weighted_double_low_k05": ("配比双低 k=0.5", "估值参数", "历史试验"),
    "weighted_double_low_k15": ("配比双低 k=1.5", "估值参数", "历史试验"),
    "weighted_double_low_k2": ("配比双低 k=2", "估值参数", "历史试验"),
    "weighted_double_low_k3": ("配比双低 k=3", "估值参数", "历史试验"),
    "weighted_double_low_k5": ("配比双低 k=5", "估值参数", "历史试验"),
    "size_tilt_20": ("双低+20%小盘倾斜", "估值参数", "已否决"),
    "size_tilt_30": ("双低+30%小盘倾斜", "估值参数", "已否决"),
    "size_tilt_50": ("双低+50%小盘倾斜", "估值参数", "已否决"),
    "double_low_smooth_5": ("双低5日平滑", "估值时序", "历史降换手试验"),
    "double_low_smooth_10": ("双低10日平滑", "估值时序", "历史降换手试验"),
    "double_low_smooth_20": ("双低20日平滑", "估值时序", "历史降换手试验"),
    "redeem_penalty_score": ("强赎风险分层惩罚", "条款代理", "已否决"),
    "defensive_layer_score": ("分层防守分", "复合价值", "历史组合组件"),
    "aggressive_layer_score": ("分层进攻分", "复合股性", "历史组合组件"),
    "downward_conv_value": ("低转股价值下修候选", "条款代理", "已否决"),
    "downward_refined_score": ("因果下修复合分", "条款代理", "已否决"),
    "cb_reversal_20": ("转债20日反转", "量价", "已否决"),
    "cb_momentum_60": ("转债60日动量", "量价", "已否决"),
    "stock_momentum_60": ("正股60日动量", "正股", "已否决"),
    "cb_lowvol_60": ("转债60日低波", "低波", "研究候选"),
    "cb_amplitude_20": ("转债20日低振幅", "低波", "研究候选"),
    "stock_downside_vol_40": ("正股下行半波动", "正股波动", "已否决"),
    "stock_rsj_40": ("正股RSJ", "正股波动", "已否决"),
    "cb_rsj_40": ("转债RSJ", "转债波动", "已否决"),
    "cheap_option_proxy_40": ("粗便宜期权代理", "期权", "已否决"),
    "stock_cb_gap_10_premium_neutral": (
        "正股拉动-转债滞后",
        "债股联动",
        "已否决",
    ),
    "premium_volume_confirmation": (
        "低溢价+成交活跃",
        "量价",
        "已否决",
    ),
    "hard_value_residual": ("硬价值残差", "相对价值", "已否决"),
    "stock_minus_cb_amplitude_20": ("正股-转债振幅差", "债股联动", "已否决"),
    "cb_ideal_amplitude_20": ("转债理想振幅", "量价", "已否决"),
    "stock_price_to_high_60": ("正股PriceToHigh", "正股量价", "近期风格"),
    "double_low_zscore_126": ("双低时序ZScore", "估值时序", "已否决"),
    "premium_zscore_63": ("溢价率时序ZScore", "估值时序", "已否决"),
    "parity_floor_zscore_126": ("平价/债底时序ZScore", "相对价值", "已否决"),
    "iv_realized_vol_gap_20": ("BS简化隐波差", "期权", "本轮新候选"),
    "bs_return_gamma": ("BS优化Gamma", "期权", "本轮新候选"),
    "cb_stock_corr_20": ("转债-正股收益相关性", "债股联动", "本轮新候选"),
    "stock_amihud_120": ("正股Amihud 120日", "微观结构", "本轮新候选"),
    "causal_kline_pattern_480_20_40": (
        "因果K线形态",
        "转债形态",
        "本轮新候选",
    ),
    "cb_reversal_5": ("转债5日反转", "转债量价", "本轮第二批候选"),
    "cb_amihud_120": ("转债Amihud 120日", "转债流动性", "本轮第二批候选"),
    "cb_dollar_volume_stability_60": (
        "转债成交额稳定性60日",
        "转债流动性",
        "本轮第二批候选",
    ),
}


def source_tree_fingerprint() -> str:
    """Hash every Python source file used by the reproducible research tree."""
    digest = hashlib.sha256()
    for path in sorted((REPO_ROOT / "src").rglob("*.py")):
        relative = path.relative_to(REPO_ROOT).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def file_manifest(paths: list[Path], *, root: Path = REPO_ROOT) -> dict:
    """Hash an explicit input set so later stages cannot mix data revisions."""
    entries = []
    aggregate = hashlib.sha256()
    for path in sorted({Path(item).resolve() for item in paths}):
        if not path.is_file():
            raise FileNotFoundError(f"research input is missing: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        try:
            relative = path.relative_to(root.resolve()).as_posix()
        except ValueError:
            relative = path.as_posix()
        item_hash = digest.hexdigest()
        size = int(path.stat().st_size)
        entries.append({
            "path": relative,
            "size": size,
            "sha256": item_hash,
        })
        aggregate.update(relative.encode("utf-8"))
        aggregate.update(b"\0")
        aggregate.update(str(size).encode("ascii"))
        aggregate.update(b"\0")
        aggregate.update(item_hash.encode("ascii"))
        aggregate.update(b"\0")
    return {
        "sha256": aggregate.hexdigest(),
        "file_count": len(entries),
        "total_bytes": int(sum(item["size"] for item in entries)),
        "files": entries,
    }


def _paired_existing_paths(paths: tuple[Path, ...], *, label: str) -> list[Path]:
    """Return a complete optional artifact family or reject a partial family."""
    present = [Path(path).is_file() for path in paths]
    if any(present) and not all(present):
        missing = [str(path) for path, exists in zip(paths, present) if not exists]
        raise RuntimeError(f"{label} artifact family is incomplete: {missing}")
    return list(paths) if all(present) else []


def _terminal_source_path(source: object, *, label: str) -> Path:
    """Read one explicit path/hash descriptor from a terminal-data manifest."""
    if not isinstance(source, dict):
        raise RuntimeError(f"terminal cash manifest has no {label} descriptor")
    path_text = str(source.get("path", "")).strip()
    expected_hash = str(source.get("sha256", "")).strip().lower()
    if (
        not path_text
        or len(expected_hash) != 64
        or any(character not in "0123456789abcdef" for character in expected_hash)
    ):
        raise RuntimeError(f"terminal cash manifest has invalid {label} descriptor")
    path = Path(path_text)
    if not path.is_file():
        raise RuntimeError(f"terminal cash manifest {label} file is missing: {path}")
    actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual_hash != expected_hash:
        raise RuntimeError(f"terminal cash manifest {label} hash mismatch")
    return path


def terminal_research_input_paths(*, data_dir: Path = DATA_DIR) -> list[Path]:
    """Resolve the exact terminal files indirectly read by microstructure factors.

    Content-addressed PDFs come only from the verified-cash manifest.  The cache
    directory is deliberately not scanned because it also contains unrelated and
    temporary files.
    """
    redemption = Path(data_dir) / "redemption"
    history = redemption / "corporate_action_history.csv"
    history_meta = redemption / "corporate_action_history_coverage.json"
    paths = _paired_existing_paths(
        (history, history_meta),
        label="corporate-action history/meta",
    )
    event_path = redemption / "terminal_verified_cash_events.csv"
    manifest_path = redemption / "terminal_verified_cash_events.json"
    sidecar_paths = _paired_existing_paths(
        (event_path, manifest_path),
        label="verified terminal cash CSV/JSON",
    )
    if not sidecar_paths:
        return paths

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError) as exc:
        raise RuntimeError("verified terminal cash manifest is invalid") from exc
    if not isinstance(manifest, dict) or not isinstance(manifest.get("inputs"), dict):
        raise RuntimeError("verified terminal cash manifest has no inputs")
    inputs = manifest["inputs"]
    paths.extend(sidecar_paths)

    required_sources = (
        ("corporate_action_history", "corporate-action history"),
        ("corporate_action_coverage", "corporate-action history meta"),
        ("raw_corporate_action_history", "raw corporate-action history"),
        ("review_queue", "terminal review queue"),
        ("terminal_manifest", "terminal evidence audit CSV"),
        ("terminal_manifest_json", "terminal evidence audit JSON"),
    )
    for key, label in required_sources:
        paths.append(_terminal_source_path(inputs.get(key), label=label))

    identity = inputs.get("official_listing_identity")
    identity_path = _terminal_source_path(identity, label="official identity CSV")
    if not isinstance(identity, dict):
        raise RuntimeError("terminal cash manifest has no official identity")
    identity_manifest = {
        "path": identity.get("manifest_path"),
        "sha256": identity.get("manifest_sha256"),
    }
    paths.extend([
        identity_path,
        _terminal_source_path(identity_manifest, label="official identity JSON"),
    ])

    for key, label in (
        ("pdf_extract_files", "terminal PDF extract files"),
        ("official_pdf_files", "verified official PDF files"),
    ):
        sources = inputs.get(key)
        if not isinstance(sources, list) or not sources:
            raise RuntimeError(f"terminal cash manifest has no {label}")
        for index, source in enumerate(sources, start=1):
            paths.append(
                _terminal_source_path(source, label=f"{label} {index}")
            )

    resolution = inputs.get("terminal_cash_date_resolutions")
    resolution_manifest = inputs.get("terminal_cash_date_resolution_manifest")
    if bool(resolution) != bool(resolution_manifest):
        raise RuntimeError("terminal cash date-resolution pair is incomplete")
    if resolution and resolution_manifest:
        paths.extend([
            _terminal_source_path(resolution, label="terminal cash resolutions CSV"),
            _terminal_source_path(
                resolution_manifest,
                label="terminal cash resolutions JSON",
            ),
        ])
    return paths


def research_input_manifest() -> dict:
    """Manifest every local data file read by the unified factor ledger."""
    paths = [
        DATA_DIR / "daily" / "double_low_panel.csv",
        DATA_DIR / "cb_universe" / "cb_universe_latest.csv",
        DATA_DIR / "cgb_10y_yield.csv",
        DATA_DIR / "benchmark_cbond_index.csv",
    ]
    paths.extend(terminal_research_input_paths())
    for path in (DATA_DIR / "redemption" / "redemption_guard_latest.csv",):
        if path.exists():
            paths.append(path)
    for relative in ("daily/cb", "daily/stock", "adj_logs"):
        paths.extend(sorted((DATA_DIR / relative).glob("*.csv")))
    return file_manifest(paths)


def research_fingerprint_bundle() -> dict:
    """Capture every mutable input that can affect the unified IC run."""
    return {
        "source_tree_sha256": source_tree_fingerprint(),
        "input_data_manifest": research_input_manifest(),
        "protocol_manifest": research_protocol_manifest(),
    }


def assert_research_inputs_unchanged(before: dict, after: dict) -> None:
    """Fail closed if code, data, or protocol files changed during a run."""
    changed: list[str] = []
    for key in (
        "source_tree_sha256",
        "input_data_manifest",
        "protocol_manifest",
        "corporate_action_manifest",
    ):
        if key in before or key in after:
            if before.get(key) != after.get(key):
                changed.append(key)
    if changed:
        raise RuntimeError(
            "research inputs changed during run: " + ",".join(changed)
        )


def research_protocol_manifest() -> dict:
    """Lock the written protocols separately from executable source code."""
    paths = sorted((REPO_ROOT / "docs" / "factor_library").glob("*.md"))
    paths.append(REPO_ROOT / "docs" / "factor_experiment_registry.md")
    return file_manifest(paths)


def _normalise_code(series: pd.Series) -> pd.Series:
    return series.astype("string").str.extract(r"(\d+)", expand=False).str.zfill(6)


def _pivot_field(
    frame: pd.DataFrame,
    code_column: str,
    field: str,
    index: pd.Index,
) -> pd.DataFrame:
    clean = frame.loc[:, ["date", code_column, field]].copy()
    clean["date"] = pd.to_datetime(clean["date"], errors="coerce")
    clean[code_column] = _normalise_code(clean[code_column])
    clean[field] = pd.to_numeric(clean[field], errors="coerce")
    clean = (
        clean.dropna(subset=["date", code_column])
        .sort_values(["date", code_column])
        .drop_duplicates(["date", code_column], keep="last")
    )
    return clean.pivot(
        index="date",
        columns=code_column,
        values=field,
    ).reindex(index=index)


def _map_stock_to_bonds(
    stock_wide: pd.DataFrame,
    bond_to_stock: pd.Series,
    bond_columns: pd.Index,
) -> pd.DataFrame:
    mapping = bond_to_stock.reindex(bond_columns.astype(str))
    source_columns = pd.Index(mapping.astype("string"))
    mapped = stock_wide.reindex(columns=source_columns)
    mapped.columns = bond_columns
    missing = mapping.isna()
    if missing.any():
        mapped.loc[:, missing.to_numpy()] = np.nan
    return mapped


def _load_wides(
    index: pd.Index,
    columns: pd.Index,
) -> tuple[
    dict[str, pd.DataFrame],
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
]:
    panel = pd.read_csv(
        DATA_DIR / "daily" / "double_low_panel.csv",
        dtype={"bond_code": str},
        parse_dates=["date"],
    )
    panel["bond_code"] = _normalise_code(panel["bond_code"])
    panel = panel.sort_values(["date", "bond_code"]).drop_duplicates(
        ["date", "bond_code"],
        keep="last",
    )
    fields = (
        "bond_price",
        "premium_em_pct",
        "bond_floor",
        "conv_value_em",
        "double_low",
    )
    panel_wides = {
        field: panel.pivot(
            index="date",
            columns="bond_code",
            values=field,
        ).reindex(index=index, columns=columns)
        for field in fields
    }

    cb = load_all("cb")
    stock = load_all("stock")
    if cb.empty or stock.empty:
        raise FileNotFoundError("CB or stock daily history is empty")
    universe = load_latest_universe().copy()
    universe["bond_code"] = _normalise_code(universe["bond_code"])
    universe["stock_code"] = _normalise_code(universe["stock_code"])
    universe = universe.drop_duplicates("bond_code", keep="last")
    mapping = universe.set_index("bond_code")["stock_code"]

    cb_high = _pivot_field(cb, "bond_code", "high", index).reindex(columns=columns)
    cb_low = _pivot_field(cb, "bond_code", "low", index).reindex(columns=columns)
    cb_volume = _pivot_field(cb, "bond_code", "volume", index).reindex(
        columns=columns,
    )
    stock_by_code = {
        field: _pivot_field(stock, "stock_code", field, index)
        for field in ("high", "low", "close", "amount")
    }
    stock_wides = {
        field: _map_stock_to_bonds(wide, mapping, columns)
        for field, wide in stock_by_code.items()
    }
    maturity = pd.to_datetime(
        universe.set_index("bond_code")["maturity_date"],
        errors="coerce",
    ).reindex(columns)
    return (
        {**panel_wides, "cb_high": cb_high, "cb_low": cb_low},
        stock_wides["high"],
        stock_wides["low"],
        stock_wides["close"],
        stock_wides["amount"],
        cb_volume,
        maturity,
        universe.set_index("bond_code")["issue_size"].reindex(columns),
    )


def terminal_gated_factor(
    name: str,
    builder,
    template: pd.DataFrame,
    blocked_factors: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Fail closed by default, or preserve an explicit BLOCKED batch row."""
    try:
        return builder()
    except UnresolvedTerminalLabelsError as exc:
        if blocked_factors is None:
            raise
        blocked_factors[name] = str(exc)
        return pd.DataFrame(
            np.nan,
            index=template.index,
            columns=template.columns,
        )


def build_factor_signals(
    raw: pd.DataFrame,
    open_wide: pd.DataFrame,
    close_wide: pd.DataFrame,
    signal_dates: pd.Index,
    *,
    blocked_factors: dict[str, str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Build every reproducible lower-is-better score on common axes.

    The default remains fail-closed. Batch ledgers may pass ``blocked_factors``
    so one factor with an explicit terminal-label gate is retained as an all-NaN
    row and marked BLOCKED instead of aborting unrelated factor tests.
    """
    (
        fields,
        stock_high,
        stock_low,
        stock_close,
        stock_amount,
        cb_volume,
        maturity,
        issue_size,
    ) = _load_wides(raw.index, raw.columns)
    price = fields["bond_price"]
    premium = fields["premium_em_pct"]
    floor = fields["bond_floor"].where(fields["bond_floor"] > 0)
    conversion = fields["conv_value_em"]

    issue_numeric = pd.to_numeric(issue_size, errors="coerce")
    issue_wide = pd.DataFrame(
        np.broadcast_to(issue_numeric.to_numpy(), raw.shape),
        index=raw.index,
        columns=raw.columns,
    ).where(raw.notna())
    cb_returns = simple_returns(close_wide)
    cb_amplitude = (
        ((fields["cb_high"] - fields["cb_low"]) / close_wide)
        .where(fields["cb_high"].ge(fields["cb_low"]) & close_wide.gt(0))
        .rolling(20, min_periods=10)
        .mean()
    )
    base_rank = raw.rank(axis=1, pct=True)
    size_rank = issue_wide.rank(axis=1, pct=True)
    floor_gap = (price / floor - 1.0).where(floor.gt(0))

    def rank_score(
        parts: tuple[pd.DataFrame, ...],
        weights: tuple[float, ...],
    ) -> pd.DataFrame:
        if len(parts) != len(weights):
            raise ValueError("parts and weights length mismatch")
        result = pd.DataFrame(
            0.0,
            index=raw.index,
            columns=raw.columns,
        )
        for part, weight in zip(parts, weights, strict=True):
            result = result + part.rank(axis=1, pct=True) * float(weight)
        return result

    revisions = cumulative_revisions_wide(raw.index, raw.columns)
    downward_refined = rank_score(
        (conversion, floor_gap, premium, revisions),
        (0.45, 0.25, 0.20, 0.10),
    )

    signals = {
        "double_low": raw,
        "low_price": price,
        "low_premium": premium,
        "debt_floor_ratio": price / floor,
        "deep_value": (
            0.5 * conversion.rank(axis=1, pct=True)
            + 0.5 * (price / floor).rank(axis=1, pct=True)
        ).where(conversion.notna() & floor.notna()),
        "zscore_double_low_cross_section": _zscore(price) + _zscore(premium),
        "issue_size": issue_wide,
        "weighted_double_low_k05": price + 0.5 * premium,
        "weighted_double_low_k15": price + 1.5 * premium,
        "weighted_double_low_k2": price + 2.0 * premium,
        "weighted_double_low_k3": price + 3.0 * premium,
        "weighted_double_low_k5": price + 5.0 * premium,
        "size_tilt_20": 0.8 * base_rank + 0.2 * size_rank,
        "size_tilt_30": 0.7 * base_rank + 0.3 * size_rank,
        "size_tilt_50": 0.5 * base_rank + 0.5 * size_rank,
        "double_low_smooth_5": raw.rolling(5, min_periods=3).mean(),
        "double_low_smooth_10": raw.rolling(10, min_periods=5).mean(),
        "double_low_smooth_20": raw.rolling(20, min_periods=10).mean(),
        "redeem_penalty_score": (
            raw
            + conversion.ge(117.0).astype(float) * 20.0
            + conversion.ge(130.0).astype(float) * 30.0
        ),
        "defensive_layer_score": rank_score(
            (price, premium, floor_gap),
            (0.45, 0.30, 0.25),
        ),
        "aggressive_layer_score": rank_score(
            (premium, -conversion),
            (0.65, 0.35),
        ),
        "downward_conv_value": conversion,
        "downward_refined_score": downward_refined,
        "cb_reversal_20": close_wide / close_wide.shift(20) - 1.0,
        "cb_momentum_60": -(close_wide / close_wide.shift(60) - 1.0),
        "stock_momentum_60": -(stock_close / stock_close.shift(60) - 1.0),
        "cb_lowvol_60": cb_returns.rolling(60, min_periods=30).std(),
        "cb_amplitude_20": cb_amplitude,
    }
    signals.update(
        build_recent_factor_signals(
            stock_close,
            close_wide,
            premium,
        )
    )
    signals.update(
        build_external_alpha_signals(
            stock_close,
            close_wide,
            premium,
            cb_volume,
        )
    )
    signals["hard_value_residual"] = hard_value_residual_from_wides(
        price,
        floor,
        conversion,
    )
    signals.update(
        build_literature_ohlc_signals(
            fields["cb_high"],
            fields["cb_low"],
            close_wide,
            stock_high,
            stock_low,
            stock_close,
        )
    )
    signals.update(
        build_literature_timeseries_signals(
            raw,
            premium,
            conversion,
            floor,
        )
    )
    rate = pd.read_csv(
        DATA_DIR / "cgb_10y_yield.csv",
        parse_dates=["date"],
    ).set_index("date")["yield_pct"] / 100.0
    signals.update(
        build_option_linkage_signals(
            price,
            floor,
            conversion,
            close_wide,
            stock_close,
            maturity,
            rate,
            signal_dates=signal_dates,
        )
    )
    signals["stock_amihud_120"] = stock_amihud_score(
        stock_close,
        stock_amount,
    )
    signals.update(
        build_liquidity_return_signals(
            close_wide,
            cb_volume,
        )
    )
    benchmark = pd.read_csv(
        DATA_DIR / "benchmark_cbond_index.csv",
        parse_dates=["date"],
    ).set_index("date")["close"]
    patterns = candle_pattern_codes(
        open_wide,
        fields["cb_high"],
        fields["cb_low"],
        close_wide,
    )
    causal_name = "causal_kline_pattern_480_20_40"
    signals[causal_name] = terminal_gated_factor(
        causal_name,
        lambda: causal_kline_pattern_score(
            patterns,
            close_wide,
            benchmark,
            signal_dates=signal_dates,
        ),
        raw,
        blocked_factors,
    )
    missing_meta = set(signals).difference(FACTOR_META)
    if missing_meta:
        raise ValueError(f"Factor metadata missing: {sorted(missing_meta)}")
    return signals


def _finite_numeric_frame(
    rows: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:
    """Return selected columns with every non-finite numeric value missing."""
    frame = rows.loc[:, columns].copy()
    for column in columns:
        if column != "signal_date":
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.replace([np.inf, -np.inf], np.nan)


def attach_factor(rows: pd.DataFrame, score: pd.DataFrame) -> pd.DataFrame:
    """Attach one wide factor to fixed opportunity rows without rebuilding them."""
    values = np.full(len(rows), np.nan, dtype=float)
    for signal, positions in rows.groupby("signal_date", sort=False).groups.items():
        day = pd.Timestamp(signal)
        if day not in score.index:
            continue
        codes = rows.loc[positions, "bond_code"].astype(str)
        day_values = pd.to_numeric(
            score.loc[day].reindex(codes).to_numpy(),
            errors="coerce",
        )
        day_values = np.where(np.isfinite(day_values), day_values, np.nan)
        values[np.asarray(positions, dtype=int)] = day_values
    out = rows.copy()
    out["factor"] = values
    return out


def label_slice(
    rows: pd.DataFrame,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    sample = rows
    if start is not None:
        sample = sample[sample["entry_date"] >= start]
    if end is not None:
        sample = sample[sample["exit_date"] <= end]
    return sample


def rank_ic_series(
    rows: pd.DataFrame,
    *,
    min_cross_section: int = MIN_CROSS_SECTION,
) -> pd.Series:
    """Weekly Spearman IC where lower factor scores predict higher returns."""
    complete = _finite_numeric_frame(
        rows,
        ["signal_date", "factor", "forward_return"],
    ).dropna()
    if complete.empty:
        return pd.Series(dtype=float)
    grouped = complete.groupby("signal_date", sort=True)
    complete["x"] = grouped["factor"].rank(
        method="average", ascending=False,
    )
    complete["y"] = grouped["forward_return"].rank(method="average")
    complete["x_centered"] = complete["x"] - grouped["x"].transform("mean")
    complete["y_centered"] = complete["y"] - grouped["y"].transform("mean")
    complete["xy"] = complete["x_centered"] * complete["y_centered"]
    complete["x2"] = complete["x_centered"] ** 2
    complete["y2"] = complete["y_centered"] ** 2
    aggregate = complete.groupby("signal_date", sort=True).agg(
        n=("factor", "size"),
        factor_unique=("factor", "nunique"),
        xy=("xy", "sum"),
        x2=("x2", "sum"),
        y2=("y2", "sum"),
    )
    denominator = np.sqrt(aggregate["x2"] * aggregate["y2"])
    values = (aggregate["xy"] / denominator).where(
        aggregate["n"].ge(min_cross_section)
        & aggregate["factor_unique"].ge(2)
        & denominator.gt(0),
    )
    values.index = pd.DatetimeIndex(values.index)
    return values.dropna().astype(float).sort_index()


def incremental_rank_ic_series(
    rows: pd.DataFrame,
    *,
    min_cross_section: int = MIN_CROSS_SECTION,
) -> pd.Series:
    """Two-sided partial rank IC controlling for weekly double-low rank.

    ``build_opportunity_rows`` keeps the baseline double-low score in ``score``.
    Both the factor rank and forward-return rank are regressed on an intercept
    and double-low rank.  Their residual correlation is the standard partial
    rank correlation.  Weeks with insufficient support or degenerate ranks are
    omitted and therefore fail closed in downstream gates.
    """
    complete = _finite_numeric_frame(
        rows,
        ["signal_date", "factor", "score", "forward_return"],
    ).dropna()
    if complete.empty:
        return pd.Series(dtype=float)
    grouped = complete.groupby("signal_date", sort=True)
    complete["x"] = grouped["factor"].rank(
        method="average", ascending=False,
    )
    complete["baseline"] = grouped["score"].rank(
        method="average", ascending=False,
    )
    complete["y"] = grouped["forward_return"].rank(method="average")
    for column in ("x", "baseline", "y"):
        complete[f"{column}_centered"] = (
            complete[column]
            - complete.groupby("signal_date")[column].transform("mean")
        )
    complete["xb"] = complete["x_centered"] * complete["baseline_centered"]
    complete["yb"] = complete["y_centered"] * complete["baseline_centered"]
    complete["b2"] = complete["baseline_centered"] ** 2
    beta_parts = complete.groupby("signal_date", sort=True)[
        ["xb", "yb", "b2"]
    ].transform("sum")
    beta_x = (beta_parts["xb"] / beta_parts["b2"]).where(
        beta_parts["b2"] > 0
    )
    beta_y = (beta_parts["yb"] / beta_parts["b2"]).where(
        beta_parts["b2"] > 0
    )
    complete["x_residual"] = (
        complete["x_centered"] - beta_x * complete["baseline_centered"]
    )
    complete["y_residual"] = (
        complete["y_centered"] - beta_y * complete["baseline_centered"]
    )
    complete["xy_residual"] = complete["x_residual"] * complete["y_residual"]
    complete["x_residual2"] = complete["x_residual"] ** 2
    complete["y_residual2"] = complete["y_residual"] ** 2
    aggregate = complete.groupby("signal_date", sort=True).agg(
        n=("factor", "size"),
        factor_unique=("factor", "nunique"),
        baseline_unique=("score", "nunique"),
        return_unique=("forward_return", "nunique"),
        x_residual_unique=("x_residual", "nunique"),
        y_residual_unique=("y_residual", "nunique"),
        xy=("xy_residual", "sum"),
        x2=("x_residual2", "sum"),
        y2=("y_residual2", "sum"),
    )
    denominator = np.sqrt(aggregate["x2"] * aggregate["y2"])
    values = (aggregate["xy"] / denominator).where(
        aggregate["n"].ge(min_cross_section)
        & aggregate["factor_unique"].ge(2)
        & aggregate["baseline_unique"].ge(2)
        & aggregate["return_unique"].ge(2)
        & aggregate["x_residual_unique"].ge(2)
        & aggregate["y_residual_unique"].ge(2)
        & denominator.gt(0),
    )
    values.index = pd.DatetimeIndex(values.index)
    return values.dropna().astype(float).sort_index()


def factor_baseline_rank_correlation(
    rows: pd.DataFrame,
    *,
    min_cross_section: int = MIN_CROSS_SECTION,
) -> pd.Series:
    """Weekly cross-sectional rank correlation with the double-low score."""
    complete = _finite_numeric_frame(
        rows,
        ["signal_date", "factor", "score"],
    ).dropna()
    if complete.empty:
        return pd.Series(dtype=float)
    grouped = complete.groupby("signal_date", sort=True)
    complete["x"] = grouped["factor"].rank(method="average")
    complete["y"] = grouped["score"].rank(method="average")
    complete["x_centered"] = complete["x"] - grouped["x"].transform("mean")
    complete["y_centered"] = complete["y"] - grouped["y"].transform("mean")
    complete["xy"] = complete["x_centered"] * complete["y_centered"]
    complete["x2"] = complete["x_centered"] ** 2
    complete["y2"] = complete["y_centered"] ** 2
    aggregate = complete.groupby("signal_date", sort=True).agg(
        n=("factor", "size"),
        factor_unique=("factor", "nunique"),
        baseline_unique=("score", "nunique"),
        xy=("xy", "sum"),
        x2=("x2", "sum"),
        y2=("y2", "sum"),
    )
    denominator = np.sqrt(aggregate["x2"] * aggregate["y2"])
    values = (aggregate["xy"] / denominator).where(
        aggregate["n"].ge(min_cross_section)
        & aggregate["factor_unique"].ge(2)
        & aggregate["baseline_unique"].ge(2)
        & denominator.gt(0),
    )
    values.index = pd.DatetimeIndex(values.index)
    return values.dropna().astype(float).sort_index()


def hac_mean_test(values: pd.Series, max_lag: int = 4) -> dict:
    """Newey-West mean test with a normal large-sample p-value."""
    clean = (
        pd.to_numeric(values, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .to_numpy(dtype=float)
    )
    n = len(clean)
    if n < 3:
        return {"t": None, "p": None}
    centered = clean - clean.mean()
    long_run = float(np.dot(centered, centered) / n)
    lag = min(int(max_lag), n - 1)
    for offset in range(1, lag + 1):
        covariance = float(
            np.dot(centered[offset:], centered[:-offset]) / n
        )
        weight = 1.0 - offset / float(lag + 1)
        long_run += 2.0 * weight * covariance
    if not np.isfinite(long_run) or long_run <= 0:
        return {"t": None, "p": None}
    standard_error = math.sqrt(long_run / n)
    statistic = float(clean.mean() / standard_error)
    p_value = float(math.erfc(abs(statistic) / math.sqrt(2.0)))
    return {"t": round(statistic, 6), "p": round(p_value, 8)}


def benjamini_hochberg(p_values: dict[str, float | None]) -> dict[str, float | None]:
    """BH q-values with the preregistered family size kept fixed.

    Missing p-values remain missing, but they still count as tests in the
    multiplicity denominator.  Otherwise a data-blocked candidate would make
    the surviving candidates easier to pass merely by disappearing.
    """
    valid = sorted(
        (
            (name, float(value))
            for name, value in p_values.items()
            if value is not None and np.isfinite(float(value))
        ),
        key=lambda item: item[1],
    )
    out: dict[str, float | None] = {name: None for name in p_values}
    if not valid:
        return out
    m = len(p_values)
    running = 1.0
    for rank in range(len(valid), 0, -1):
        name, value = valid[rank - 1]
        running = min(running, value * m / rank)
        out[name] = round(min(running, 1.0), 8)
    return out


def ic_only_diagnostic(values: pd.Series) -> dict:
    """Compact diagnostics for an IC series without quintile construction."""
    clean = pd.to_numeric(values, errors="coerce").replace(
        [np.inf, -np.inf], np.nan,
    ).dropna()
    test = hac_mean_test(clean)
    return {
        "rank_ic_n": int(len(clean)),
        "rank_ic_mean": (
            round(float(clean.mean()), 6) if len(clean) else None
        ),
        "positive_ic_week_pct": (
            round(float((clean > 0).mean()) * 100.0, 2)
            if len(clean) else None
        ),
        "rank_ic_hac_t": test["t"],
        "rank_ic_hac_p": test["p"],
    }


def label_coverage_audit(
    rows: pd.DataFrame,
    *,
    min_cross_section: int = MIN_CROSS_SECTION,
    n_hold: int = N_HOLD,
) -> dict:
    """Audit forward-label availability only where the factor is finite.

    Missing factor rows are outside the denominator.  Every finite-factor week
    must support the preregistered cross-section, all five quintiles, and Top20;
    otherwise the unavailable metrics remain missing so the formal gate rejects
    the factor instead of silently aggregating around the gap.
    """
    frame = _finite_numeric_frame(
        rows,
        ["signal_date", "factor", "forward_return"],
    )
    finite = frame[frame["factor"].notna()].copy()
    empty_result = {
        "finite_factor_rows": int(len(finite)),
        "finite_factor_weeks": int(finite["signal_date"].nunique()),
        "minimum_cross_section": int(min_cross_section),
        "top_n": int(n_hold),
        "audit_ready": False,
        "total_coverage_pct": None,
        "weekly_min_coverage_pct": None,
        "quintile_coverage_pct": {},
        "quintile_min_coverage_pct": None,
        "best_quintile_coverage_pct": None,
        "top20_coverage_pct": None,
        "missing_indicator_factor_rank_correlation_weeks": 0,
        "missing_indicator_factor_rank_correlation_mean": None,
    }
    if finite.empty:
        return empty_result

    finite["label_present"] = finite["forward_return"].notna()
    grouped = finite.groupby("signal_date", sort=True)
    group_sizes = grouped["factor"].size()
    weekly_coverage = grouped["label_present"].mean() * 100.0
    empty_result["total_coverage_pct"] = round(
        float(finite["label_present"].mean()) * 100.0,
        4,
    )
    empty_result["weekly_min_coverage_pct"] = round(
        float(weekly_coverage.min()),
        4,
    )

    finite["factor_rank"] = grouped["factor"].rank(
        method="average",
        ascending=True,
    )
    missing_correlations: list[float] = []
    for _, week in finite.groupby("signal_date", sort=True):
        missing = (~week["label_present"]).astype(float)
        if (
            len(week) < min_cross_section
            or week["factor_rank"].nunique() < 2
            or missing.nunique() < 2
        ):
            continue
        correlation = week["factor_rank"].corr(missing)
        if correlation is not None and np.isfinite(float(correlation)):
            missing_correlations.append(float(correlation))
    empty_result["missing_indicator_factor_rank_correlation_weeks"] = int(
        len(missing_correlations)
    )
    if missing_correlations:
        empty_result["missing_indicator_factor_rank_correlation_mean"] = round(
            float(np.mean(missing_correlations)),
            6,
        )

    enough_rows = bool(group_sizes.ge(max(min_cross_section, n_hold)).all())
    enough_factor_ranks = bool(grouped["factor"].nunique().ge(5).all())
    if not enough_rows or not enough_factor_ranks:
        return empty_result

    finite["rank_pct"] = grouped["factor"].rank(
        method="average",
        pct=True,
        ascending=True,
    )
    finite["quintile"] = np.ceil(finite["rank_pct"] * 5.0).clip(1, 5).astype(int)
    quintiles_per_week = finite.groupby("signal_date")["quintile"].nunique()
    if not quintiles_per_week.eq(5).all():
        return empty_result

    quintile_coverage = finite.groupby("quintile")["label_present"].mean() * 100.0
    if set(quintile_coverage.index) != {1, 2, 3, 4, 5}:
        return empty_result
    top_rank = grouped["factor"].rank(method="first", ascending=True)
    top20 = finite[top_rank.le(n_hold)]
    expected_top_rows = int(len(group_sizes) * n_hold)
    if len(top20) != expected_top_rows:
        return empty_result

    empty_result.update({
        "audit_ready": True,
        "quintile_coverage_pct": {
            str(int(key)): round(float(value), 4)
            for key, value in quintile_coverage.items()
        },
        "quintile_min_coverage_pct": round(
            float(quintile_coverage.min()),
            4,
        ),
        "best_quintile_coverage_pct": round(
            float(quintile_coverage.loc[1]),
            4,
        ),
        "top20_coverage_pct": round(
            float(top20["label_present"].mean()) * 100.0,
            4,
        ),
    })
    return empty_result


def factor_diagnostic(
    rows: pd.DataFrame,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
    *,
    weekly_stats: dict | None = None,
) -> dict:
    sample = label_slice(rows, start, end)
    stats = weekly_stats or weekly_factor_statistics(rows)
    signals = pd.DatetimeIndex(sample["signal_date"].drop_duplicates())
    ic = stats["rank_ic"].reindex(signals).dropna()
    q_frame = stats["quintiles"]
    if not q_frame.empty:
        q_frame = q_frame[q_frame["signal_date"].isin(signals)]
        q_mean = q_frame.groupby("quintile")["return"].mean()
        q_wide = q_frame.pivot(
            index="signal_date",
            columns="quintile",
            values="return",
        )
        q_spread = (
            q_wide[1] - q_wide[5]
            if 1 in q_wide.columns and 5 in q_wide.columns
            else pd.Series(dtype=float)
        ).dropna()
    else:
        q_mean = pd.Series(dtype=float)
        q_spread = pd.Series(dtype=float)
    q1 = float(q_mean.get(1, np.nan))
    q5 = float(q_mean.get(5, np.nan))
    factor_values = pd.to_numeric(
        sample["factor"], errors="coerce",
    ).replace([np.inf, -np.inf], np.nan)
    complete_factor = factor_values.notna()
    coverage_audit = label_coverage_audit(sample)
    test = hac_mean_test(ic)
    spread_test = hac_mean_test(q_spread)
    return {
        "signal_start": (
            str(pd.Timestamp(sample["signal_date"].min()).date())
            if len(sample) else None
        ),
        "signal_end": (
            str(pd.Timestamp(sample["signal_date"].max()).date())
            if len(sample) else None
        ),
        "candidate_rows": int(len(sample)),
        "coverage_pct": (
            round(float(complete_factor.mean()) * 100.0, 4)
            if len(sample) else None
        ),
        "label_coverage_pct": (
            coverage_audit["total_coverage_pct"]
        ),
        "label_coverage_audit": coverage_audit,
        "rank_ic_n": int(len(ic)),
        "rank_ic_mean": round(float(ic.mean()), 6) if len(ic) else None,
        "rank_ic_median": round(float(ic.median()), 6) if len(ic) else None,
        "rank_ic_std": round(float(ic.std(ddof=1)), 6) if len(ic) > 1 else None,
        "rank_ic_ir": (
            round(float(ic.mean() / ic.std(ddof=1)), 6)
            if len(ic) > 1 and float(ic.std(ddof=1)) > 0 else None
        ),
        "rank_ic_hac_t": test["t"],
        "rank_ic_hac_p": test["p"],
        "positive_ic_week_pct": (
            round(float((ic > 0).mean()) * 100.0, 2) if len(ic) else None
        ),
        "q1_weekly_return_pct": (
            round(q1 * 100.0, 6) if np.isfinite(q1) else None
        ),
        "q5_weekly_return_pct": (
            round(q5 * 100.0, 6) if np.isfinite(q5) else None
        ),
        "q1_minus_q5_weekly_pct": (
            round((q1 - q5) * 100.0, 6)
            if np.isfinite(q1) and np.isfinite(q5) else None
        ),
        "q1_minus_q5_n": int(len(q_spread)),
        "q1_minus_q5_hac_t": spread_test["t"],
        "q1_minus_q5_hac_p": spread_test["p"],
        "q1_minus_q5_positive_week_pct": (
            round(float((q_spread > 0).mean()) * 100.0, 2)
            if len(q_spread) else None
        ),
        "quintile_weekly_return_pct": {
            str(int(key)): round(float(value) * 100.0, 6)
            for key, value in q_mean.items()
        },
    }


def weekly_factor_statistics(rows: pd.DataFrame) -> dict:
    """Compute all expensive weekly rank operations once per factor."""
    complete = _finite_numeric_frame(
        rows,
        ["signal_date", "factor", "forward_return"],
    ).dropna()
    if complete.empty:
        quintiles = pd.DataFrame(
            columns=["signal_date", "quintile", "return"],
        )
    else:
        grouped = complete.groupby("signal_date", sort=True)
        complete["group_n"] = grouped["factor"].transform("size")
        complete = complete[complete["group_n"] >= MIN_CROSS_SECTION].copy()
        complete["rank_pct"] = complete.groupby("signal_date")["factor"].rank(
            method="average", pct=True,
        )
        complete["quintile"] = (
            np.ceil(complete["rank_pct"] * 5.0).clip(1, 5).astype(int)
        )
        quintiles = (
            complete.groupby(["signal_date", "quintile"], as_index=False)[
                "forward_return"
            ]
            .mean()
            .rename(columns={"forward_return": "return"})
        )
        quintiles["signal_date"] = pd.to_datetime(quintiles["signal_date"])
    has_baseline = "score" in rows.columns
    return {
        "rank_ic": rank_ic_series(rows),
        "incremental_ic": (
            incremental_rank_ic_series(rows)
            if has_baseline else pd.Series(dtype=float)
        ),
        "baseline_correlation": (
            factor_baseline_rank_correlation(rows)
            if has_baseline else pd.Series(dtype=float)
        ),
        "quintiles": quintiles,
    }


def _segment_series(
    values: pd.Series,
    rows: pd.DataFrame,
    start: pd.Timestamp | None,
    end: pd.Timestamp | None,
) -> pd.Series:
    sample = label_slice(rows, start, end)
    signals = pd.DatetimeIndex(sample["signal_date"].drop_duplicates())
    return values.reindex(signals).dropna()


def new_factor_gate(
    diagnostics: dict[str, dict],
    open_only: dict[str, dict],
    *,
    incremental: dict[str, dict] | None = None,
    segment_ic_min: float | None = None,
    label_coverage_min: float = 95.0,
    incremental_ic_min: float = 0.01,
) -> dict:
    d_early = diagnostics["years_2023_2024"]
    d_recent = diagnostics["from_2025"]
    d_full = diagnostics["from_2023"]
    # ``open_only`` is retained in the API and artifacts for historical
    # compatibility.  It is currently built from the same strict next-open
    # labels as ``diagnostics`` and therefore must not count as an independent
    # gate.  A future sensitivity must use genuinely different source rows.
    del open_only
    incremental = incremental or {}
    i_early = incremental.get("years_2023_2024", {})
    i_recent = incremental.get("from_2025", {})
    i_full = incremental.get("from_2023", {})

    def positive(value) -> bool:
        return value is not None and float(value) > 0.0

    def segment_pass(value) -> bool:
        if value is None:
            return False
        if segment_ic_min is None:
            return float(value) > 0.0
        return float(value) >= float(segment_ic_min)

    def at_least(value, threshold: float) -> bool:
        return (
            value is not None
            and np.isfinite(float(value))
            and float(value) >= float(threshold)
        )

    checks = {
        "ic_2023_2024_segment_gate": segment_pass(d_early["rank_ic_mean"]),
        "ic_2025_plus_segment_gate": segment_pass(d_recent["rank_ic_mean"]),
        "ic_2023_plus_at_least_002": (
            d_full["rank_ic_mean"] is not None
            and float(d_full["rank_ic_mean"]) >= 0.02
        ),
        "spread_2023_2024_positive": positive(
            d_early["q1_minus_q5_weekly_pct"],
        ),
        "spread_2025_plus_positive": positive(
            d_recent["q1_minus_q5_weekly_pct"],
        ),
        "coverage_2023_plus_at_least_70": (
            d_full["coverage_pct"] is not None
            and float(d_full["coverage_pct"]) >= 70.0
        ),
        "incremental_ic_2023_2024_positive": positive(
            i_early.get("rank_ic_mean"),
        ),
        "incremental_ic_2025_plus_positive": positive(
            i_recent.get("rank_ic_mean"),
        ),
        "incremental_ic_2023_plus_at_least_001": at_least(
            i_full.get("rank_ic_mean"), incremental_ic_min,
        ),
    }
    coverage_fields = (
        "total_coverage_pct",
        "weekly_min_coverage_pct",
        "quintile_min_coverage_pct",
        "best_quintile_coverage_pct",
        "top20_coverage_pct",
    )
    for segment, block in (
        ("2023_2024", d_early),
        ("2025_plus", d_recent),
    ):
        audit = block.get("label_coverage_audit")
        if isinstance(audit, dict):
            checks[f"label_coverage_{segment}_audit_ready"] = bool(
                audit.get("audit_ready")
            )
            for field in coverage_fields:
                checks[f"label_coverage_{segment}_{field}"] = at_least(
                    audit.get(field),
                    label_coverage_min,
                )
        else:
            checks[f"label_coverage_{segment}_audit_ready"] = False
            for field in coverage_fields:
                checks[f"label_coverage_{segment}_{field}"] = False
    return {
        "checks": checks,
        "segment_ic_min": segment_ic_min,
        "label_coverage_min": float(label_coverage_min),
        "incremental_ic_min": float(incremental_ic_min),
        "passed": all(checks.values()),
        "passed_count": int(sum(checks.values())),
        "total_count": int(len(checks)),
    }


def statistical_support_veto(result: dict, q_max: float = 0.10) -> dict:
    """Stop account research when recent evidence is not robust to the scan.

    This audit rule is deliberately one-way: it can veto a mechanically
    passing factor, but it cannot turn a failed factor into a discovery.
    """
    diagnostics = result["diagnostics"]

    def at_most(value, limit: float) -> bool:
        return (
            value is not None
            and np.isfinite(float(value))
            and float(value) <= limit
        )

    checks = {}
    for segment in ("years_2023_2024", "from_2025"):
        block = diagnostics[segment]
        checks[f"{segment}_rank_ic_fdr_q_le_{q_max:.2f}"] = at_most(
            block.get("rank_ic_fdr_q_all"),
            q_max,
        )
        checks[f"{segment}_q1_q5_hac_p_le_{q_max:.2f}"] = at_most(
            block.get("q1_minus_q5_hac_p"),
            q_max,
        )
    return {
        "kind": "POSTHOC_CONSERVATIVE_VETO",
        "q_max": q_max,
        "checks": checks,
        "passed": all(checks.values()),
        "passed_count": int(sum(checks.values())),
        "total_count": int(len(checks)),
    }


def run() -> dict:
    ensure_dirs()
    start_fingerprints = research_fingerprint_bundle()
    raw, open_wide, close_wide = aligned_wides()
    raw.columns = raw.columns.astype(str)
    open_wide.columns = open_wide.columns.astype(str)
    close_wide.columns = close_wide.columns.astype(str)
    eligible = main_strategy_eligible(raw) & observed_signal_day_mask(
        raw,
        close_wide,
    )
    windows = complete_signal_windows(close_wide.index, freq="W")
    signal_dates = rebalance_dates(close_wide.index, "W")

    print(f"[factor-library] building {len(FACTOR_META)} reproducible factor scores...")
    signals = build_factor_signals(raw, open_wide, close_wide, signal_dates)
    if set(signals) != set(FACTOR_META):
        raise ValueError(
            "Signal/catalog mismatch: "
            f"signals_only={sorted(set(signals) - set(FACTOR_META))}, "
            f"metadata_only={sorted(set(FACTOR_META) - set(signals))}"
        )

    print("[factor-library] freezing one common weekly opportunity table...")
    base_rows = build_opportunity_rows(
        raw,
        open_wide,
        close_wide,
        eligible,
        windows,
        n_hold=N_HOLD,
        buffer_mult=BUFFER,
        missing_exit_policy="drop",
    )
    results: dict[str, dict] = {}
    ic_series: dict[str, pd.Series] = {}
    for number, name in enumerate(FACTOR_META, start=1):
        print(f"[factor-library] IC {number:02d}/{len(FACTOR_META)} {name}")
        rows = attach_factor(base_rows, signals[name])
        weekly_stats = weekly_factor_statistics(rows)
        diagnostics = {
            "pre_2023": factor_diagnostic(
                rows,
                end=pd.Timestamp("2022-12-30"),
                weekly_stats=weekly_stats,
            ),
            "years_2023_2024": factor_diagnostic(
                rows,
                START_2023,
                END_2024,
                weekly_stats=weekly_stats,
            ),
            "from_2023": factor_diagnostic(
                rows, START_2023, weekly_stats=weekly_stats,
            ),
            "from_2025": factor_diagnostic(
                rows, START_2025, weekly_stats=weekly_stats,
            ),
        }
        open_only = {
            "years_2023_2024": factor_diagnostic(
                rows,
                START_2023,
                END_2024,
                weekly_stats=weekly_stats,
            ),
            "from_2025": factor_diagnostic(
                rows, START_2025, weekly_stats=weekly_stats,
            ),
        }
        result = {
            "label": FACTOR_META[name][0],
            "family": FACTOR_META[name][1],
            "prior_status": FACTOR_META[name][2],
            "diagnostics": diagnostics,
            "open_only_sensitivity": open_only,
            "incremental_ic_vs_double_low": {},
            "rank_correlation_with_double_low": {},
        }
        for segment, (segment_start, segment_end) in {
            "pre_2023": (None, pd.Timestamp("2022-12-30")),
            "years_2023_2024": (START_2023, END_2024),
            "from_2023": (START_2023, None),
            "from_2025": (START_2025, None),
        }.items():
            result["incremental_ic_vs_double_low"][segment] = ic_only_diagnostic(
                _segment_series(
                    weekly_stats["incremental_ic"],
                    rows,
                    segment_start,
                    segment_end,
                ),
            )
            correlation = _segment_series(
                weekly_stats["baseline_correlation"],
                rows,
                segment_start,
                segment_end,
            )
            result["rank_correlation_with_double_low"][segment] = {
                "weeks": int(len(correlation)),
                "mean": (
                    round(float(correlation.mean()), 6)
                    if len(correlation) else None
                ),
            }
        if name in NEW_FACTOR_NAMES:
            result["ic_gate"] = new_factor_gate(
                diagnostics,
                open_only,
                incremental=result["incremental_ic_vs_double_low"],
                segment_ic_min=(
                    0.02 if name in LIQUIDITY_RETURN_FACTOR_NAMES else None
                ),
            )
        results[name] = result
        ic_series[name] = _segment_series(
            weekly_stats["rank_ic"], rows, START_2023, None,
        )

    for segment in (
        "pre_2023",
        "years_2023_2024",
        "from_2023",
        "from_2025",
    ):
        fdr_q = benjamini_hochberg({
            name: result["diagnostics"][segment]["rank_ic_hac_p"]
            for name, result in results.items()
        })
        for name, value in fdr_q.items():
            results[name]["diagnostics"][segment]["rank_ic_fdr_q_all"] = value

    for name in NEW_FACTOR_NAMES:
        results[name]["statistical_support_veto"] = statistical_support_veto(
            results[name]
        )
        results[name]["account_stage_eligible"] = bool(
            results[name]["ic_gate"]["passed"]
            and results[name]["statistical_support_veto"]["passed"]
        )

    ic_frame = pd.DataFrame(ic_series).sort_index()
    pairwise_ic_correlation = ic_frame.corr(min_periods=30)
    end_fingerprints = research_fingerprint_bundle()
    assert_research_inputs_unchanged(start_fingerprints, end_fingerprints)
    input_manifest = start_fingerprints["input_data_manifest"]
    protocol_manifest = start_fingerprints["protocol_manifest"]
    payload = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "data_cutoff": str(pd.Timestamp(raw.index.max()).date()),
        "source_tree_sha256": start_fingerprints["source_tree_sha256"],
        "input_data_sha256": input_manifest["sha256"],
        "input_data_manifest": input_manifest,
        "protocol_sha256": protocol_manifest["sha256"],
        "protocol_manifest": protocol_manifest,
        "method": {
            "frequency": "weekly",
            "signal": "last trading-day close",
            "label": "next-open to following rebalance next-open",
            "score_direction": "lower score predicts higher return",
            "rank_ic": "Spearman correlation of -score and forward return",
            "minimum_cross_section": MIN_CROSS_SECTION,
            "candidate_pool": "main_strategy_eligible and raw double-low present",
            "missing_exit_policy": "missing; no prior-close return proxy",
            "incremental_ic": (
                "two-sided partial rank IC: correlation of factor-rank and "
                "return-rank residuals after weekly intercept + double-low-rank "
                "regressions"
            ),
            "multiple_testing": (
                "Newey-West lag-4 normal p-value plus BH FDR across "
                f"{len(FACTOR_META)} factors"
            ),
        },
        "opportunity_rows": {
            "rows": int(len(base_rows)),
            "weeks": int(base_rows["signal_date"].nunique()),
            "proxy_rows": int(base_rows["label_is_proxy"].sum()),
            "proxy_pct": round(
                float(base_rows["label_is_proxy"].mean()) * 100.0,
                4,
            ),
        },
        "factors": results,
        "mechanical_factor_passes": [
            name for name in NEW_FACTOR_NAMES
            if results[name]["ic_gate"]["passed"]
        ],
        "new_factor_passes": [
            name for name in NEW_FACTOR_NAMES
            if results[name]["account_stage_eligible"]
        ],
        "ic_pairwise_correlation_2023_plus": {
            row: {
                column: (
                    round(float(value), 6) if pd.notna(value) else None
                )
                for column, value in values.items()
            }
            for row, values in pairwise_ic_correlation.to_dict(
                orient="index",
            ).items()
        },
    }
    _write_outputs(payload)
    return payload


def _write_outputs(payload: dict) -> None:
    today = dt.date.today().isoformat()
    json_path = REPORTS_DIR / f"factor_library_ic_{today}.json"
    csv_path = REPORTS_DIR / f"factor_library_ic_{today}.csv"
    md_path = REPORTS_DIR / f"factor_library_ic_{today}.md"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    rows = []
    for name, factor in payload["factors"].items():
        for segment, values in factor["diagnostics"].items():
            rows.append({
                "factor": name,
                "label": factor["label"],
                "family": factor["family"],
                "prior_status": factor["prior_status"],
                "segment": segment,
                **{
                    key: value for key, value in values.items()
                    if key != "quintile_weekly_return_pct"
                },
            })
    pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8-sig")

    catalog_rows = []
    for name, factor in payload["factors"].items():
        early = factor["diagnostics"]["years_2023_2024"]
        recent = factor["diagnostics"]["from_2025"]
        full = factor["diagnostics"]["from_2023"]
        incremental = factor["incremental_ic_vs_double_low"]["from_2023"]
        correlation = factor["rank_correlation_with_double_low"]["from_2023"]
        gate = factor.get("ic_gate")
        veto = factor.get("statistical_support_veto")
        catalog_rows.append({
            "factor": name,
            "label": factor["label"],
            "family": factor["family"],
            "prior_status": factor["prior_status"],
            "ic_2023_2024": early["rank_ic_mean"],
            "ic_2025_plus": recent["rank_ic_mean"],
            "ic_2023_plus": full["rank_ic_mean"],
            "incremental_ic_vs_double_low_2023_plus": incremental["rank_ic_mean"],
            "rank_corr_with_double_low_2023_plus": correlation["mean"],
            "fdr_q_all_2023_plus": full.get("rank_ic_fdr_q_all"),
            "fdr_q_all_2023_2024": early.get("rank_ic_fdr_q_all"),
            "fdr_q_all_2025_plus": recent.get("rank_ic_fdr_q_all"),
            "coverage_pct_2023_plus": full["coverage_pct"],
            "q1_minus_q5_weekly_pct_2023_plus": full["q1_minus_q5_weekly_pct"],
            "q1_minus_q5_hac_p_2023_plus": full["q1_minus_q5_hac_p"],
            "new_factor_ic_gate": (
                "IC_PASS" if gate and gate["passed"]
                else "IC_FAIL" if gate else ""
            ),
            "statistical_support_veto": (
                "PASS" if veto and veto["passed"]
                else "VETO" if veto else ""
            ),
            "account_stage_eligible": (
                bool(factor.get("account_stage_eligible", False))
                if gate else ""
            ),
        })
    catalog_path = (
        REPO_ROOT / "docs" / "factor_library"
        / f"factor_catalog_{today}.csv"
    )
    pd.DataFrame(catalog_rows).to_csv(
        catalog_path, index=False, encoding="utf-8-sig",
    )

    ordered = sorted(
        payload["factors"].items(),
        key=lambda item: (
            item[1]["diagnostics"]["from_2023"]["rank_ic_mean"]
            if item[1]["diagnostics"]["from_2023"]["rank_ic_mean"] is not None
            else -999.0
        ),
        reverse=True,
    )
    lines = [
        "# 因子总档案统一 IC 结果",
        "",
        f"> 数据截止 {payload['data_cutoff']}；共 "
        f"{len(payload['factors'])} 个可复现排序因子。",
        f"> 源码指纹：`{payload['source_tree_sha256']}`。",
        "",
        "IC 为每周横截面 `Spearman(-score, 下一周收益)`；正值方向有利。",
        "",
        "| 因子 | 家族 | 2023-2024 IC | 2025+ IC | 2023+ IC | "
        "双侧partial rank IC（控制双低） | 与双低相关 | FDR q | 覆盖 | Q1-Q5 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, factor in ordered:
        early = factor["diagnostics"]["years_2023_2024"]
        recent = factor["diagnostics"]["from_2025"]
        full = factor["diagnostics"]["from_2023"]
        incremental = factor["incremental_ic_vs_double_low"]["from_2023"]
        correlation = factor["rank_correlation_with_double_low"]["from_2023"]
        lines.append(
            f"| {factor['label']} | {factor['family']} | "
            f"{_fmt(early['rank_ic_mean'])} | "
            f"{_fmt(recent['rank_ic_mean'])} | "
            f"{_fmt(full['rank_ic_mean'])} | "
            f"{_fmt(incremental['rank_ic_mean'])} | "
            f"{_fmt(correlation['mean'])} | "
            f"{_fmt(full.get('rank_ic_fdr_q_all'))} | "
            f"{_fmt(full['coverage_pct'], 2)}% | "
            f"{_fmt(full['q1_minus_q5_weekly_pct'], 4)}% |"
        )
    lines.extend([
        "",
        "## 本轮八个新候选",
        "",
        "| 因子 | 机械IC闸门 | 统计审计 | 2023-2024 IC | 2025+ IC | 2023+ IC |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ])
    for name in NEW_FACTOR_NAMES:
        factor = payload["factors"][name]
        gate = factor["ic_gate"]
        veto = factor["statistical_support_veto"]
        lines.append(
            f"| {factor['label']} | {'通过' if gate['passed'] else '失败'} | "
            f"{'通过' if veto['passed'] else '否决'} | "
            f"{_fmt(factor['diagnostics']['years_2023_2024']['rank_ic_mean'])} | "
            f"{_fmt(factor['diagnostics']['from_2025']['rank_ic_mean'])} | "
            f"{_fmt(factor['diagnostics']['from_2023']['rank_ic_mean'])} |"
        )
    lines.extend([
        "",
        f"机械IC通过：{', '.join(payload['mechanical_factor_passes']) or '无'}。",
        f"可进入账户研究：{', '.join(payload['new_factor_passes']) or '无'}。",
        "",
        "统计审计是代码复核后增加的保守否决项，只能阻止晋级，不能事后制造发现；"
        "它要求两个近期切片的 Rank IC 在全因子 BH-FDR 后均不高于 10%，"
        "且 Q1-Q5 HAC p 值均不高于 10%。",
        "",
        "口径限制：候选行要求下一交易日有开盘价，因此这是可执行机会集 IC，"
        "不是纯信号日全市场 IC；退出缺价代理另以 open-only 口径做方向敏感性检查。",
        "",
        "本页只有 IC 与分组诊断，不用它替代正式账户回测。",
    ])
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[factor-library] wrote {json_path}")
    print(f"[factor-library] wrote {csv_path}")
    print(f"[factor-library] wrote {md_path}")
    print(f"[factor-library] wrote {catalog_path}")


def _fmt(value, digits: int = 4) -> str:
    if value is None or not np.isfinite(float(value)):
        return "-"
    return f"{float(value):.{digits}f}"


if __name__ == "__main__":
    run()

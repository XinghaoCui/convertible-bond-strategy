"""Build the live strong-redemption guard from Jisilu and CNInfo evidence.

Jisilu and the market-wide CNInfo scan are independent discovery sources. A
CNInfo outage never turns a risky Jisilu status into an allowed buy.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path
from typing import Callable

import pandas as pd

from src.config import CB_UNIVERSE_DIR, DATA_DIR, ensure_dirs

REDEMPTION_DIR = DATA_DIR / "redemption"
GUARD_PATH = REDEMPTION_DIR / "redemption_guard_latest.csv"
ANNOUNCEMENT_CACHE_PATH = REDEMPTION_DIR / "official_announcements.csv"
COVERAGE_STATE_PATH = REDEMPTION_DIR / "official_announcements_coverage.json"
UNIVERSE_PATH = CB_UNIVERSE_DIR / "cb_universe_latest.csv"

RISKY_JSL_STATUSES = {"已公告强赎", "公告要强赎", "已满足强赎条件"}
OFFICIAL_BLOCKING_STATUSES = {
    "OFFICIAL_REDEEM", "OFFICIAL_MATURITY_REDEMPTION", "CONDITION_NOTICE",
}
KNOWN_OFFICIAL_STATUSES = OFFICIAL_BLOCKING_STATUSES | {"OFFICIAL_NO_REDEEM"}
NO_REDEEM_MAX_AGE_DAYS = 30
CONDITION_NOTICE_MAX_AGE_DAYS = 30
INITIAL_LOOKBACK_DAYS = 240
QUERY_OVERLAP_DAYS = 3
QUERY_VERSION = "cninfo_market_v1"
GUARD_COLUMNS = [
    "bond_code", "bond_name", "stock_code", "stock_name", "jsl_status",
    "risk_action", "official_status", "announcement_date", "announcement_title",
    "announcement_url", "last_trade_date", "verification_state", "verified_at", "reason",
]
ANNOUNCEMENT_COLUMNS = [
    "stock_code", "bond_code", "bond_name", "announcement_date", "announcement_title",
    "announcement_url", "official_status", "fetched_at", "match_state", "match_method",
    "match_detail",
]


def _text(value: object) -> str:
    if value is None or (not isinstance(value, (list, tuple, dict)) and pd.isna(value)):
        return ""
    return str(value).strip()


def clean_title(value: object) -> str:
    text = re.sub(r"<[^>]+>", "", _text(value))
    return re.sub(r"\s+", "", text)


def classify_title(title: object) -> str:
    """Classify an official announcement conservatively."""
    text = clean_title(title)
    if not text:
        return "UNKNOWN"
    if re.search(r"不提前赎回|不行使.{0,8}提前赎回|不实施.{0,8}赎回", text):
        return "OFFICIAL_NO_REDEEM"
    if re.search(r"未能按期兑付|不能按期兑付|无法按期兑付|实质性违约|违约处置|清偿安排|偿付风险", text):
        return "OFFICIAL_DEFAULT"
    if re.search(r"到期兑付暨摘牌|到期赎回|到期兑付|兑付结果|即将到期.{0,8}停止交易", text):
        return "OFFICIAL_MATURITY_REDEMPTION"
    if re.search(r"提前赎回|赎回暨摘牌|实施.{0,8}赎回|强制赎回|赎回结果", text):
        return "OFFICIAL_REDEEM"
    if re.search(r"预计.{0,8}(满足|触发).{0,12}赎回|可能.{0,8}(满足|触发).{0,12}赎回|赎回条件", text):
        return "CONDITION_NOTICE"
    if "回售" in text:
        return "OFFICIAL_PUT"
    if re.search(r"付息公告|派息公告", text):
        return "OFFICIAL_COUPON"
    return "UNKNOWN"


def announcement_id_from_url(value: object) -> str:
    """Extract CNInfo's stable announcement id from a detail or attachment URL."""
    text = _text(value)
    match = re.search(r"(?:announcementId=|/)(\d{7,})(?:\.PDF|[&#?]|$)", text, re.I)
    return match.group(1) if match else ""


def _normalise_code(value: object) -> str:
    text = _text(value)
    match = re.fullmatch(r"(\d{1,6})(?:\.0+)?", text)
    return match.group(1).zfill(6) if match else ""


def _first_value(row: pd.Series, names: tuple[str, ...]) -> object:
    for name in names:
        if name in row.index and _text(row.get(name)):
            return row.get(name)
    return ""


def _normalise_market_official(raw: pd.DataFrame | None, universe: pd.DataFrame,
                               fetched_at: str) -> pd.DataFrame:
    """Match one CNInfo market response to the current convertible-bond universe."""
    if raw is None:
        return pd.DataFrame(columns=ANNOUNCEMENT_COLUMNS)
    if not isinstance(raw, pd.DataFrame):
        raise TypeError("巨潮全市场查询未返回 DataFrame")
    if raw.empty:
        return pd.DataFrame(columns=ANNOUNCEMENT_COLUMNS)

    title_columns = ("公告标题", "announcement_title", "title")
    date_columns = ("公告时间", "announcement_date", "announcementTime")
    url_columns = ("公告链接", "announcement_url", "adjunctUrl")
    issuer_code_columns = ("代码", "证券代码", "公司代码", "stock_code", "secCode")
    issuer_name_columns = ("简称", "证券简称", "公司简称", "stock_name", "secName")
    if not any(col in raw.columns for col in title_columns):
        raise ValueError("巨潮全市场公告缺少公告标题字段")
    if not any(col in raw.columns for col in date_columns):
        raise ValueError("巨潮全市场公告缺少公告时间字段")

    market = universe.copy()
    market["_bond_code"] = (market["bond_code"].map(_normalise_code)
                            if "bond_code" in market else "")
    market["_stock_code"] = (market["stock_code"].map(_normalise_code)
                             if "stock_code" in market else "")
    market["_bond_name"] = (market["bond_name"].map(clean_title)
                            if "bond_name" in market else "")
    market["_stock_name"] = (market["stock_name"].map(clean_title)
                             if "stock_name" in market else "")
    market = market[market["_bond_code"].ne("")].drop_duplicates("_bond_code", keep="last")
    bond_codes = set(market["_bond_code"])
    records: list[dict] = []

    for _, raw_row in raw.iterrows():
        title = clean_title(_first_value(raw_row, title_columns))
        status = classify_title(title)
        if status == "UNKNOWN":
            continue
        announcement_day = pd.to_datetime(
            _first_value(raw_row, date_columns), errors="coerce"
        )
        if pd.isna(announcement_day):
            continue
        url = _text(_first_value(raw_row, url_columns))
        source_code = _normalise_code(_first_value(raw_row, issuer_code_columns))
        source_name = clean_title(_first_value(raw_row, issuer_name_columns))

        title_codes = set(re.findall(r"(?<!\d)\d{6}(?!\d)", title))
        if source_code in bond_codes:
            title_codes.add(source_code)
        code_matches = set(market.loc[market["_bond_code"].isin(title_codes), "_bond_code"])
        name_mask = market["_bond_name"].map(
            lambda name: bool(name) and (name in title or name == source_name)
        )
        name_matches = set(market.loc[name_mask, "_bond_code"])

        if code_matches and name_matches:
            overlap = code_matches & name_matches
            explicit = overlap if overlap else code_matches | name_matches
            explicit_method = "BOND_CODE_NAME" if overlap else "BOND_ID_CONFLICT"
        else:
            explicit = code_matches | name_matches
            explicit_method = "BOND_CODE" if code_matches else "BOND_NAME"

        if explicit:
            candidates = sorted(explicit)
            match_method = explicit_method
        else:
            by_issuer_code = set(market.loc[
                market["_stock_code"].eq(source_code) & market["_stock_code"].ne(""),
                "_bond_code",
            ])
            by_issuer_name = set(market.loc[
                market["_stock_name"].eq(source_name) & market["_stock_name"].ne(""),
                "_bond_code",
            ])
            if by_issuer_code and by_issuer_name and by_issuer_code != by_issuer_name:
                candidates = sorted(by_issuer_code | by_issuer_name)
                match_method = "ISSUER_ID_CONFLICT"
            else:
                candidates = sorted(by_issuer_code or by_issuer_name)
                match_method = "UNIQUE_ISSUER" if len(candidates) == 1 else "ISSUER_AMBIGUOUS"

        match_state = ("MATCHED" if len(candidates) == 1
                       else "AMBIGUOUS" if candidates else "UNMATCHED")
        detail = (f"候选转债:{','.join(candidates)}" if len(candidates) > 1
                  else "无法由转债代码、名称或唯一发行人匹配" if not candidates else "")
        output_codes = candidates or [""]
        for code in output_codes:
            matched = market.loc[market["_bond_code"].eq(code)]
            item = matched.iloc[0] if not matched.empty else pd.Series(dtype=object)
            records.append({
                "stock_code": _normalise_code(item.get("stock_code", source_code)) or source_code,
                "bond_code": code,
                "bond_name": _text(item.get("bond_name", "")),
                "announcement_date": announcement_day.date().isoformat(),
                "announcement_title": title,
                "announcement_url": url,
                "official_status": status,
                "fetched_at": fetched_at,
                "match_state": match_state,
                "match_method": match_method if candidates else "NONE",
                "match_detail": detail,
            })
    return pd.DataFrame(records, columns=ANNOUNCEMENT_COLUMNS)


def _normalise_official(raw: pd.DataFrame, row: pd.Series, fetched_at: str) -> pd.DataFrame:
    """Compatibility adapter for callers that still normalise one universe row."""
    return _normalise_market_official(raw, pd.DataFrame([row]), fetched_at)


def _default_fetcher(_symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    import akshare as ak

    return ak.stock_zh_a_disclosure_report_cninfo(
        symbol="", market="沪深京", keyword="", category="可转债",
        start_date=start_date, end_date=end_date,
    )


def _read_cache(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=ANNOUNCEMENT_COLUMNS)
    try:
        out = pd.read_csv(path, dtype={"stock_code": str, "bond_code": str}).reindex(
            columns=ANNOUNCEMENT_COLUMNS
        ).fillna("")
        legacy = out["match_state"].eq("") & out["bond_code"].ne("")
        out.loc[legacy, "match_state"] = "MATCHED"
        out.loc[legacy, "match_method"] = "LEGACY_CACHE"
        return out
    except (OSError, pd.errors.ParserError):
        return pd.DataFrame(columns=ANNOUNCEMENT_COLUMNS)


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        frame.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _read_coverage(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _coverage_window(today: dt.date, state: dict) -> tuple[dt.date, dt.date]:
    """Return query start and the beginning of contiguous successful coverage."""
    fallback = today - dt.timedelta(days=INITIAL_LOOKBACK_DAYS)
    if state.get("complete") is not True or state.get("query_version") != QUERY_VERSION:
        return fallback, fallback
    try:
        covered_through = dt.date.fromisoformat(str(state["covered_through"]))
        coverage_start = dt.date.fromisoformat(str(state["coverage_start"]))
    except (KeyError, TypeError, ValueError):
        return fallback, fallback
    if coverage_start > covered_through or covered_through > today:
        return fallback, fallback
    return covered_through - dt.timedelta(days=QUERY_OVERLAP_DAYS), coverage_start


def build_guard(universe: pd.DataFrame, official: pd.DataFrame,
                fetch_errors: set[str] | None = None, verified_at: str | None = None,
                as_of: pd.Timestamp | dt.date | None = None) -> pd.DataFrame:
    """Create executable risk actions from current status plus official evidence."""
    fetch_errors = {_normalise_code(code) for code in (fetch_errors or set())}
    verified_at = verified_at or dt.datetime.now().isoformat(timespec="seconds")
    as_of = pd.Timestamp(as_of or dt.date.today()).normalize()
    evidence_frame = (official.copy() if isinstance(official, pd.DataFrame)
                      else pd.DataFrame(columns=ANNOUNCEMENT_COLUMNS))
    for column in ANNOUNCEMENT_COLUMNS:
        if column not in evidence_frame:
            evidence_frame[column] = ""
    evidence_frame = evidence_frame.fillna("")
    evidence_frame["bond_code"] = evidence_frame["bond_code"].map(_normalise_code)
    evidence_frame["match_state"] = evidence_frame["match_state"].astype(str)
    legacy = evidence_frame["match_state"].eq("") & evidence_frame["bond_code"].ne("")
    evidence_frame.loc[legacy, "match_state"] = "MATCHED"

    rows: list[dict] = []
    for _, item in universe.iterrows():
        status = _text(item.get("redeem_status", ""))
        jsl_risky = status in RISKY_JSL_STATUSES
        code = _normalise_code(item.get("bond_code", ""))
        evidence = evidence_frame[evidence_frame["bond_code"].eq(code)].copy()
        if not evidence.empty:
            recognised = evidence[evidence["official_status"].isin(KNOWN_OFFICIAL_STATUSES)]
            if not recognised.empty:
                evidence = recognised
            evidence["announcement_date"] = pd.to_datetime(evidence["announcement_date"], errors="coerce")
            evidence["_blocking_priority"] = evidence["official_status"].isin(
                OFFICIAL_BLOCKING_STATUSES
            ).astype(int)
            evidence = evidence.sort_values(
                ["announcement_date", "_blocking_priority"], ascending=[False, False]
            )
            latest = evidence.iloc[0]
            official_status = str(latest.get("official_status", "UNKNOWN"))
            if code in fetch_errors:
                state = "CACHED"
            elif str(latest.get("match_state", "")) == "AMBIGUOUS":
                state = "AMBIGUOUS"
            else:
                state = "OFFICIAL"
        else:
            latest = pd.Series(dtype=object)
            official_status = "UNKNOWN"
            state = "UNVERIFIED"

        announcement_day = pd.to_datetime(latest.get("announcement_date"), errors="coerce")
        announcement_age = ((as_of - announcement_day.normalize()).days
                            if pd.notna(announcement_day) else None)
        condition_is_current = (
            official_status == "CONDITION_NOTICE"
            and announcement_age is not None
            and 0 <= announcement_age <= CONDITION_NOTICE_MAX_AGE_DAYS
        )
        official_blocking = (
            official_status in (OFFICIAL_BLOCKING_STATUSES - {"CONDITION_NOTICE"})
            or condition_is_current
        )
        if not jsl_risky and not official_blocking:
            continue
        action = "EXIT_BLOCK_BUY"
        if jsl_risky:
            reason = f"集思录当前状态为“{status}”，禁止新买并退出持仓"
        else:
            reason = "巨潮全市场公告独立命中强赎风险，禁止新买并退出持仓"
        no_redeem_age = announcement_age
        no_redeem_is_current = (
            state == "OFFICIAL"
            and no_redeem_age is not None
            and 0 <= no_redeem_age <= NO_REDEEM_MAX_AGE_DAYS
        )
        if (status == "已满足强赎条件"
                and official_status == "OFFICIAL_NO_REDEEM"
                and no_redeem_is_current):
            action = "ALLOW_OFFICIAL_NO_REDEEM"
            reason = "虽已满足强赎条件，但最新巨潮公告明确不提前赎回，当前不触发退出"
        if official_status == "OFFICIAL_REDEEM":
            reason += "；巨潮已找到正式赎回公告"
        elif official_status == "OFFICIAL_MATURITY_REDEMPTION":
            reason += "；巨潮显示到期兑付暨摘牌"
        elif official_status == "CONDITION_NOTICE":
            reason += "；巨潮已发布赎回条件提示公告"
        elif state == "UNVERIFIED":
            reason += "；巨潮暂未核验成功，按预警从严处理"
        if state == "AMBIGUOUS":
            detail = _text(latest.get("match_detail", ""))
            reason += f"；公告匹配存在歧义，按保守口径阻断{f'（{detail}）' if detail else ''}"
        elif official_status == "OFFICIAL_NO_REDEEM" and state == "CACHED":
            reason += "；本轮巨潮查询失败，旧的不赎回缓存不得解除禁买"
        elif official_status == "OFFICIAL_NO_REDEEM" and not no_redeem_is_current:
            reason += f"；不赎回公告已超过{NO_REDEEM_MAX_AGE_DAYS}天保守有效期，需重新核验"
        rows.append({
            "bond_code": code,
            "bond_name": item.get("bond_name", ""),
            "stock_code": _normalise_code(item.get("stock_code", "")),
            "stock_name": item.get("stock_name", ""),
            "jsl_status": status,
            "risk_action": action,
            "official_status": official_status,
            "announcement_date": latest.get("announcement_date", ""),
            "announcement_title": latest.get("announcement_title", ""),
            "announcement_url": latest.get("announcement_url", ""),
            "last_trade_date": item.get("last_trade_date", ""),
            "verification_state": state,
            "verified_at": verified_at,
            "reason": reason,
        })
    return pd.DataFrame(rows, columns=GUARD_COLUMNS)


def run(universe_path: Path = UNIVERSE_PATH, guard_path: Path = GUARD_PATH,
        cache_path: Path = ANNOUNCEMENT_CACHE_PATH,
        fetcher: Callable[[str, str, str], pd.DataFrame] | None = None,
        today: dt.date | None = None,
        market_fetcher: Callable[[str, str], pd.DataFrame] | None = None,
        coverage_path: Path | None = None) -> pd.DataFrame:
    ensure_dirs()
    universe_path = Path(universe_path)
    guard_path = Path(guard_path)
    cache_path = Path(cache_path)
    coverage_path = (Path(coverage_path) if coverage_path is not None
                     else cache_path.with_name(COVERAGE_STATE_PATH.name))
    if not universe_path.exists():
        raise FileNotFoundError(f"缺少当前可转债全域快照：{universe_path}")
    universe = pd.read_csv(universe_path, dtype={"bond_code": str, "stock_code": str})
    for col in ("bond_code", "stock_code", "redeem_status"):
        if col not in universe:
            raise ValueError(f"可转债快照缺少强赎守门必需字段：{col}")

    today = today or dt.date.today()
    coverage = _read_coverage(coverage_path)
    query_start, continuous_start = _coverage_window(today, coverage)
    continuous_start = min(continuous_start, query_start)
    start = query_start.strftime("%Y%m%d")
    end = today.strftime("%Y%m%d")
    fetched_at = dt.datetime.now().isoformat(timespec="seconds")
    if fetcher is not None and market_fetcher is not None:
        raise ValueError("fetcher 与 market_fetcher 只能注入一个")
    if market_fetcher is not None:
        raw = market_fetcher(start, end)
    else:
        # The legacy three-argument injection point stays available, but now receives
        # symbol="" exactly once instead of being fanned out by bond.
        raw = (fetcher or _default_fetcher)("", start, end)
    row_count = 0 if raw is None else len(raw)
    fresh = _normalise_market_official(raw, universe, fetched_at)
    cache = _read_cache(cache_path)
    combined = pd.concat([cache, fresh], ignore_index=True) if not fresh.empty else cache.copy()
    if not combined.empty:
        combined = combined.reindex(columns=ANNOUNCEMENT_COLUMNS).fillna("")
        combined["bond_code"] = combined["bond_code"].map(_normalise_code)
        combined["stock_code"] = combined["stock_code"].map(_normalise_code)
        # CNInfo sometimes returns the same announcement twice with only a
        # differently formatted announcementTime query parameter.  The stable
        # announcementId is the real document identity; use it when available so
        # duplicated metadata cannot inflate evidence counts or parser work.
        ids = combined["announcement_url"].map(announcement_id_from_url)
        fallback = (
            combined["stock_code"].astype(str) + "|"
            + combined["bond_code"].astype(str) + "|"
            + combined["announcement_date"].astype(str) + "|"
            + combined["announcement_title"].astype(str)
        )
        combined["_announcement_key"] = ids.where(ids.ne(""), fallback)
        combined = combined.drop_duplicates(
            subset=["bond_code", "_announcement_key"],
            keep="last",
        ).drop(columns="_announcement_key").sort_values(
            ["bond_code", "announcement_date"], ascending=[True, False]
        )
    guard = build_guard(universe, combined, verified_at=fetched_at, as_of=today)
    next_coverage = {
        "coverage_start": continuous_start.isoformat(),
        "covered_through": today.isoformat(),
        "checked_at": fetched_at,
        "query_version": QUERY_VERSION,
        "complete": True,
        "row_count": int(row_count),
    }

    # Coverage is the commit marker: never advance it until both CSV artifacts
    # have been replaced successfully.
    _atomic_csv(combined.reindex(columns=ANNOUNCEMENT_COLUMNS), cache_path)
    _atomic_csv(guard, guard_path)
    _atomic_json(next_coverage, coverage_path)
    print(f"[redemption] 风险券 {len(guard)} 只，官方核验 "
          f"{int(guard['verification_state'].eq('OFFICIAL').sum()) if len(guard) else 0} 只：{guard_path}")
    return guard


def main() -> None:
    parser = argparse.ArgumentParser(description="强赎风险发现、巨潮官方核验与执行守门缓存")
    parser.parse_args()
    run()


if __name__ == "__main__":
    main()

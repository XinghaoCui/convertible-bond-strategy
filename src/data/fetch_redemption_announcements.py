"""Build the live strong-redemption guard from Jisilu and CNInfo evidence.

Jisilu is the discovery source. CNInfo is the official evidence source. A CNInfo
outage never turns a risky Jisilu status into an allowed buy.
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
from pathlib import Path
from typing import Callable

import pandas as pd

from src.config import CB_UNIVERSE_DIR, DATA_DIR, ensure_dirs

REDEMPTION_DIR = DATA_DIR / "redemption"
GUARD_PATH = REDEMPTION_DIR / "redemption_guard_latest.csv"
ANNOUNCEMENT_CACHE_PATH = REDEMPTION_DIR / "official_announcements.csv"
UNIVERSE_PATH = CB_UNIVERSE_DIR / "cb_universe_latest.csv"

RISKY_JSL_STATUSES = {"已公告强赎", "公告要强赎", "已满足强赎条件"}
GUARD_COLUMNS = [
    "bond_code", "bond_name", "stock_code", "stock_name", "jsl_status",
    "risk_action", "official_status", "announcement_date", "announcement_title",
    "announcement_url", "last_trade_date", "verification_state", "verified_at", "reason",
]
ANNOUNCEMENT_COLUMNS = [
    "stock_code", "bond_code", "bond_name", "announcement_date", "announcement_title",
    "announcement_url", "official_status", "fetched_at",
]


def clean_title(value: object) -> str:
    text = re.sub(r"<[^>]+>", "", str(value or ""))
    return re.sub(r"\s+", "", text)


def classify_title(title: object) -> str:
    """Classify an official announcement conservatively."""
    text = clean_title(title)
    if not text:
        return "UNKNOWN"
    if re.search(r"不提前赎回|不行使.{0,8}提前赎回|不实施.{0,8}赎回", text):
        return "OFFICIAL_NO_REDEEM"
    if re.search(r"到期兑付暨摘牌|到期赎回|到期兑付|即将到期.{0,8}停止交易", text):
        return "OFFICIAL_MATURITY_REDEMPTION"
    if re.search(r"提前赎回|赎回暨摘牌|实施.{0,8}赎回|强制赎回", text):
        return "OFFICIAL_REDEEM"
    if re.search(r"预计.{0,8}(满足|触发).{0,12}赎回|可能.{0,8}(满足|触发).{0,12}赎回|赎回条件", text):
        return "CONDITION_NOTICE"
    return "UNKNOWN"


def _normalise_official(raw: pd.DataFrame, row: pd.Series, fetched_at: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame(columns=ANNOUNCEMENT_COLUMNS)
    rename = {"公告标题": "announcement_title", "公告时间": "announcement_date",
              "公告链接": "announcement_url"}
    out = raw.rename(columns=rename).copy()
    for col in rename.values():
        if col not in out:
            out[col] = ""
    out["announcement_title"] = out["announcement_title"].map(clean_title)
    bond_name = str(row.get("bond_name", "") or "").strip()
    bond_code = str(row.get("bond_code", "") or "").zfill(6)
    if bond_name:
        matched = out["announcement_title"].str.contains(re.escape(bond_name), na=False)
        if matched.any():
            out = out[matched]
        else:
            return pd.DataFrame(columns=ANNOUNCEMENT_COLUMNS)
    out["stock_code"] = str(row.get("stock_code", "") or "").zfill(6)
    out["bond_code"] = bond_code
    out["bond_name"] = bond_name
    out["official_status"] = out["announcement_title"].map(classify_title)
    out = out[out["official_status"].ne("UNKNOWN")]
    out["fetched_at"] = fetched_at
    out["announcement_date"] = pd.to_datetime(out["announcement_date"], errors="coerce")
    out = out.dropna(subset=["announcement_date"]).sort_values("announcement_date", ascending=False)
    out["announcement_date"] = out["announcement_date"].dt.date.astype(str)
    return out.reindex(columns=ANNOUNCEMENT_COLUMNS)


def _default_fetcher(stock_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    import akshare as ak

    frames = []
    # Narrow search is fast and precise. Broad category search catches maturity
    # redemption notices whose title says "到期兑付" rather than "赎回".
    for keyword in ("赎回", ""):
        try:
            frame = ak.stock_zh_a_disclosure_report_cninfo(
                symbol=stock_code, market="沪深京", keyword=keyword, category="可转债",
                start_date=start_date, end_date=end_date,
            )
            if frame is not None and not frame.empty:
                frames.append(frame)
        except KeyError:
            # AKShare currently raises when CNInfo legitimately returns zero rows.
            continue
    return pd.concat(frames, ignore_index=True).drop_duplicates() if frames else pd.DataFrame()


def _read_cache(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=ANNOUNCEMENT_COLUMNS)
    try:
        return pd.read_csv(path, dtype={"stock_code": str, "bond_code": str}).reindex(
            columns=ANNOUNCEMENT_COLUMNS
        )
    except (OSError, pd.errors.ParserError):
        return pd.DataFrame(columns=ANNOUNCEMENT_COLUMNS)


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


def build_guard(universe: pd.DataFrame, official: pd.DataFrame,
                fetch_errors: set[str] | None = None, verified_at: str | None = None) -> pd.DataFrame:
    """Create executable risk actions from current status plus official evidence."""
    fetch_errors = fetch_errors or set()
    verified_at = verified_at or dt.datetime.now().isoformat(timespec="seconds")
    rows: list[dict] = []
    for _, item in universe.iterrows():
        status = str(item.get("redeem_status", "") or "").strip()
        if status not in RISKY_JSL_STATUSES:
            continue
        code = str(item.get("bond_code", "") or "").zfill(6)
        evidence = official[official["bond_code"].astype(str).str.zfill(6).eq(code)].copy()
        if not evidence.empty:
            recognised = evidence[evidence["official_status"].ne("UNKNOWN")]
            if not recognised.empty:
                evidence = recognised
            evidence["announcement_date"] = pd.to_datetime(evidence["announcement_date"], errors="coerce")
            evidence = evidence.sort_values("announcement_date", ascending=False)
            latest = evidence.iloc[0]
            official_status = str(latest.get("official_status", "UNKNOWN"))
            state = "CACHED" if code in fetch_errors else "OFFICIAL"
        else:
            latest = pd.Series(dtype=object)
            official_status = "UNKNOWN"
            state = "UNVERIFIED"
        action = "EXIT_BLOCK_BUY"
        reason = f"集思录当前状态为“{status}”，禁止新买并退出持仓"
        if status == "已满足强赎条件" and official_status == "OFFICIAL_NO_REDEEM":
            action = "ALLOW_OFFICIAL_NO_REDEEM"
            reason = "虽已满足强赎条件，但最新巨潮公告明确不提前赎回，当前不触发退出"
        if official_status == "OFFICIAL_REDEEM":
            reason += "；巨潮已找到正式赎回公告"
        elif official_status == "OFFICIAL_MATURITY_REDEMPTION":
            reason += "；巨潮显示到期兑付暨摘牌"
        elif state == "UNVERIFIED":
            reason += "；巨潮暂未核验成功，按预警从严处理"
        rows.append({
            "bond_code": code,
            "bond_name": item.get("bond_name", ""),
            "stock_code": str(item.get("stock_code", "") or "").zfill(6),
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
        today: dt.date | None = None) -> pd.DataFrame:
    ensure_dirs()
    if not universe_path.exists():
        raise FileNotFoundError(f"缺少当前可转债全域快照：{universe_path}")
    universe = pd.read_csv(universe_path, dtype={"bond_code": str, "stock_code": str})
    for col in ("bond_code", "stock_code", "redeem_status"):
        if col not in universe:
            raise ValueError(f"可转债快照缺少强赎守门必需字段：{col}")

    today = today or dt.date.today()
    start = (today - dt.timedelta(days=240)).strftime("%Y%m%d")
    end = today.strftime("%Y%m%d")
    fetched_at = dt.datetime.now().isoformat(timespec="seconds")
    fetcher = fetcher or _default_fetcher
    cache = _read_cache(cache_path)
    fresh: list[pd.DataFrame] = []
    errors: set[str] = set()
    risky = universe[universe["redeem_status"].fillna("").astype(str).str.strip().isin(RISKY_JSL_STATUSES)]
    for _, row in risky.iterrows():
        code = str(row["bond_code"]).zfill(6)
        stock_code = str(row["stock_code"]).zfill(6)
        try:
            fresh.append(_normalise_official(fetcher(stock_code, start, end), row, fetched_at))
        except Exception as exc:  # network failure must not disable the guard
            errors.add(code)
            print(f"[redemption] 巨潮核验失败 {code} {row.get('bond_name', '')}: {exc!r}")

    combined = pd.concat([cache, *fresh], ignore_index=True) if fresh else cache.copy()
    if not combined.empty:
        combined = combined.drop_duplicates(
            subset=["bond_code", "announcement_date", "announcement_title"], keep="last"
        ).sort_values(["bond_code", "announcement_date"], ascending=[True, False])
    _atomic_csv(combined.reindex(columns=ANNOUNCEMENT_COLUMNS), cache_path)
    guard = build_guard(universe, combined, errors, fetched_at)
    _atomic_csv(guard, guard_path)
    print(f"[redemption] 风险券 {len(guard)} 只，官方核验 "
          f"{int(guard['verification_state'].eq('OFFICIAL').sum()) if len(guard) else 0} 只：{guard_path}")
    return guard


def main() -> None:
    parser = argparse.ArgumentParser(description="强赎风险发现、巨潮官方核验与执行守门缓存")
    parser.parse_args()
    run()


if __name__ == "__main__":
    main()

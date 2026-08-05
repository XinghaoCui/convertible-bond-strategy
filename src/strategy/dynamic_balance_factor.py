"""Point-in-time data layer for the preregistered dynamic balance factor.

This module deliberately stops before portfolio construction and return
calculation.  It selects the balance observation that was knowable at each
signal date, computes the fixed 20-trading-day shock, and carries explicit
execution/label usability flags supplied by downstream research code.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

BALANCE_SHOCK_WINDOW = 20
MARKET_CLOSE_TIME = pd.Timestamp("2000-01-01 15:00:00").time()
MARKET_OPEN_TIME = pd.Timestamp("2000-01-01 09:30:00").time()

EVENT_REQUIRED_COLUMNS = {
    "bond_code",
    "effective_date",
    "first_public_at",
    "source_announcement_id",
    "revision_version",
}

TERMINAL_CASH_STATUSES = {
    "NOT_ASSESSED",
    "NOT_TERMINAL",
    "CONFIRMED_EXTERNAL",
    "UNCONFIRMED",
}

OUTPUT_COLUMNS = [
    "bond_code",
    "signal_date",
    "anchor_date",
    "balance_shock_20",
    "current_balance_yuan",
    "lag_balance_yuan",
    "current_effective_date",
    "lag_effective_date",
    "current_first_public_at",
    "lag_first_public_at",
    "current_available_from",
    "lag_available_from",
    "current_source_announcement_id",
    "lag_source_announcement_id",
    "current_revision_version",
    "lag_revision_version",
    "current_publication_session",
    "lag_publication_session",
    "pit_available",
    "factor_eligible",
    "quarantined",
    "quarantine_reason",
    "factor_exclusion_reason",
    "next_day_tradable",
    "execution_usable",
    "execution_exclusion_reason",
    "return_label_available",
    "label_usable",
    "label_exclusion_reason",
    "terminal_cash_status",
]


def prepare_balance_events(
    balance_events: pd.DataFrame,
    trading_calendar: Iterable[Any],
    *,
    quarantine_mask: pd.Series | pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Validate balance events and derive their conservative availability date.

    Every announcement becomes usable on the first explicit trading-calendar
    date strictly after its publication date.  This rule applies equally to
    pre-open, intraday, after-close, weekend, and date-only announcements.

    ``quarantine_mask`` may be:

    - a boolean Series aligned to ``balance_events.index``; or
    - a keyed DataFrame with ``source_announcement_id``, ``quarantined`` and
      optional ``revision_version``/``quarantine_reason`` columns.

    Quarantined events remain in the version history.  If one is the selected
    point-in-time observation, the factor sample fails closed instead of
    silently falling back to an older balance.
    """
    calendar = _normalize_calendar(trading_calendar)
    missing = sorted(EVENT_REQUIRED_COLUMNS.difference(balance_events.columns))
    if missing:
        raise ValueError(f"balance events missing required columns: {missing}")

    balance_column = _balance_column(balance_events)
    events = balance_events.copy()
    events["_input_order"] = np.arange(len(events), dtype=np.int64)
    events["bond_code"] = _normalize_bond_codes(events["bond_code"])
    events["effective_date"] = _parse_datetime_series(
        events["effective_date"],
        "effective_date",
    ).dt.normalize()
    events["first_public_at"] = _parse_datetime_series(
        events["first_public_at"],
        "first_public_at",
    )
    events["outstanding_balance_yuan"] = pd.to_numeric(
        events[balance_column],
        errors="coerce",
    )
    events["source_announcement_id"] = (
        events["source_announcement_id"].astype("string").str.strip()
    )
    events["revision_version"] = (
        events["revision_version"].astype("string").str.strip()
    )

    invalid_balance = (
        events["outstanding_balance_yuan"].isna()
        | ~np.isfinite(events["outstanding_balance_yuan"])
        | events["outstanding_balance_yuan"].le(0)
    )
    if invalid_balance.any():
        bad = events.index[invalid_balance].tolist()[:5]
        raise ValueError(
            "outstanding balance must be finite and positive; "
            f"invalid rows: {bad}"
        )
    if events["bond_code"].eq("").any():
        raise ValueError("bond_code must not be blank")
    if events["source_announcement_id"].isna().any() or (
        events["source_announcement_id"].eq("").any()
    ):
        raise ValueError("source_announcement_id must not be blank")
    if events["revision_version"].isna().any() or (
        events["revision_version"].eq("").any()
    ):
        raise ValueError("revision_version must not be blank")

    public_dates = events["first_public_at"].dt.normalize()
    future_effective = events["effective_date"].gt(public_dates)
    if future_effective.any():
        bad = events.index[future_effective].tolist()[:5]
        raise ValueError(
            "effective_date cannot be later than first_public_at; "
            f"invalid rows: {bad}"
        )

    events["publication_session"] = [
        _publication_session(
            timestamp=timestamp,
            is_trading_day=(timestamp.normalize() in calendar),
            time_precision=(
                events.at[index, "time_precision"]
                if "time_precision" in events.columns
                else None
            ),
        )
        for index, timestamp in events["first_public_at"].items()
    ]
    events["available_from"] = [
        _next_trading_day(calendar, timestamp.normalize())
        for timestamp in events["first_public_at"]
    ]
    events["_event_quarantined"] = False
    events["_event_quarantine_reason"] = ""
    if quarantine_mask is None and "quarantined" in events.columns:
        embedded_columns = [
            "bond_code",
            "source_announcement_id",
            "effective_date",
            "revision_version",
            "quarantined",
        ]
        if "quarantine_reason" in events.columns:
            embedded_columns.append("quarantine_reason")
        quarantine_mask = events[embedded_columns].copy()
    events = _apply_event_quarantine(events, quarantine_mask)

    events["_revision_sort"] = events["revision_version"].map(
        _revision_sort_key
    )
    events = events.sort_values(
        [
            "bond_code",
            "available_from",
            "first_public_at",
            "effective_date",
            "_revision_sort",
            "source_announcement_id",
            "_input_order",
        ],
        kind="mergesort",
        na_position="last",
    ).reset_index(drop=True)
    return events


def build_balance_shock_20(
    balance_events: pd.DataFrame,
    trading_calendar: Iterable[Any],
    *,
    signal_dates: Iterable[Any] | None = None,
    quarantine_mask: pd.Series | pd.DataFrame | None = None,
    sample_quarantine: pd.DataFrame | None = None,
    usability_context: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute the fixed preregistered point-in-time balance shock.

    Formula:

    ``log(latest_known_balance_at_t / latest_known_balance_at_t_minus_20)``

    The 20-day anchor is positional in the supplied trading calendar.  A later
    disclosure about an older effective period cannot replace a newer effective
    period already known at the query date.  A later revision of the same
    effective period does become the selected version once it is available.

    ``sample_quarantine`` is a long DataFrame keyed by ``bond_code`` and
    ``signal_date`` with a boolean ``quarantined`` column and optional
    ``quarantine_reason``.  ``usability_context`` is also keyed by those fields
    and may provide ``next_day_tradable``, ``execution_reason``,
    ``return_label_available``, ``return_label_reason``, and
    ``terminal_cash_status``.  These fields never alter point-in-time balance
    selection or fabricate a return/terminal value.
    """
    calendar = _normalize_calendar(trading_calendar)
    signals = _normalize_signal_dates(signal_dates, calendar)
    events = prepare_balance_events(
        balance_events,
        calendar,
        quarantine_mask=quarantine_mask,
    )
    bonds = sorted(events["bond_code"].dropna().unique().tolist())
    if not bonds or not signals:
        return _empty_output()

    calendar_positions = {date: index for index, date in enumerate(calendar)}
    anchors: dict[pd.Timestamp, pd.Timestamp | None] = {}
    for signal_date in signals:
        position = calendar_positions[signal_date]
        anchors[signal_date] = (
            calendar[position - BALANCE_SHOCK_WINDOW]
            if position >= BALANCE_SHOCK_WINDOW
            else None
        )
    query_dates = sorted(
        set(signals).union(
            anchor for anchor in anchors.values() if anchor is not None
        )
    )
    snapshots = _point_in_time_snapshots(events, query_dates)
    sample_quarantine_lookup = _sample_quarantine_lookup(sample_quarantine)
    usability_lookup = _usability_lookup(usability_context)

    rows: list[dict[str, Any]] = []
    for signal_date in signals:
        anchor_date = anchors[signal_date]
        for bond_code in bonds:
            current = snapshots.get((bond_code, signal_date))
            lag = (
                snapshots.get((bond_code, anchor_date))
                if anchor_date is not None
                else None
            )
            row = _base_output_row(
                bond_code=bond_code,
                signal_date=signal_date,
                anchor_date=anchor_date,
                current=current,
                lag=lag,
            )
            _apply_factor_eligibility(
                row,
                current=current,
                lag=lag,
                anchor_date=anchor_date,
                sample_quarantine=sample_quarantine_lookup.get(
                    (bond_code, signal_date)
                ),
            )
            _apply_usability(
                row,
                usability_lookup.get((bond_code, signal_date)),
            )
            rows.append(row)

    output = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    output["next_day_tradable"] = output["next_day_tradable"].astype(
        "boolean"
    )
    output["execution_usable"] = output["execution_usable"].astype("boolean")
    output["return_label_available"] = output[
        "return_label_available"
    ].astype("boolean")
    output["label_usable"] = output["label_usable"].astype("boolean")
    return output


def _normalize_calendar(trading_calendar: Iterable[Any]) -> pd.DatetimeIndex:
    values = list(trading_calendar)
    if not values:
        raise ValueError("trading_calendar must not be empty")
    parsed = pd.to_datetime(values, errors="coerce")
    calendar = pd.DatetimeIndex(parsed)
    if calendar.isna().any():
        raise ValueError("trading_calendar contains invalid dates")
    if calendar.tz is not None:
        calendar = calendar.tz_convert("Asia/Shanghai").tz_localize(None)
    calendar = calendar.normalize()
    if calendar.has_duplicates:
        raise ValueError("trading_calendar must contain unique dates")
    if not calendar.is_monotonic_increasing:
        raise ValueError("trading_calendar must be sorted ascending")
    return calendar


def _normalize_signal_dates(
    signal_dates: Iterable[Any] | None,
    calendar: pd.DatetimeIndex,
) -> list[pd.Timestamp]:
    if signal_dates is None:
        return list(calendar)
    parsed = pd.DatetimeIndex(pd.to_datetime(list(signal_dates), errors="coerce"))
    if parsed.isna().any():
        raise ValueError("signal_dates contains invalid dates")
    if parsed.tz is not None:
        parsed = parsed.tz_convert("Asia/Shanghai").tz_localize(None)
    parsed = parsed.normalize()
    unknown = parsed.difference(calendar)
    if len(unknown):
        raise ValueError(
            "signal_dates must be members of trading_calendar: "
            f"{unknown.strftime('%Y-%m-%d').tolist()[:5]}"
        )
    return sorted(parsed.unique().tolist())


def _parse_datetime_series(
    values: pd.Series,
    column: str,
) -> pd.Series:
    parsed = pd.to_datetime(values, errors="coerce")
    if parsed.isna().any():
        bad = values.index[parsed.isna()].tolist()[:5]
        raise ValueError(f"{column} contains invalid timestamps at rows: {bad}")
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        parsed = parsed.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    return parsed


def _balance_column(events: pd.DataFrame) -> str:
    for column in ("outstanding_balance_yuan", "outstanding_balance"):
        if column in events.columns:
            return column
    raise ValueError(
        "balance events require outstanding_balance_yuan or "
        "outstanding_balance"
    )


def _normalize_bond_codes(values: pd.Series) -> pd.Series:
    codes = values.astype("string").str.strip()
    numeric = codes.str.fullmatch(r"\d+").fillna(False)
    codes.loc[numeric] = codes.loc[numeric].str.zfill(6)
    return codes.fillna("")


def _next_trading_day(
    calendar: pd.DatetimeIndex,
    publication_date: pd.Timestamp,
) -> pd.Timestamp | pd.NaT:
    position = int(calendar.searchsorted(publication_date, side="right"))
    if position >= len(calendar):
        return pd.NaT
    return calendar[position]


def _publication_session(
    *,
    timestamp: pd.Timestamp,
    is_trading_day: bool,
    time_precision: Any,
) -> str:
    precision = (
        ""
        if time_precision is None or pd.isna(time_precision)
        else str(time_precision).strip().upper()
    )
    if not is_trading_day:
        return "NON_TRADING_DAY"
    if "DATE_ONLY" in precision:
        return "TRADING_DAY_TIME_UNSPECIFIED"
    publication_time = timestamp.time()
    if publication_time > MARKET_CLOSE_TIME:
        return "TRADING_DAY_AFTER_CLOSE"
    if publication_time < MARKET_OPEN_TIME:
        return "TRADING_DAY_PRE_OPEN"
    return "TRADING_DAY_INTRADAY"


def _revision_sort_key(value: Any) -> tuple[int, int, str]:
    text = str(value).strip().upper()
    if text in {"CORRECTED", "REVISION", "REVISED"}:
        return (2, 0, text)
    digits = "".join(character for character in text if character.isdigit())
    if digits:
        return (1, int(digits), text)
    if text in {"ORIGINAL", "PRE_UPDATE"}:
        return (0, 0, text)
    return (1, 0, text)


def _apply_event_quarantine(
    events: pd.DataFrame,
    quarantine_mask: pd.Series | pd.DataFrame | None,
) -> pd.DataFrame:
    if quarantine_mask is None:
        return events
    out = events.copy()
    if isinstance(quarantine_mask, pd.Series):
        if not quarantine_mask.index.equals(out.index):
            raise ValueError(
                "event quarantine Series index must exactly match event rows"
            )
        coerced = [
            _coerce_optional_bool(value, "quarantine_mask")
            for value in quarantine_mask
        ]
        if any(value is pd.NA for value in coerced):
            raise ValueError("event quarantine Series must not contain missing")
        out["_event_quarantined"] = [value is True for value in coerced]
        out.loc[
            out["_event_quarantined"],
            "_event_quarantine_reason",
        ] = "EVENT_QUARANTINE_MASK"
        return out

    if not isinstance(quarantine_mask, pd.DataFrame):
        raise TypeError("quarantine_mask must be a pandas Series or DataFrame")
    required = {"source_announcement_id", "quarantined"}
    missing = sorted(required.difference(quarantine_mask.columns))
    if missing:
        raise ValueError(
            "keyed event quarantine missing required columns: "
            f"{missing}"
        )
    mask = quarantine_mask.copy()
    mask["source_announcement_id"] = (
        mask["source_announcement_id"].astype("string").str.strip()
    )
    keys = ["source_announcement_id"]
    if "bond_code" in mask.columns:
        mask["bond_code"] = _normalize_bond_codes(mask["bond_code"])
        keys.insert(0, "bond_code")
    if "effective_date" in mask.columns:
        mask["effective_date"] = _parse_datetime_series(
            mask["effective_date"],
            "quarantine_mask.effective_date",
        ).dt.normalize()
        keys.append("effective_date")
    if "revision_version" in mask.columns:
        mask["revision_version"] = (
            mask["revision_version"].astype("string").str.strip()
        )
        keys.append("revision_version")
    if mask.duplicated(keys).any():
        raise ValueError("keyed event quarantine contains duplicate keys")
    mask["_mask_quarantined"] = mask["quarantined"].map(
        lambda value: _coerce_optional_bool(value, "quarantined")
    )
    if mask["_mask_quarantined"].isna().any():
        raise ValueError("keyed event quarantine must not contain missing flags")
    mask["_mask_reason"] = (
        mask.get(
            "quarantine_reason",
            pd.Series("", index=mask.index, dtype="string"),
        )
        .astype("string")
        .fillna("")
    )
    quarantined_rows = mask.loc[
        mask["_mask_quarantined"].map(lambda value: value is True)
    ]
    event_keys = pd.MultiIndex.from_frame(out[keys].drop_duplicates())
    quarantine_keys = pd.MultiIndex.from_frame(
        quarantined_rows[keys].drop_duplicates()
    )
    unmatched = quarantine_keys.difference(event_keys)
    if len(unmatched):
        raise ValueError(
            "keyed event quarantine contains unmatched quarantined keys: "
            f"{unmatched.tolist()[:5]}"
        )

    merged = out.merge(
        mask[keys + ["_mask_quarantined", "_mask_reason"]],
        on=keys,
        how="left",
        validate="many_to_one",
        sort=False,
    )
    selected = pd.Series(
        [
            isinstance(value, (bool, np.bool_)) and bool(value)
            for value in merged["_mask_quarantined"]
        ],
        index=merged.index,
        dtype=bool,
    )
    merged.loc[selected, "_event_quarantined"] = True
    merged.loc[selected, "_event_quarantine_reason"] = (
        merged.loc[selected, "_mask_reason"]
        .replace("", "EVENT_QUARANTINE_MASK")
    )
    return merged.drop(columns=["_mask_quarantined", "_mask_reason"])


def _point_in_time_snapshots(
    events: pd.DataFrame,
    query_dates: list[pd.Timestamp],
) -> dict[tuple[str, pd.Timestamp], dict[str, Any]]:
    snapshots: dict[tuple[str, pd.Timestamp], dict[str, Any]] = {}
    usable = events.loc[events["available_from"].notna()].copy()
    for bond_code, group in usable.groupby("bond_code", sort=False):
        ordered = group.sort_values(
            [
                "available_from",
                "first_public_at",
                "effective_date",
                "_revision_sort",
                "source_announcement_id",
                "_input_order",
            ],
            kind="mergesort",
        ).reset_index(drop=True)
        pointer = 0
        active_by_effective: dict[pd.Timestamp, dict[str, Any]] = {}
        for query_date in query_dates:
            while (
                pointer < len(ordered)
                and ordered.at[pointer, "available_from"] <= query_date
            ):
                event = ordered.iloc[pointer].to_dict()
                active_by_effective[event["effective_date"]] = event
                pointer += 1
            if active_by_effective:
                latest_effective = max(active_by_effective)
                snapshots[(bond_code, query_date)] = active_by_effective[
                    latest_effective
                ]
    return snapshots


def _base_output_row(
    *,
    bond_code: str,
    signal_date: pd.Timestamp,
    anchor_date: pd.Timestamp | None,
    current: dict[str, Any] | None,
    lag: dict[str, Any] | None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        column: pd.NA for column in OUTPUT_COLUMNS
    }
    row.update({
        "bond_code": bond_code,
        "signal_date": signal_date,
        "anchor_date": anchor_date if anchor_date is not None else pd.NaT,
        "balance_shock_20": np.nan,
        "current_balance_yuan": _event_value(
            current, "outstanding_balance_yuan", np.nan
        ),
        "lag_balance_yuan": _event_value(
            lag, "outstanding_balance_yuan", np.nan
        ),
        "current_effective_date": _event_value(
            current, "effective_date", pd.NaT
        ),
        "lag_effective_date": _event_value(lag, "effective_date", pd.NaT),
        "current_first_public_at": _event_value(
            current, "first_public_at", pd.NaT
        ),
        "lag_first_public_at": _event_value(
            lag, "first_public_at", pd.NaT
        ),
        "current_available_from": _event_value(
            current, "available_from", pd.NaT
        ),
        "lag_available_from": _event_value(
            lag, "available_from", pd.NaT
        ),
        "current_source_announcement_id": _event_value(
            current, "source_announcement_id", ""
        ),
        "lag_source_announcement_id": _event_value(
            lag, "source_announcement_id", ""
        ),
        "current_revision_version": _event_value(
            current, "revision_version", ""
        ),
        "lag_revision_version": _event_value(
            lag, "revision_version", ""
        ),
        "current_publication_session": _event_value(
            current, "publication_session", ""
        ),
        "lag_publication_session": _event_value(
            lag, "publication_session", ""
        ),
        "pit_available": False,
        "factor_eligible": False,
        "quarantined": False,
        "quarantine_reason": "",
        "factor_exclusion_reason": "",
        "next_day_tradable": pd.NA,
        "execution_usable": pd.NA,
        "execution_exclusion_reason": "NOT_ASSESSED",
        "return_label_available": pd.NA,
        "label_usable": pd.NA,
        "label_exclusion_reason": "NOT_ASSESSED",
        "terminal_cash_status": "NOT_ASSESSED",
    })
    return row


def _apply_factor_eligibility(
    row: dict[str, Any],
    *,
    current: dict[str, Any] | None,
    lag: dict[str, Any] | None,
    anchor_date: pd.Timestamp | None,
    sample_quarantine: dict[str, Any] | None,
) -> None:
    reasons: list[str] = []
    quarantine_reasons: list[str] = []
    if anchor_date is None:
        reasons.append("INSUFFICIENT_CALENDAR_HISTORY")
    elif lag is None:
        reasons.append("MISSING_T_MINUS_20_BALANCE")
    if current is None:
        reasons.append("MISSING_CURRENT_BALANCE")

    if current is not None and bool(current["_event_quarantined"]):
        reasons.append("QUARANTINED_CURRENT_EVENT")
        quarantine_reasons.append(
            str(current["_event_quarantine_reason"])
            or "QUARANTINED_CURRENT_EVENT"
        )
    if lag is not None and bool(lag["_event_quarantined"]):
        reasons.append("QUARANTINED_T_MINUS_20_EVENT")
        quarantine_reasons.append(
            str(lag["_event_quarantine_reason"])
            or "QUARANTINED_T_MINUS_20_EVENT"
        )
    if sample_quarantine is not None and bool(
        sample_quarantine["quarantined"]
    ):
        reasons.append("QUARANTINED_SAMPLE")
        quarantine_reasons.append(
            sample_quarantine["reason"] or "QUARANTINED_SAMPLE"
        )

    row["quarantined"] = bool(quarantine_reasons)
    row["quarantine_reason"] = "|".join(dict.fromkeys(quarantine_reasons))
    row["pit_available"] = (
        anchor_date is not None and current is not None and lag is not None
    )
    row["factor_exclusion_reason"] = "|".join(dict.fromkeys(reasons))
    row["factor_eligible"] = row["pit_available"] and not reasons
    if row["factor_eligible"]:
        row["balance_shock_20"] = float(
            np.log(
                float(current["outstanding_balance_yuan"])
                / float(lag["outstanding_balance_yuan"])
            )
        )


def _sample_quarantine_lookup(
    sample_quarantine: pd.DataFrame | None,
) -> dict[tuple[str, pd.Timestamp], dict[str, Any]]:
    if sample_quarantine is None:
        return {}
    required = {"bond_code", "signal_date", "quarantined"}
    missing = sorted(required.difference(sample_quarantine.columns))
    if missing:
        raise ValueError(
            "sample_quarantine missing required columns: "
            f"{missing}"
        )
    frame = sample_quarantine.copy()
    frame["bond_code"] = _normalize_bond_codes(frame["bond_code"])
    frame["signal_date"] = _parse_datetime_series(
        frame["signal_date"],
        "sample_quarantine.signal_date",
    ).dt.normalize()
    if frame.duplicated(["bond_code", "signal_date"]).any():
        raise ValueError("sample_quarantine contains duplicate keys")
    lookup: dict[tuple[str, pd.Timestamp], dict[str, Any]] = {}
    for row in frame.itertuples(index=False):
        quarantined = _coerce_optional_bool(
            getattr(row, "quarantined"),
            "sample_quarantine.quarantined",
        )
        if quarantined is pd.NA:
            raise ValueError(
                "sample_quarantine.quarantined must not contain missing"
            )
        reason_value = getattr(row, "quarantine_reason", "")
        reason = (
            ""
            if reason_value is None or pd.isna(reason_value)
            else str(reason_value).strip()
        )
        lookup[(row.bond_code, row.signal_date)] = {
            "quarantined": quarantined is True,
            "reason": reason,
        }
    return lookup


def _usability_lookup(
    usability_context: pd.DataFrame | None,
) -> dict[tuple[str, pd.Timestamp], dict[str, Any]]:
    if usability_context is None:
        return {}
    required = {"bond_code", "signal_date"}
    missing = sorted(required.difference(usability_context.columns))
    if missing:
        raise ValueError(
            "usability_context missing required columns: "
            f"{missing}"
        )
    frame = usability_context.copy()
    frame["bond_code"] = _normalize_bond_codes(frame["bond_code"])
    frame["signal_date"] = _parse_datetime_series(
        frame["signal_date"],
        "usability_context.signal_date",
    ).dt.normalize()
    if frame.duplicated(["bond_code", "signal_date"]).any():
        raise ValueError("usability_context contains duplicate keys")
    return {
        (row["bond_code"], row["signal_date"]): row.to_dict()
        for _, row in frame.iterrows()
    }


def _apply_usability(
    row: dict[str, Any],
    context: dict[str, Any] | None,
) -> None:
    if context is None:
        return
    next_day_tradable = _coerce_optional_bool(
        context.get("next_day_tradable", pd.NA),
        "next_day_tradable",
    )
    row["next_day_tradable"] = next_day_tradable
    if next_day_tradable is True:
        row["execution_usable"] = True
        row["execution_exclusion_reason"] = ""
    elif next_day_tradable is False:
        row["execution_usable"] = False
        row["execution_exclusion_reason"] = _clean_reason(
            context.get("execution_reason"),
            "NEXT_DAY_UNTRADABLE",
        )

    return_label_available = _coerce_optional_bool(
        context.get("return_label_available", pd.NA),
        "return_label_available",
    )
    row["return_label_available"] = return_label_available
    if return_label_available is True:
        row["label_usable"] = True
        row["label_exclusion_reason"] = ""
    elif return_label_available is False:
        row["label_usable"] = False
        row["label_exclusion_reason"] = _clean_reason(
            context.get("return_label_reason"),
            "RETURN_LABEL_UNAVAILABLE",
        )

    terminal_value = context.get("terminal_cash_status", "NOT_ASSESSED")
    terminal_status = (
        "NOT_ASSESSED"
        if terminal_value is None or pd.isna(terminal_value)
        else str(terminal_value).strip().upper()
    )
    terminal_status = terminal_status or "NOT_ASSESSED"
    if terminal_status not in TERMINAL_CASH_STATUSES:
        raise ValueError(
            "terminal_cash_status must be one of "
            f"{sorted(TERMINAL_CASH_STATUSES)}"
        )
    row["terminal_cash_status"] = terminal_status
    if terminal_status == "UNCONFIRMED":
        row["return_label_available"] = False
        row["label_usable"] = False
        row["label_exclusion_reason"] = "UNCONFIRMED_TERMINAL_CASH"


def _coerce_optional_bool(value: Any, field: str) -> bool | pd.NA:
    if value is None or pd.isna(value):
        return pd.NA
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and value in {0, 1}:
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().upper()
        if normalized in {"TRUE", "T", "YES", "Y", "1"}:
            return True
        if normalized in {"FALSE", "F", "NO", "N", "0"}:
            return False
    raise ValueError(f"{field} must contain boolean or missing values")


def _clean_reason(value: Any, fallback: str) -> str:
    if value is None or pd.isna(value):
        return fallback
    text = str(value).strip()
    return text or fallback


def _event_value(
    event: dict[str, Any] | None,
    key: str,
    default: Any,
) -> Any:
    if event is None:
        return default
    return event.get(key, default)


def _empty_output() -> pd.DataFrame:
    return pd.DataFrame(columns=OUTPUT_COLUMNS)


__all__ = [
    "BALANCE_SHOCK_WINDOW",
    "build_balance_shock_20",
    "prepare_balance_events",
]

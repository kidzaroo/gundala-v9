"""Detection latency: the interval between attack onset and the first IDS detection.

A session is a run of events of one ``(src_ip, SLD)`` pair with no gap above ``gap_seconds``.
Onset is the first recorded event of a session. Per session::

    L_traffic   = ts of the first flagged event - onset
    t_detect    = min(ts + rtt) over flagged events, since response features need the answer
    L_detection = t_detect - onset + compute time of one event

A session without any flagged event stays in the tables with NaN latency.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd


def assign_sessions(events: pd.DataFrame, gap_seconds: Optional[float]) -> pd.DataFrame:
    """Return ``events`` in ``(pair, timestamp, event_id)`` order with ``session_id``.

    A gap of exactly ``gap_seconds`` stays in the session; ``None`` gives one session per pair.
    The original index is kept so callers can align their flags with ``.index``.
    """
    ordered = events.sort_values(["src_ip", "sld", "timestamp", "event_id"], kind="mergesort").copy()
    new_pair = (ordered["src_ip"] != ordered["src_ip"].shift()) | (ordered["sld"] != ordered["sld"].shift())
    if gap_seconds is None:
        starts = new_pair
    else:
        ts_us = np.rint(ordered["timestamp"].to_numpy() * 1_000_000).astype("int64")
        gaps = np.diff(ts_us, prepend=ts_us[:1])
        starts = new_pair | (gaps > int(round(gap_seconds * 1_000_000)))
    ordered["session_id"] = starts.cumsum().to_numpy()
    return ordered


def session_latency(sessions: pd.DataFrame, flags: np.ndarray, rtt: Optional[np.ndarray] = None) -> pd.DataFrame:
    """One row per session. ``flags`` and ``rtt`` follow the row order of ``sessions``.

    A missing ``rtt`` counts as 0, and ``rtt_missing_at_detect`` marks where that decided ``t_detect``.
    """
    frame = sessions[["session_id", "src_ip", "sld", "timestamp"]].reset_index(drop=True)
    frame["flag"] = np.asarray(flags, dtype=bool)
    values = np.zeros(len(frame)) if rtt is None else np.asarray(rtt, dtype="float64")
    frame["rtt_missing"] = np.isnan(values)
    frame["rtt"] = np.nan_to_num(values, nan=0.0)
    frame["position"] = frame.groupby("session_id").cumcount() + 1
    frame["ready"] = frame["timestamp"] + frame["rtt"]

    grouped = frame.groupby("session_id", sort=True)
    table = grouped.agg(src_ip=("src_ip", "first"), sld=("sld", "first"), onset=("timestamp", "first"),
                        last=("timestamp", "last"), n_events=("timestamp", "size"))
    duration = table["last"] - table["onset"]
    table["rate_per_second"] = (table["n_events"] / duration).where(duration > 0)

    hits = frame[frame["flag"]]
    first = hits.groupby("session_id")[["timestamp", "position"]].first()
    earliest = hits.loc[hits.groupby("session_id")["ready"].idxmin()].set_index("session_id")
    table["detected"] = table.index.isin(first.index)
    table["k"] = first["position"].reindex(table.index)
    table["L_traffic"] = first["timestamp"].reindex(table.index) - table["onset"]
    table["t_detect_offset"] = earliest["ready"].reindex(table.index) - table["onset"]
    table["rtt_detect"] = earliest["rtt"].reindex(table.index)
    table["rtt_missing_at_detect"] = earliest["rtt_missing"].reindex(table.index).fillna(False).astype(bool)
    return table.drop(columns="last").reset_index()


def exclude_truncated_sessions(table: pd.DataFrame, earlier_events: pd.DataFrame,
                               gap_seconds: Optional[float]) -> pd.DataFrame:
    """Drop sessions whose first event continues traffic held by ``earlier_events``: not an onset."""
    history = {pair: np.sort(part.to_numpy()) for pair, part in earlier_events.groupby(["src_ip", "sld"])["timestamp"]}
    limit = np.inf if gap_seconds is None else gap_seconds

    def truncated(row) -> bool:
        times = history.get((row["src_ip"], row["sld"]))
        if times is None:
            return False
        before = times[times <= row["onset"]]
        return before.size > 0 and row["onset"] - before[-1] <= limit

    if table.empty:
        return table
    return table[~table.apply(truncated, axis=1)].reset_index(drop=True)


def censored_quantile(values: pd.Series, q: float) -> float:
    """Quantile over all sessions, with an undetected session counted as never detected (inf)."""
    return float(np.quantile(values.fillna(np.inf).to_numpy(), q, method="higher"))


def summarize(table: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    """Detection rate with latency over all sessions (censored) and over detected sessions only."""
    rows = []
    for key, part in table.groupby(list(by), sort=False):
        latency, traffic, k = part["L_detection"], part["L_traffic"], part["k"]
        rows.append({
            **dict(zip(by, key)),
            "n_sessions": len(part), "n_detected": int(part["detected"].sum()),
            "detection_rate": float(part["detected"].mean()),
            "median_L_censored": censored_quantile(latency, 0.5), "p95_L_censored": censored_quantile(latency, 0.95),
            "median_L_detected": latency.median(), "p95_L_detected": latency.quantile(0.95), "max_L_detected": latency.max(),
            "median_L_traffic_detected": traffic.median(), "max_L_traffic_detected": traffic.max(),
            "median_k_detected": k.median(), "p95_k_detected": k.quantile(0.95), "max_k_detected": k.max(),
            "median_rtt_detect": part["rtt_detect"].median(),
            "n_rtt_missing_at_detect": int(part["rtt_missing_at_detect"].sum()),
        })
    return pd.DataFrame(rows)


def macro_by_tool(per_tool: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    """Unweighted mean over tools, because session counts differ widely between tools."""
    return per_tool.groupby(list(by), sort=False).agg(
        n_tools=("tool", "size"),
        macro_detection_rate=("detection_rate", "mean"),
        macro_median_L_detected=("median_L_detected", "mean"),
        macro_median_k_detected=("median_k_detected", "mean"),
        worst_tool_detection_rate=("detection_rate", "min"),
    ).reset_index()

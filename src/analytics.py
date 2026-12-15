"""SQLite + Pandas analytics engine for UPI & Digital Payment Failure Analytics.

Provides:
- Parameterized SQLite queries against data/payments.db
- Payment KPI computation: Initial & Final Success Rate, Technical Failure Rate (TFR),
  User Drop-off Rate, Lost GMV vs. Recovered GMV
- Sankey flow builder: Payment Rail -> Failure Category -> Retry Outcome
- Failure Reason Pareto & Bank x Hour failure matrix & PSP latency reliability
- Smart Retry GMV Recovery Simulator (PSP Auto-Failover + Exponential Backoff)
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

TECHNICAL_REASONS = ("BANK_TIMEOUT", "PSP_LATENCY")

SQL_RAIL_SUMMARY = """
SELECT
    payment_rail,
    COUNT(*) AS total_txns,
    ROUND(AVG(CASE WHEN initial_status = 'SUCCESS' THEN 1.0 ELSE 0.0 END) * 100.0, 2) AS initial_sr_pct,
    ROUND(AVG(CASE WHEN final_status = 'SUCCESS' THEN 1.0 ELSE 0.0 END) * 100.0, 2) AS final_sr_pct,
    ROUND(AVG(CASE WHEN failure_reason IN ('BANK_TIMEOUT', 'PSP_LATENCY') THEN 1.0 ELSE 0.0 END) * 100.0, 2) AS tfr_pct,
    ROUND(AVG(CASE WHEN failure_reason = 'USER_ABORT' THEN 1.0 ELSE 0.0 END) * 100.0, 2) AS user_dropoff_pct,
    ROUND(SUM(ticket_size_inr), 2) AS attempted_gmv_inr,
    ROUND(SUM(CASE WHEN recovered_flag = 1 THEN ticket_size_inr ELSE 0.0 END), 2) AS recovered_gmv_inr,
    ROUND(SUM(CASE WHEN final_status = 'FAILED' THEN ticket_size_inr ELSE 0.0 END), 2) AS unrecovered_gmv_inr
FROM transactions
GROUP BY payment_rail
ORDER BY total_txns DESC;
"""

SQL_PSP_RELIABILITY = """
SELECT
    psp_gateway,
    COUNT(*) AS total_txns,
    ROUND(AVG(latency_ms), 1) AS avg_latency_ms,
    ROUND(AVG(CASE WHEN initial_status = 'FAILED' THEN 1.0 ELSE 0.0 END) * 100.0, 2) AS initial_failure_pct,
    ROUND(AVG(CASE WHEN failure_reason = 'PSP_LATENCY' THEN 1.0 ELSE 0.0 END) * 100.0, 2) AS psp_latency_fail_pct,
    ROUND(AVG(CASE WHEN recovered_flag = 1 THEN 1.0 ELSE 0.0 END) * 100.0, 2) AS recovered_share_pct,
    ROUND(SUM(CASE WHEN final_status = 'FAILED' THEN ticket_size_inr ELSE 0.0 END), 2) AS net_lost_gmv_inr
FROM transactions
GROUP BY psp_gateway
ORDER BY initial_failure_pct DESC;
"""

SQL_BANK_CONGESTION = """
SELECT
    issuing_bank,
    SUM(CASE WHEN is_salary_window = 1 THEN 1 ELSE 0 END) AS salary_window_txns,
    ROUND(AVG(CASE WHEN is_salary_window = 1 AND initial_status = 'FAILED' THEN 1.0
                   WHEN is_salary_window = 1 THEN 0.0 END) * 100.0, 2) AS salary_fail_pct,
    ROUND(AVG(CASE WHEN is_salary_window = 0 AND initial_status = 'FAILED' THEN 1.0
                   WHEN is_salary_window = 0 THEN 0.0 END) * 100.0, 2) AS normal_day_fail_pct,
    ROUND(AVG(CASE WHEN failure_reason = 'BANK_TIMEOUT' THEN 1.0 ELSE 0.0 END) * 100.0, 2) AS bank_timeout_pct
FROM transactions
GROUP BY issuing_bank
ORDER BY bank_timeout_pct DESC;
"""

SQL_FAILURE_PARETO = """
SELECT
    failure_reason,
    COUNT(*) AS failed_txns,
    SUM(retry_attempted) AS retries_attempted,
    SUM(recovered_flag) AS txns_recovered,
    ROUND(AVG(recovered_flag) * 100.0, 2) AS recovery_rate_pct,
    ROUND(SUM(ticket_size_inr), 2) AS initial_failed_gmv_inr,
    ROUND(SUM(CASE WHEN recovered_flag = 1 THEN ticket_size_inr ELSE 0.0 END), 2) AS recovered_gmv_inr,
    ROUND(SUM(CASE WHEN final_status = 'FAILED' THEN ticket_size_inr ELSE 0.0 END), 2) AS net_lost_gmv_inr
FROM transactions
WHERE initial_status = 'FAILED'
GROUP BY failure_reason
ORDER BY failed_txns DESC;
"""


def get_connection(db_path: Path | str) -> sqlite3.Connection:
    """Create a SQLite connection."""
    return sqlite3.connect(str(db_path))


def run_sql_query(db_path: Path | str, sql: str) -> pd.DataFrame:
    """Execute a read-only SQL query against the SQLite database."""
    with closing(get_connection(db_path)) as conn:
        return pd.read_sql_query(sql, conn)


def _build_in_clause(column: str, values: Optional[Sequence[str]], params: List[Any]) -> Optional[str]:
    if not values:
        return None
    placeholders = ", ".join(["?"] * len(values))
    params.extend(values)
    return f"{column} IN ({placeholders})"


def load_filtered_transactions(
    db_path: Path | str,
    rails: Optional[Sequence[str]] = None,
    banks: Optional[Sequence[str]] = None,
    gateways: Optional[Sequence[str]] = None,
    ticket_buckets: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Load transactions from SQLite with parameterized sidebar filters."""
    clauses: List[str] = []
    params: List[Any] = []

    for clause in (
        _build_in_clause("payment_rail", rails, params),
        _build_in_clause("issuing_bank", banks, params),
        _build_in_clause("psp_gateway", gateways, params),
        _build_in_clause("ticket_size_bucket", ticket_buckets, params),
    ):
        if clause:
            clauses.append(clause)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"SELECT * FROM transactions {where_sql};"
    with closing(get_connection(db_path)) as conn:
        return pd.read_sql_query(query, conn, params=params)


def compute_payment_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute core payment conversion, failure taxonomy rates, and GMV recovery metrics."""
    if df.empty:
        return {
            "total_txns": 0,
            "attempted_gmv_inr": 0.0,
            "initial_sr_pct": 0.0,
            "final_sr_pct": 0.0,
            "sr_lift_pp": 0.0,
            "technical_failure_rate_pct": 0.0,
            "user_dropoff_rate_pct": 0.0,
            "business_failure_rate_pct": 0.0,
            "initial_failed_gmv_inr": 0.0,
            "recovered_gmv_inr": 0.0,
            "net_lost_gmv_inr": 0.0,
            "gmv_recovery_rate_pct": 0.0,
        }

    total = len(df)
    init_sr = float((df["initial_status"] == "SUCCESS").mean() * 100.0)
    final_sr = float((df["final_status"] == "SUCCESS").mean() * 100.0)
    tfr = float(df["failure_reason"].isin(TECHNICAL_REASONS).mean() * 100.0)
    user_drop = float((df["failure_reason"] == "USER_ABORT").mean() * 100.0)
    biz_fail = float(df["failure_reason"].isin(["INSUFFICIENT_FUNDS", "LIMIT_EXCEEDED"]).mean() * 100.0)

    attempted_gmv = float(df["ticket_size_inr"].sum())
    failed_mask = df["initial_status"] == "FAILED"
    init_failed_gmv = float(df.loc[failed_mask, "ticket_size_inr"].sum())
    recovered_gmv = float(df.loc[df["recovered_flag"] == 1, "ticket_size_inr"].sum())
    net_lost_gmv = float(df.loc[df["final_status"] == "FAILED", "ticket_size_inr"].sum())
    rec_pct = (recovered_gmv / init_failed_gmv * 100.0) if init_failed_gmv > 0 else 0.0

    return {
        "total_txns": int(total),
        "attempted_gmv_inr": round(attempted_gmv, 2),
        "initial_sr_pct": round(init_sr, 2),
        "final_sr_pct": round(final_sr, 2),
        "sr_lift_pp": round(final_sr - init_sr, 2),
        "technical_failure_rate_pct": round(tfr, 2),
        "user_dropoff_rate_pct": round(user_drop, 2),
        "business_failure_rate_pct": round(biz_fail, 2),
        "initial_failed_gmv_inr": round(init_failed_gmv, 2),
        "recovered_gmv_inr": round(recovered_gmv, 2),
        "net_lost_gmv_inr": round(net_lost_gmv, 2),
        "gmv_recovery_rate_pct": round(rec_pct, 2),
    }


def compute_failure_pareto(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pareto table of failed transactions by failure_reason."""
    failed = df[df["initial_status"] == "FAILED"]
    if failed.empty:
        return pd.DataFrame()

    pareto = (
        failed.groupby("failure_reason", as_index=False)
        .agg(
            failed_txns=("txn_id", "count"),
            retries_attempted=("retry_attempted", "sum"),
            txns_recovered=("recovered_flag", "sum"),
            initial_failed_gmv_inr=("ticket_size_inr", "sum"),
            recovered_gmv_inr=("ticket_size_inr", lambda s: float(s[failed.loc[s.index, "recovered_flag"] == 1].sum())),
            net_lost_gmv_inr=("ticket_size_inr", lambda s: float(s[failed.loc[s.index, "final_status"] == "FAILED"].sum())),
        )
        .sort_values("failed_txns", ascending=False)
        .reset_index(drop=True)
    )
    total_failed = pareto["failed_txns"].sum()
    pareto["share_pct"] = (pareto["failed_txns"] / total_failed * 100.0).round(2)
    pareto["cumulative_pct"] = pareto["share_pct"].cumsum().round(2)
    pareto["recovery_rate_pct"] = np.where(
        pareto["failed_txns"] > 0,
        (pareto["txns_recovered"] / pareto["failed_txns"] * 100.0).round(2),
        0.0,
    )
    return pareto


def compute_sankey_flow(df: pd.DataFrame) -> Tuple[List[str], List[int], List[int], List[int], List[str], pd.DataFrame]:
    """Build Sankey nodes and links: Payment Rail -> Failure Category -> Retry Outcome."""
    failed = df[df["initial_status"] == "FAILED"].copy()
    if failed.empty:
        return [], [], [], [], [], pd.DataFrame()

    failed["retry_outcome"] = np.where(
        failed["recovered_flag"] == 1,
        "Recovered (Retry Success)",
        "Permanently Lost",
    )

    rails = sorted(failed["payment_rail"].unique().tolist())
    reasons = sorted(failed["failure_reason"].unique().tolist())
    outcomes = ["Recovered (Retry Success)", "Permanently Lost"]

    nodes = rails + reasons + outcomes
    node_idx = {name: idx for idx, name in enumerate(nodes)}

    sources: List[int] = []
    targets: List[int] = []
    values: List[int] = []
    link_colors: List[str] = []

    rail_reason = (
        failed.groupby(["payment_rail", "failure_reason"], as_index=False)
        .agg(txns=("txn_id", "count"), gmv_inr=("ticket_size_inr", "sum"))
    )
    for _, row in rail_reason.iterrows():
        sources.append(node_idx[row["payment_rail"]])
        targets.append(node_idx[row["failure_reason"]])
        values.append(int(row["txns"]))
        link_colors.append("rgba(56, 189, 248, 0.35)")

    reason_outcome = (
        failed.groupby(["failure_reason", "retry_outcome"], as_index=False)
        .agg(txns=("txn_id", "count"), gmv_inr=("ticket_size_inr", "sum"))
    )
    for _, row in reason_outcome.iterrows():
        sources.append(node_idx[row["failure_reason"]])
        targets.append(node_idx[row["retry_outcome"]])
        values.append(int(row["txns"]))
        if row["retry_outcome"] == "Recovered (Retry Success)":
            link_colors.append("rgba(16, 185, 129, 0.48)")
        else:
            link_colors.append("rgba(244, 63, 94, 0.40)")

    flow_summary = (
        failed.groupby(["payment_rail", "failure_reason", "retry_outcome"], as_index=False)
        .agg(txns=("txn_id", "count"), gmv_inr=("ticket_size_inr", "sum"))
    )
    return nodes, sources, targets, values, link_colors, flow_summary


def compute_bank_hour_failure_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return a pivot table of Issuing Bank x Hour initial failure rate (%)."""
    if df.empty:
        return pd.DataFrame()

    tmp = df.assign(is_fail=(df["initial_status"] == "FAILED").astype(int))
    agg = (
        tmp.groupby(["issuing_bank", "txn_hour"], as_index=False)
        .agg(fail_pct=("is_fail", lambda s: round(float(s.mean() * 100.0), 1)))
    )
    matrix = agg.pivot(index="issuing_bank", columns="txn_hour", values="fail_pct").fillna(0.0)
    for hr in range(24):
        if hr not in matrix.columns:
            matrix[hr] = 0.0
    return matrix[sorted(matrix.columns)]


def compute_psp_reliability(df: pd.DataFrame) -> pd.DataFrame:
    """Compute latency percentiles and failure rate per PSP Gateway."""
    if df.empty:
        return pd.DataFrame()

    tmp = df.assign(
        is_fail=(df["initial_status"] == "FAILED").astype(int),
        is_psp_lat=(df["failure_reason"] == "PSP_LATENCY").astype(int),
        is_rec=(df["recovered_flag"] == 1).astype(int),
    )
    res = (
        tmp.groupby("psp_gateway", as_index=False)
        .agg(
            total_txns=("txn_id", "count"),
            avg_latency_ms=("latency_ms", "mean"),
            p90_latency_ms=("latency_ms", lambda s: float(s.quantile(0.90))),
            initial_failure_pct=("is_fail", lambda s: float(s.mean() * 100.0)),
            psp_latency_fail_pct=("is_psp_lat", lambda s: float(s.mean() * 100.0)),
            recovered_txns=("is_rec", "sum"),
            attempted_gmv_inr=("ticket_size_inr", "sum"),
        )
        .sort_values("initial_failure_pct", ascending=False)
        .reset_index(drop=True)
    )
    for col in ["avg_latency_ms", "p90_latency_ms", "initial_failure_pct", "psp_latency_fail_pct", "attempted_gmv_inr"]:
        res[col] = res[col].round(2)
    return res


def simulate_smart_retry(
    df: pd.DataFrame,
    failover_recovery_rate: float = 75.0,
    backoff_recovery_rate: float = 65.0,
) -> Dict[str, Any]:
    """Simulate GMV recovery when applying Smart Retry policies to technical failures.

    Parameters
    ----------
    df : pd.DataFrame
        Filtered payment transactions.
    failover_recovery_rate : float
        Percentage (0-100) of `PSP_LATENCY` failures recovered via automated PSP failover routing.
    backoff_recovery_rate : float
        Percentage (0-100) of `BANK_TIMEOUT` failures recovered via exponential backoff + smart retry.

    Notes
    -----
    - `INSUFFICIENT_FUNDS` is strictly 0% recoverable (non-technical balance constraint).
    - `USER_ABORT` and `LIMIT_EXCEEDED` retain their observed baseline manual retry recovery.
    """
    if df.empty:
        return {
            "total_txns": 0,
            "baseline_initial_sr_pct": 0.0,
            "baseline_final_sr_pct": 0.0,
            "simulated_final_sr_pct": 0.0,
            "sr_gain_vs_baseline_pp": 0.0,
            "baseline_recovered_gmv_inr": 0.0,
            "simulated_recovered_gmv_inr": 0.0,
            "incremental_gmv_saved_inr": 0.0,
            "psp_failover_gmv_inr": 0.0,
            "bank_backoff_gmv_inr": 0.0,
            "non_tech_recovered_gmv_inr": 0.0,
            "baseline_recovered_txns": 0,
            "simulated_recovered_txns": 0,
        }

    f_rate = float(np.clip(failover_recovery_rate, 0.0, 100.0)) / 100.0
    b_rate = float(np.clip(backoff_recovery_rate, 0.0, 100.0)) / 100.0

    total = len(df)
    init_success_count = int((df["initial_status"] == "SUCCESS").sum())
    baseline_rec_mask = df["recovered_flag"] == 1
    baseline_rec_txns = int(baseline_rec_mask.sum())
    baseline_rec_gmv = float(df.loc[baseline_rec_mask, "ticket_size_inr"].sum())

    psp_lat_mask = df["failure_reason"] == "PSP_LATENCY"
    bank_to_mask = df["failure_reason"] == "BANK_TIMEOUT"
    non_tech_rec_mask = (~df["failure_reason"].isin(TECHNICAL_REASONS)) & (df["recovered_flag"] == 1)

    psp_failover_gmv = float(df.loc[psp_lat_mask, "ticket_size_inr"].sum() * f_rate)
    bank_backoff_gmv = float(df.loc[bank_to_mask, "ticket_size_inr"].sum() * b_rate)
    non_tech_gmv = float(df.loc[non_tech_rec_mask, "ticket_size_inr"].sum())

    sim_rec_gmv = psp_failover_gmv + bank_backoff_gmv + non_tech_gmv
    sim_rec_txns = int(
        round(psp_lat_mask.sum() * f_rate + bank_to_mask.sum() * b_rate + non_tech_rec_mask.sum())
    )

    baseline_init_sr = init_success_count / total * 100.0
    baseline_final_sr = (init_success_count + baseline_rec_txns) / total * 100.0
    sim_final_sr = min(100.0, (init_success_count + sim_rec_txns) / total * 100.0)

    return {
        "total_txns": int(total),
        "baseline_initial_sr_pct": round(baseline_init_sr, 2),
        "baseline_final_sr_pct": round(baseline_final_sr, 2),
        "simulated_final_sr_pct": round(sim_final_sr, 2),
        "sr_gain_vs_baseline_pp": round(sim_final_sr - baseline_final_sr, 2),
        "baseline_recovered_gmv_inr": round(baseline_rec_gmv, 2),
        "simulated_recovered_gmv_inr": round(sim_rec_gmv, 2),
        "incremental_gmv_saved_inr": round(sim_rec_gmv - baseline_rec_gmv, 2),
        "psp_failover_gmv_inr": round(psp_failover_gmv, 2),
        "bank_backoff_gmv_inr": round(bank_backoff_gmv, 2),
        "non_tech_recovered_gmv_inr": round(non_tech_gmv, 2),
        "baseline_recovered_txns": baseline_rec_txns,
        "simulated_recovered_txns": sim_rec_txns,
    }

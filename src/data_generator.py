"""Deterministic synthetic data generator for UPI & Digital Payment Failure Analytics.

Generates 60 days of digital payment telemetry (~36,000 transactions) across:
- 4 payment rails: UPI_INTENT, UPI_COLLECT, CARD, WALLET
- 6 issuing banks: HDFC_BANK, ICICI_BANK, SBI, AXIS_BANK, KOTAK_BANK, YES_BANK
- 3 PSP gateways: Gateway_A, Gateway_B, Gateway_C

Models realistic operational phenomena:
- Salary-day (1st-3rd of month) & evening peak (19:00-22:00) congestion spikes
- Bank timeout vulnerability (e.g., SBI, YES_BANK during peak congestion)
- PSP latency degradation (Gateway_B tail latency -> PSP_LATENCY failures)
- Failure taxonomy & smart retry economics: technical failures (BANK_TIMEOUT, PSP_LATENCY)
  are highly recoverable via PSP_FAILOVER / EXPONENTIAL_BACKOFF, while INSUFFICIENT_FUNDS is not.

Outputs:
- SQLite database: data/payments.db (table: transactions)
- CSV export: data/transactions.csv
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
NUM_TXNS = 36_000
NUM_DAYS = 60
START_DATE = pd.Timestamp("2026-09-01")

PAYMENT_RAILS = ["UPI_INTENT", "UPI_COLLECT", "CARD", "WALLET"]
RAIL_WEIGHTS = [0.44, 0.26, 0.18, 0.12]

ISSUING_BANKS = ["HDFC_BANK", "ICICI_BANK", "SBI", "AXIS_BANK", "KOTAK_BANK", "YES_BANK"]
BANK_WEIGHTS = [0.24, 0.20, 0.22, 0.14, 0.12, 0.08]
BANK_TIMEOUT_MULT = {
    "HDFC_BANK": 0.72,
    "ICICI_BANK": 0.80,
    "SBI": 1.65,
    "AXIS_BANK": 0.95,
    "KOTAK_BANK": 0.88,
    "YES_BANK": 1.48,
}

PSP_GATEWAYS = ["Gateway_A", "Gateway_B", "Gateway_C"]
GATEWAY_WEIGHTS = [0.42, 0.31, 0.27]
GATEWAY_PROFILES = {
    "Gateway_A": {"base_latency_ms": 590.0, "psp_fail_mult": 0.55},
    "Gateway_B": {"base_latency_ms": 1460.0, "psp_fail_mult": 1.95},
    "Gateway_C": {"base_latency_ms": 870.0, "psp_fail_mult": 0.90},
}


def classify_ticket_bucket(amount: float) -> str:
    """Bucket transaction INR value into ticket tiers."""
    if amount < 200:
        return "Micro (<₹200)"
    if amount < 1000:
        return "Small (₹200-₹1k)"
    if amount < 5000:
        return "Medium (₹1k-₹5k)"
    return "High (>₹5k)"


def build_dataset(output_dir: Path | str = "data", seed: int = SEED) -> pd.DataFrame:
    """Generate ~36,000 payment transactions and persist to SQLite + CSV."""
    rng = np.random.default_rng(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Hourly transaction traffic (heaviest 11:00-14:00 & 19:00-22:00)
    hour_weights = np.array([
        0.010, 0.006, 0.005, 0.004, 0.006, 0.011,
        0.020, 0.036, 0.048, 0.055, 0.058, 0.062,
        0.064, 0.058, 0.052, 0.049, 0.052, 0.060,
        0.072, 0.086, 0.088, 0.056, 0.026, 0.016,
    ])
    hour_weights /= hour_weights.sum()

    # Slight volume surge on salary days (1st-3rd of each month)
    day_offsets = rng.integers(0, NUM_DAYS, size=NUM_TXNS)
    hours = rng.choice(np.arange(24), size=NUM_TXNS, p=hour_weights)
    minutes = rng.integers(0, 60, size=NUM_TXNS)
    seconds = rng.integers(0, 60, size=NUM_TXNS)

    txn_ts = (
        START_DATE
        + pd.to_timedelta(day_offsets, unit="D")
        + pd.to_timedelta(hours, unit="h")
        + pd.to_timedelta(minutes, unit="m")
        + pd.to_timedelta(seconds, unit="s")
    )
    txn_ts_series = pd.Series(txn_ts)
    day_of_month = txn_ts_series.dt.day.to_numpy()
    is_salary_window = ((day_of_month >= 1) & (day_of_month <= 3)).astype(int)
    is_evening_peak = ((hours >= 19) & (hours <= 22)).astype(int)

    rails = rng.choice(PAYMENT_RAILS, size=NUM_TXNS, p=RAIL_WEIGHTS)
    banks = rng.choice(ISSUING_BANKS, size=NUM_TXNS, p=BANK_WEIGHTS)
    gateways = rng.choice(PSP_GATEWAYS, size=NUM_TXNS, p=GATEWAY_WEIGHTS)

    # Ticket size varies realistically by rail
    amounts = np.empty(NUM_TXNS, dtype=float)
    for i in range(NUM_TXNS):
        rail = rails[i]
        if rail == "CARD":
            amt = rng.lognormal(mean=7.35, sigma=0.85)
        elif rail == "WALLET":
            amt = rng.lognormal(mean=5.85, sigma=0.70)
        else:
            amt = rng.lognormal(mean=6.35, sigma=0.92)
        amounts[i] = round(float(np.clip(amt, 25.0, 45000.0)), 2)

    ticket_buckets = [classify_ticket_bucket(a) for a in amounts]

    initial_status = np.empty(NUM_TXNS, dtype=object)
    failure_reason = np.empty(NUM_TXNS, dtype=object)
    latency_ms = np.empty(NUM_TXNS, dtype=int)
    retry_attempted = np.zeros(NUM_TXNS, dtype=int)
    retry_strategy = np.full(NUM_TXNS, "NONE", dtype=object)
    recovered_flag = np.zeros(NUM_TXNS, dtype=int)

    for i in range(NUM_TXNS):
        rail = rails[i]
        bank = banks[i]
        gw = gateways[i]
        amt = amounts[i]
        salary = is_salary_window[i]
        evening = is_evening_peak[i]

        gw_prof = GATEWAY_PROFILES[gw]
        congestion_mult = 1.0 + (0.55 if salary else 0.0) + (0.45 if evening else 0.0)
        if salary and evening:
            congestion_mult += 0.35

        # Latency in ms
        lat_mean = gw_prof["base_latency_ms"] * (1.0 + 0.30 * (congestion_mult - 1.0))
        if rail == "UPI_COLLECT":
            lat_mean *= 1.18
        lat = int(np.clip(rng.gamma(shape=3.8, scale=lat_mean / 3.8), 180, 9500))

        # Failure probabilities by root cause
        p_bank_timeout = 0.032 * BANK_TIMEOUT_MULT[bank] * congestion_mult
        p_psp_latency = 0.026 * gw_prof["psp_fail_mult"] * (1.0 + 0.55 * (congestion_mult - 1.0))
        p_user_abort = 0.058 if rail == "UPI_COLLECT" else (0.024 if rail == "UPI_INTENT" else 0.020)
        if evening:
            p_user_abort *= 1.12
        p_insuff_funds = 0.022 if amt < 1500 else 0.034
        p_limit_exceeded = 0.028 if (amt > 5000 and rail in ("CARD", "WALLET")) else (0.010 if amt > 5000 else 0.002)

        total_fail_p = min(0.62, p_bank_timeout + p_psp_latency + p_user_abort + p_insuff_funds + p_limit_exceeded)

        if rng.random() >= total_fail_p:
            initial_status[i] = "SUCCESS"
            failure_reason[i] = "NONE"
            latency_ms[i] = lat
            continue

        initial_status[i] = "FAILED"
        fail_probs = np.array([p_bank_timeout, p_psp_latency, p_user_abort, p_insuff_funds, p_limit_exceeded])
        fail_probs /= fail_probs.sum()
        reason = rng.choice(
            ["BANK_TIMEOUT", "PSP_LATENCY", "USER_ABORT", "INSUFFICIENT_FUNDS", "LIMIT_EXCEEDED"],
            p=fail_probs,
        )
        failure_reason[i] = reason

        # Failed technical requests experience elevated observed latency
        if reason in ("BANK_TIMEOUT", "PSP_LATENCY"):
            lat = int(np.clip(lat * rng.uniform(1.6, 2.7), 1200, 12000))
        latency_ms[i] = lat

        # Retry mechanics & recoverability
        if reason == "PSP_LATENCY":
            if rng.random() < 0.88:
                retry_attempted[i] = 1
                retry_strategy[i] = "PSP_FAILOVER"
                if rng.random() < 0.72:
                    recovered_flag[i] = 1
        elif reason == "BANK_TIMEOUT":
            if rng.random() < 0.82:
                retry_attempted[i] = 1
                strat = "EXPONENTIAL_BACKOFF" if rng.random() < 0.68 else "PSP_FAILOVER"
                retry_strategy[i] = strat
                rec_prob = 0.61 if strat == "EXPONENTIAL_BACKOFF" else 0.54
                if rng.random() < rec_prob:
                    recovered_flag[i] = 1
        elif reason == "USER_ABORT":
            if rng.random() < 0.28:
                retry_attempted[i] = 1
                retry_strategy[i] = "USER_MANUAL_RETRY"
                if rng.random() < 0.35:
                    recovered_flag[i] = 1
        elif reason == "LIMIT_EXCEEDED":
            if rng.random() < 0.18:
                retry_attempted[i] = 1
                retry_strategy[i] = "USER_MANUAL_RETRY"
                if rng.random() < 0.15:
                    recovered_flag[i] = 1
        # INSUFFICIENT_FUNDS: non-recoverable (0% recovery)

    final_status = np.where((initial_status == "SUCCESS") | (recovered_flag == 1), "SUCCESS", "FAILED")

    df = pd.DataFrame({
        "txn_id": [f"TXN-{i + 1:06d}" for i in range(NUM_TXNS)],
        "txn_ts": txn_ts_series.dt.strftime("%Y-%m-%d %H:%M:%S"),
        "txn_date": txn_ts_series.dt.strftime("%Y-%m-%d"),
        "txn_hour": hours,
        "day_of_month": day_of_month,
        "is_salary_window": is_salary_window,
        "is_evening_peak": is_evening_peak,
        "payment_rail": rails,
        "issuing_bank": banks,
        "psp_gateway": gateways,
        "ticket_size_inr": amounts,
        "ticket_size_bucket": ticket_buckets,
        "latency_ms": latency_ms,
        "initial_status": initial_status,
        "failure_reason": failure_reason,
        "retry_attempted": retry_attempted,
        "retry_strategy": retry_strategy,
        "recovered_flag": recovered_flag,
        "final_status": final_status,
    })

    df = df.sort_values("txn_ts").reset_index(drop=True)
    df["txn_id"] = [f"TXN-{i + 1:06d}" for i in range(NUM_TXNS)]

    df.to_csv(out_path / "transactions.csv", index=False)

    db_path = out_path / "payments.db"
    with closing(sqlite3.connect(db_path)) as conn:
        df.to_sql("transactions", conn, if_exists="replace", index=False)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_txn_rail ON transactions(payment_rail);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_txn_bank ON transactions(issuing_bank);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_txn_gw ON transactions(psp_gateway);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_txn_hour ON transactions(txn_hour);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_txn_reason ON transactions(failure_reason);")
        conn.commit()

    return df


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    txns = build_dataset(data_dir, seed=SEED)
    init_sr = (txns["initial_status"] == "SUCCESS").mean() * 100
    final_sr = (txns["final_status"] == "SUCCESS").mean() * 100
    tfr = txns["failure_reason"].isin(["BANK_TIMEOUT", "PSP_LATENCY"]).mean() * 100
    print(f"Generated {len(txns):,} transactions in {data_dir}")
    print(f"Initial SR: {init_sr:.2f}% | Final SR (after retry): {final_sr:.2f}% | Technical Failure Rate: {tfr:.2f}%")

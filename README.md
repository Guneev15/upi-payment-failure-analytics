# 💳 UPI & Digital Payment Failure Root-Cause & Smart Retry Analytics

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://upi-payment-fail-gkxjw4rnm6hmjusyk3tbdm.streamlit.app/)
**Live Demo:** https://upi-payment-fail-gkxjw4rnm6hmjusyk3tbdm.streamlit.app/

A production-style **Fintech & Payments Operations Analytics** project built with **Python 3.12, SQLite, Pandas, Plotly, and Streamlit**.  
It analyzes **36,000 payment transactions** across 60 days to separate **fixable technical failures** (`BANK_TIMEOUT`, `PSP_LATENCY`) from **user/balance failures** (`USER_ABORT`, `INSUFFICIENT_FUNDS`), exposes salary-day & evening bank/gateway congestion, and quantifies GMV saved via **Smart Retry & PSP Auto-Failover**.

---

## 🎯 Business Problem
A single headline "Success Rate" hides millions in recoverable GMV:
- Out of **36,000 attempted payments** worth **₹3.83 Cr** (`₹3,82,74,677.68`), **13.18% fail initially** (Initial SR = **86.82%**), putting **₹51.58 L** (`₹51,58,266.36`) at risk.
- Retrying failed payments blindly (like retrying `INSUFFICIENT_FUNDS`) wastes bank switch quota and annoys users.
- Fintech payment teams must separate **Technical Failure Rate (TFR)** from user drop-offs, isolate slow PSP gateways & overloaded banks, and route technical failures through **Auto-Failover** and **Exponential Backoff**.

---

## 📊 Key Findings (Verified on 36,000 Transactions / 60 Days)

### 1. Executive Payment Funnel KPIs
| Metric | Verified Value |
|---|---:|
| **Total Transactions** | 36,000 |
| **Attempted GMV** | ₹3,82,74,677.68 (~₹3.83 Cr) |
| **Initial Success Rate** | 86.82% |
| **Final Success Rate (After Retries)** | **91.12%** (+4.30 pp lift) |
| **Technical Failure Rate (TFR)** | **7.20%** (`BANK_TIMEOUT` + `PSP_LATENCY`) |
| **User Drop-off Rate (`USER_ABORT`)** | 3.24% |
| **Business / Limit Failure Rate** | 2.74% (`INSUFFICIENT_FUNDS` + `LIMIT_EXCEEDED`) |
| **Observed Recovered GMV** | **₹16,72,672.47** (32.43% of initial failed GMV) |
| **Net Permanently Lost GMV** | ₹34,85,593.89 |

### 2. Payment Rail Breakdown
| Payment Rail | Total Txns | Initial SR % | Final SR % | TFR % | User Drop-off % |
|---|---:|---:|---:|---:|---:|
| **UPI_INTENT** | 15,808 | 87.62% | 91.68% | 7.13% | 2.63% |
| **UPI_COLLECT** | 9,311 | **83.78%** | **88.70%** | 7.60% | **5.89%** |
| **CARD** | 6,513 | 88.10% | 92.14% | 6.73% | 1.84% |
| **WALLET** | 4,368 | 88.46% | 92.70% | 7.33% | 1.88% |

> **Key Insight:** `UPI_COLLECT` experiences more than **2× the user drop-off (5.89%)** of `UPI_INTENT` (2.63%) because switching apps and typing a PIN before expiry creates checkout friction.

### 3. Failure Pareto & Gateway Diagnostics
- **Top 3 Failure Causes (~79.2% of all failures):** `BANK_TIMEOUT` (1,454 txns / 30.64%), `USER_ABORT` (1,165 txns / 24.55%), and `PSP_LATENCY` (1,139 txns / 24.00%).
- **PSP Gateway Bottleneck:** `Gateway_B` runs at **1,798.95 ms avg latency** (P90 **3,142 ms**) with a **16.04% initial failure rate** (vs. `Gateway_A` at **706.87 ms** avg latency and **11.57%** initial failure rate).
- **Salary-Day Congestion (1st–3rd of month):** `SBI` initial failure jumps from **14.71% → 18.10%** during the salary window, and `YES_BANK` records a **6.32%** bank-timeout rate.
- **Smart Retry Policy Simulation (82% PSP Failover, 70% Bank Backoff):** Boosts Final SR to **92.57%** and recovers **₹21,71,770.49** (**+₹4,99,098.02 incremental GMV saved** beyond the observed baseline).

---

## 🏗️ Project Structure
```text
upi-payment-failure-analytics/
├── .streamlit/config.toml        # Dark slate executive theme
├── data/
│   ├── payments.db               # SQLite DB (table: transactions)
│   └── transactions.csv
├── notebooks/
│   └── walkthrough.ipynb         # Executed analytical walkthrough
├── src/
│   ├── __init__.py
│   ├── data_generator.py         # Deterministic (seed=42) fintech generator
│   └── analytics.py              # SQLite queries, Sankey, Pareto & Retry Simulator
├── tests/
│   └── test_core.py              # unittest suite
├── app.py                        # 4-tab Fintech Ops Center dashboard
├── INTERVIEW_GUIDE.md            # Plain-English concepts & interview Q&A
├── requirements.txt
└── README.md
```

---

## 🚀 Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate deterministic SQLite + CSV dataset (seed=42)
python -m src.data_generator

# 3. Run unit tests
python -m unittest discover -s tests -v

# 4. Launch interactive Streamlit dashboard
streamlit run app.py
```

---

## 🖥️ Dashboard Walkthrough (4 Tabs)
1. **Payment Funnel & Sankey Flow:** Interactive Plotly Sankey (`Rail → Failure Category → Retry Outcome`) + Failure Reason Pareto with cumulative % curve.
2. **Bank & PSP Reliability Matrix:** Issuing Bank × Hour failure heatmap + PSP Gateway latency vs. failure bubble chart + Salary-window vs. Normal-day comparison.
3. **Smart Retry GMV Recovery Simulator:** Toggles and sliders for PSP Auto-Failover & Exponential Backoff showing live Final SR lift and incremental GMV saved.
4. **SQL Explorer & Plain-English Guide:** Execute real analytical SQL queries against `data/payments.db` alongside plain-English explanations of TFR, Sankey, and retry economics.

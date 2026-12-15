# 🎓 Plain-English Concept & Interview Guide — UPI Payment Failure Analytics

Written in plain, jargon-free English so any fresher can explain **payment funnels, TFR, Sankey diagrams, SQL queries, and retry economics** cleanly in an interview.

---

## 1. Plain-English Core Concepts

### What is Technical Failure Rate (TFR) vs. Total Failure Rate?
Suppose 100 customers try to pay and 13 fail:
- **Total Failure Rate (13.18%):** Everyone who didn't pay on the first try.
- **Technical Failure Rate (TFR = 7.20%):** Only failures caused by broken/slow tech—either the **Bank server timed out (`BANK_TIMEOUT`)** or the **Payment Gateway lagged (`PSP_LATENCY`)**.
- **Why separate TFR?** If a customer has no money (`INSUFFICIENT_FUNDS`, 905 txns, 0% recoverable) or closed the app (`USER_ABORT`), engineers cannot "fix" that in backend code. **TFR measures only the failures engineering & routing can actually rescue.**

### What is a Sankey Diagram?
A **Sankey diagram** shows *flow* from left to right where the **thickness of each ribbon equals the number of transactions**:
1. **Left (`Payment Rail`):** Where the failure started (`UPI_INTENT`, `UPI_COLLECT`, `CARD`, `WALLET`).
2. **Middle (`Failure Category`):** Why it failed (`BANK_TIMEOUT`, `PSP_LATENCY`, `USER_ABORT`, `INSUFFICIENT_FUNDS`, `LIMIT_EXCEEDED`).
3. **Right (`Retry Outcome`):** Whether it became **Recovered (Retry Success)** or **Permanently Lost**.

One glance shows that thick green recovery ribbons flow out of `PSP_LATENCY` and `BANK_TIMEOUT`, while `INSUFFICIENT_FUNDS` flows 100% into red **Permanently Lost**.

### What are PSP Auto-Failover & Exponential Backoff?
- **PSP Auto-Failover:** Think of payment gateways (`Gateway_A`, `Gateway_B`, `Gateway_C`) like highway toll lanes. In our data, `Gateway_B` averages **1,799 ms** latency and **16.04%** failures, while `Gateway_A` averages **707 ms** and **11.57%** failures. Auto-failover detects a `PSP_LATENCY` failure on `Gateway_B` and automatically re-routes the retry through `Gateway_A`.
- **Exponential Backoff:** When a bank switch (`SBI`, `YES_BANK`) is briefly jammed during evening rush hour (7–10 PM) or salary days (1st–3rd), retrying 1 millisecond later hits the same jam. Waiting 2 seconds, then 5 seconds lets the spike clear cleanly.

### Why Retry Economics Matter
Retrying *every* failed payment hurts conversion and risks bank throttling. Smart retry engines check `failure_reason` first:
- **Never retry** `INSUFFICIENT_FUNDS` (0% chance of success).
- **Always auto-retry** `PSP_LATENCY` (64.97% already recovered in baseline; up to **82%** in our simulator) and `BANK_TIMEOUT` (47.32% in baseline; up to **70%** with smart backoff).

---

## 2. How the SQLite Queries Work (Simple Walkthrough)
In `src/analytics.py`, SQLite does the heavy lifting with `CASE WHEN` conditional aggregations:
```sql
ROUND(AVG(CASE WHEN failure_reason IN ('BANK_TIMEOUT', 'PSP_LATENCY') THEN 1.0 ELSE 0.0 END) * 100.0, 2) AS tfr_pct
```
- Assigning `1.0` when true and `0.0` when false lets `AVG(...) * 100.0` compute exact percentages in a single table scan!
- `SUM(CASE WHEN recovered_flag = 1 THEN ticket_size_inr ELSE 0.0 END)` sums the exact rupee GMV saved by retries.
- All sidebar filters use parameterized `?` SQL bindings (`WHERE payment_rail IN (?, ...)`).

---

## 3. Top 5 Interview Questions & Crisp Answers

**Q1: Why does `UPI_COLLECT` have a lower success rate (83.78%) than `UPI_INTENT` (87.62%)?**  
> *"Because `UPI_COLLECT` has a 5.89% user drop-off rate—more than double `UPI_INTENT`'s 2.63%. Collect forces users to wait for a notification, switch apps, and enter their PIN before timeout. Switching checkout defaults from Collect to Intent immediately cuts user aborts."*

**Q2: Which gateway is hurting conversion the most and what is your proof?**  
> *"`Gateway_B`. Its average latency is 1,798.95 ms (P90 3,142 ms) versus 706.87 ms on `Gateway_A`. That latency directly drives a 5.95% `PSP_LATENCY` failure rate and 16.04% total initial failure rate on `Gateway_B`."*

**Q3: Why did you include `is_salary_window` (1st–3rd of the month)?**  
> *"In Indian fintech, salary credits trigger massive bill-pay and UPI bursts on the 1st–3rd. In our dataset, `SBI` initial failure jumps from 14.71% on normal days to 18.10% during the salary window. Knowing this lets ops pre-shift traffic away from congested bank/PSP routes during 7–10 PM on salary days."*

**Q4: How much extra GMV does your Smart Retry Simulator recover?**  
> *"Raising `PSP_LATENCY` auto-failover recovery to 82% and `BANK_TIMEOUT` backoff recovery to 70% lifts Final Success Rate from 91.12% to 92.57% and increases recovered GMV from ₹16.73 L to ₹21.72 L—an incremental ₹4,99,098 saved over 60 days without touching `INSUFFICIENT_FUNDS`."*

**Q5: How do you test data pipelines like this before shipping?**  
> *"We enforce invariants in `unittest`: `INSUFFICIENT_FUNDS` must always have 0 recovered flags, `final_status` must strictly equal `(initial_status == 'SUCCESS') OR (recovered_flag == 1)`, Sankey link sums must remain consistent, and `Gateway_B` must surface as the latency outlier."*

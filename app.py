"""Streamlit Executive Fintech Ops Center: UPI & Digital Payment Failure Analytics."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.analytics import (
    SQL_BANK_CONGESTION,
    SQL_FAILURE_PARETO,
    SQL_PSP_RELIABILITY,
    SQL_RAIL_SUMMARY,
    compute_bank_hour_failure_matrix,
    compute_failure_pareto,
    compute_payment_kpis,
    compute_psp_reliability,
    compute_sankey_flow,
    load_filtered_transactions,
    run_sql_query,
    simulate_smart_retry,
)
from src.data_generator import build_dataset

APP_ROOT = Path(__file__).resolve().parent
DATA_DIR = APP_ROOT / "data"
DB_PATH = DATA_DIR / "payments.db"

st.set_page_config(
    page_title="UPI & Payment Failure Recovery Ops Center",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }
    .hero-banner {
        background: linear-gradient(135deg, #111827 0%, #0F172A 60%, #172554 100%);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 0.94rem;
        color: #94A3B8;
        margin: 0;
    }
    .kpi-card {
        background: linear-gradient(180deg, #111827 0%, #0F172A 100%);
        border: 1px solid #1E293B;
        border-top: 3px solid #38BDF8;
        border-radius: 12px;
        padding: 0.95rem 1.05rem;
        box-shadow: 0 4px 16px rgba(2, 6, 23, 0.45);
    }
    .kpi-card.warn {
        border-top-color: #F59E0B;
    }
    .kpi-card.danger {
        border-top-color: #F43F5E;
    }
    .kpi-card.success {
        border-top-color: #10B981;
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.35rem;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.62rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.15;
    }
    .kpi-delta {
        font-size: 0.80rem;
        color: #CBD5E1;
        margin-top: 0.32rem;
    }
    .insight-box {
        background-color: #111827;
        border-left: 4px solid #38BDF8;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        margin: 0.6rem 0 1rem 0;
        color: #E2E8F0;
        font-size: 0.91rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#0F172A",
    font=dict(color="#F8FAFC", family="sans-serif"),
    margin=dict(l=40, r=25, t=50, b=40),
)


def ensure_data_ready() -> None:
    if not DB_PATH.exists():
        build_dataset(DATA_DIR)


@st.cache_data(ttl=300)
def get_filter_options():
    df = load_filtered_transactions(DB_PATH)
    rails = sorted(df["payment_rail"].unique().tolist())
    banks = sorted(df["issuing_bank"].unique().tolist())
    gateways = sorted(df["psp_gateway"].unique().tolist())
    buckets = ["Micro (<₹200)", "Small (₹200-₹1k)", "Medium (₹1k-₹5k)", "High (>₹5k)"]
    return rails, banks, gateways, buckets


@st.cache_data(ttl=300)
def get_transactions(
    rails: tuple[str, ...],
    banks: tuple[str, ...],
    gateways: tuple[str, ...],
    buckets: tuple[str, ...],
) -> pd.DataFrame:
    return load_filtered_transactions(
        DB_PATH,
        rails=list(rails) if rails else None,
        banks=list(banks) if banks else None,
        gateways=list(gateways) if gateways else None,
        ticket_buckets=list(buckets) if buckets else None,
    )


def render_kpi_card(label: str, value: str, delta: str, variant: str = "") -> None:
    css_class = f"kpi-card {variant}".strip()
    st.markdown(
        f"""
        <div class="{css_class}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-delta">{delta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_inr(amount: float) -> str:
    if amount >= 1e7:
        return f"₹{amount / 1e7:.2f} Cr"
    if amount >= 1e5:
        return f"₹{amount / 1e5:.2f} L"
    return f"₹{amount:,.0f}"


def main() -> None:
    ensure_data_ready()
    all_rails, all_banks, all_gateways, all_buckets = get_filter_options()

    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">💳 UPI & Digital Payment Failure Root-Cause & Smart Retry Ops Center</div>
            <div class="hero-subtitle">
                36,000 payment telemetry events across UPI Intent, UPI Collect, Cards & Wallets — diagnosing bank timeouts,
                PSP latency spikes, and smart retry GMV recovery.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar Filters
    st.sidebar.header("🎛️ Payment Telemetry Filters")
    selected_rails = st.sidebar.multiselect("Payment Rail", all_rails, default=all_rails)
    selected_banks = st.sidebar.multiselect("Issuing Bank", all_banks, default=all_banks)
    selected_gateways = st.sidebar.multiselect("PSP Gateway", all_gateways, default=all_gateways)
    selected_buckets = st.sidebar.multiselect("Ticket Size Bucket", all_buckets, default=all_buckets)

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "**Technical Failures:** `BANK_TIMEOUT`, `PSP_LATENCY`\n\n"
        "**Non-Recoverable:** `INSUFFICIENT_FUNDS`\n\n"
        "**Database:** `data/payments.db` (SQLite)"
    )

    if not selected_rails or not selected_banks or not selected_gateways or not selected_buckets:
        st.warning("Please select at least one option in every sidebar filter to analyze payments.")
        return

    txns_df = get_transactions(
        tuple(selected_rails),
        tuple(selected_banks),
        tuple(selected_gateways),
        tuple(selected_buckets),
    )
    if txns_df.empty:
        st.warning("No transactions match the selected filters.")
        return

    kpis = compute_payment_kpis(txns_df)

    # KPI Strip
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card(
            "Final Success Rate",
            f"{kpis['final_sr_pct']:.2f}%",
            f"Initial: {kpis['initial_sr_pct']:.2f}% (+{kpis['sr_lift_pp']:.2f} pp retry lift)",
            "success",
        )
    with c2:
        render_kpi_card(
            "Technical Failure (TFR)",
            f"{kpis['technical_failure_rate_pct']:.2f}%",
            "Bank Timeout + PSP Latency",
            "warn" if kpis["technical_failure_rate_pct"] > 5 else "success",
        )
    with c3:
        render_kpi_card(
            "User Drop-off Rate",
            f"{kpis['user_dropoff_rate_pct']:.2f}%",
            f"Business/Limit Fails: {kpis['business_failure_rate_pct']:.2f}%",
            "warn",
        )
    with c4:
        render_kpi_card(
            "Recovered GMV (Retries)",
            format_inr(kpis["recovered_gmv_inr"]),
            f"{kpis['gmv_recovery_rate_pct']:.1f}% of failed GMV saved",
            "success",
        )
    with c5:
        render_kpi_card(
            "Net Lost GMV",
            format_inr(kpis["net_lost_gmv_inr"]),
            f"From {kpis['total_txns']:,} total txns",
            "danger",
        )

    st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "🔀 Payment Funnel & Sankey Flow",
        "🏦 Bank & PSP Reliability Matrix",
        "🚀 Smart Retry GMV Recovery Simulator",
        "🗄️ SQL Explorer & Plain-English Guide",
    ])

    # ---------------- TAB 1: Payment Funnel & Sankey Flow ----------------
    with tab1:
        st.subheader("Failed Payment Flow: Payment Rail → Failure Category → Retry Outcome")
        nodes, sources, targets, values, link_colors, _ = compute_sankey_flow(txns_df)
        if nodes:
            node_colors = []
            for n in nodes:
                if n == "Recovered (Retry Success)":
                    node_colors.append("#10B981")
                elif n == "Permanently Lost":
                    node_colors.append("#F43F5E")
                elif n in ("BANK_TIMEOUT", "PSP_LATENCY"):
                    node_colors.append("#F59E0B")
                elif n in ("USER_ABORT", "INSUFFICIENT_FUNDS", "LIMIT_EXCEEDED"):
                    node_colors.append("#94A3B8")
                else:
                    node_colors.append("#38BDF8")

            sankey_fig = go.Figure(
                go.Sankey(
                    node=dict(
                        pad=16,
                        thickness=20,
                        line=dict(color="#0F172A", width=1),
                        label=nodes,
                        color=node_colors,
                    ),
                    link=dict(
                        source=sources,
                        target=targets,
                        value=values,
                        color=link_colors,
                    ),
                )
            )
            sankey_fig.update_layout(**PLOTLY_LAYOUT, height=430)
            st.plotly_chart(sankey_fig, use_container_width=True)

        pareto_df = compute_failure_pareto(txns_df)
        if not pareto_df.empty:
            st.subheader("Failure Reason Pareto (Volume & Cumulative %)")
            pareto_fig = make_subplots(specs=[[{"secondary_y": True}]])
            pareto_fig.add_trace(
                go.Bar(
                    x=pareto_df["failure_reason"],
                    y=pareto_df["failed_txns"],
                    name="Failed Transactions",
                    marker_color="#38BDF8",
                    text=pareto_df["failed_txns"],
                    textposition="outside",
                ),
                secondary_y=False,
            )
            pareto_fig.add_trace(
                go.Scatter(
                    x=pareto_df["failure_reason"],
                    y=pareto_df["cumulative_pct"],
                    name="Cumulative %",
                    mode="lines+markers",
                    line=dict(color="#F59E0B", width=3),
                    marker=dict(size=8),
                ),
                secondary_y=True,
            )
            pareto_fig.update_layout(**PLOTLY_LAYOUT, height=360, legend_title="")
            pareto_fig.update_yaxes(title_text="Failed Txns", secondary_y=False)
            pareto_fig.update_yaxes(title_text="Cumulative %", range=[0, 108], secondary_y=True)
            st.plotly_chart(pareto_fig, use_container_width=True)

    # ---------------- TAB 2: Bank & PSP Reliability Matrix ----------------
    with tab2:
        st.subheader("Issuing Bank × Hour Initial Failure Rate (%)")
        st.markdown(
            "<div class='insight-box'>"
            "Watch evening checkout hours (<b>19:00–22:00</b>) where bank switch congestion spikes timeout rates "
            "(especially <b>SBI</b> and <b>YES_BANK</b>)."
            "</div>",
            unsafe_allow_html=True,
        )
        bank_matrix = compute_bank_hour_failure_matrix(txns_df)
        hm_fig = px.imshow(
            bank_matrix,
            labels=dict(x="Hour of Day (0–23)", y="Issuing Bank", color="Failure %"),
            x=[f"{h:02d}:00" for h in bank_matrix.columns],
            y=bank_matrix.index.tolist(),
            color_continuous_scale=["#0F172A", "#0284C7", "#F59E0B", "#EF4444"],
            aspect="auto",
            text_auto=".0f",
        )
        hm_fig.update_layout(**PLOTLY_LAYOUT, height=360)
        st.plotly_chart(hm_fig, use_container_width=True)

        col_b1, col_b2 = st.columns(2)
        with col_b1:
            st.subheader("PSP Gateway: Avg Latency vs. Failure Rate")
            psp_df = compute_psp_reliability(txns_df)
            psp_fig = px.scatter(
                psp_df,
                x="avg_latency_ms",
                y="initial_failure_pct",
                size="total_txns",
                color="psp_gateway",
                text="psp_gateway",
                hover_data=["p90_latency_ms", "psp_latency_fail_pct"],
                color_discrete_sequence=["#F43F5E", "#38BDF8", "#10B981"],
            )
            psp_fig.update_traces(textposition="top center")
            psp_fig.update_layout(
                **PLOTLY_LAYOUT,
                height=340,
                xaxis_title="Average Gateway Latency (ms)",
                yaxis_title="Initial Failure Rate (%)",
                showlegend=False,
            )
            st.plotly_chart(psp_fig, use_container_width=True)

        with col_b2:
            st.subheader("Salary Window (1st–3rd) vs. Normal Days Failure %")
            sal_df = (
                txns_df.assign(
                    period=txns_df["is_salary_window"].map({1: "Salary Window (1st–3rd)", 0: "Normal Days (4th–31st)"}),
                    is_fail=(txns_df["initial_status"] == "FAILED").astype(float) * 100.0,
                )
                .groupby(["issuing_bank", "period"], as_index=False)
                .agg(failure_rate_pct=("is_fail", "mean"))
            )
            sal_fig = px.bar(
                sal_df,
                x="issuing_bank",
                y="failure_rate_pct",
                color="period",
                barmode="group",
                text_auto=".1f",
                color_discrete_map={
                    "Salary Window (1st–3rd)": "#F43F5E",
                    "Normal Days (4th–31st)": "#38BDF8",
                },
            )
            sal_fig.update_layout(
                **PLOTLY_LAYOUT,
                height=340,
                xaxis_title="Issuing Bank",
                yaxis_title="Initial Failure Rate (%)",
                legend_title="",
            )
            st.plotly_chart(sal_fig, use_container_width=True)

    # ---------------- TAB 3: Smart Retry GMV Recovery Simulator ----------------
    with tab3:
        st.subheader("🚀 Smart Retry Policy Simulator (PSP Auto-Failover & Exponential Backoff)")
        st.write(
            "Configure automated recovery policies for **technical failures** (`PSP_LATENCY` and `BANK_TIMEOUT`). "
            "Note that `INSUFFICIENT_FUNDS` stays at 0% recovery because retries cannot manufacture account balance."
        )

        sc1, sc2, sc3 = st.columns([1.2, 1.2, 0.9])
        with sc1:
            enable_failover = st.toggle("Enable Auto-Failover PSP Routing", value=True)
            failover_rate = st.slider(
                "PSP Failover Recovery Rate (% on PSP_LATENCY)",
                min_value=0,
                max_value=95,
                value=82 if enable_failover else 0,
                step=5,
                disabled=not enable_failover,
            )
        with sc2:
            enable_backoff = st.toggle("Enable Smart Exponential Backoff", value=True)
            backoff_rate = st.slider(
                "Backoff Retry Recovery Rate (% on BANK_TIMEOUT)",
                min_value=0,
                max_value=90,
                value=70 if enable_backoff else 0,
                step=5,
                disabled=not enable_backoff,
            )
        with sc3:
            st.info(
                "**Policy Rules:**\n"
                "- `PSP_LATENCY` → Auto-switch to Gateway_A\n"
                "- `BANK_TIMEOUT` → Backoff 2s / 5s retry\n"
                "- `INSUFFICIENT_FUNDS` → 0% (Never retried)"
            )

        eff_failover = failover_rate if enable_failover else 0
        eff_backoff = backoff_rate if enable_backoff else 0
        sim = simulate_smart_retry(txns_df, failover_recovery_rate=eff_failover, backoff_recovery_rate=eff_backoff)

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card(
                "Simulated Recovered GMV",
                format_inr(sim["simulated_recovered_gmv_inr"]),
                f"Baseline was {format_inr(sim['baseline_recovered_gmv_inr'])}",
                "success",
            )
        with k2:
            inc = sim["incremental_gmv_saved_inr"]
            variant = "success" if inc >= 0 else "warn"
            render_kpi_card(
                "Incremental GMV Uplift",
                f"{'+' if inc >= 0 else ''}{format_inr(inc)}",
                f"Vs. current observed retry policy",
                variant,
            )
        with k3:
            render_kpi_card(
                "Simulated Final SR",
                f"{sim['simulated_final_sr_pct']:.2f}%",
                f"Initial SR: {sim['baseline_initial_sr_pct']:.2f}% | Current Final: {sim['baseline_final_sr_pct']:.2f}%",
                "success",
            )
        with k4:
            render_kpi_card(
                "Recovered Transactions",
                f"{sim['simulated_recovered_txns']:,}",
                f"Baseline: {sim['baseline_recovered_txns']:,} txns",
                "success",
            )

        rec_breakdown = pd.DataFrame({
            "Component": ["PSP Auto-Failover (PSP_LATENCY)", "Smart Backoff (BANK_TIMEOUT)", "Manual User Retries (Non-Tech)"],
            "Recovered GMV (INR)": [
                sim["psp_failover_gmv_inr"],
                sim["bank_backoff_gmv_inr"],
                sim["non_tech_recovered_gmv_inr"],
            ],
        })
        sim_bar = px.bar(
            rec_breakdown,
            x="Component",
            y="Recovered GMV (INR)",
            color="Component",
            text_auto=".3s",
            color_discrete_sequence=["#38BDF8", "#10B981", "#94A3B8"],
        )
        sim_bar.update_layout(**PLOTLY_LAYOUT, height=340, showlegend=False, xaxis_title="", yaxis_title="Recovered GMV (₹)")
        st.plotly_chart(sim_bar, use_container_width=True)

    # ---------------- TAB 4: SQL Explorer & Plain-English Guide ----------------
    with tab4:
        st.subheader("🗄️ Live SQLite Query Explorer")
        query_map = {
            "1. Payment Rail Funnel & TFR Summary": SQL_RAIL_SUMMARY,
            "2. PSP Gateway Latency & Reliability": SQL_PSP_RELIABILITY,
            "3. Issuing Bank Salary-Day Congestion": SQL_BANK_CONGESTION,
            "4. Failure Reason Pareto & Recovery": SQL_FAILURE_PARETO,
        }
        chosen_q = st.selectbox("Select an analytical SQL query to inspect & execute against `data/payments.db`:", list(query_map.keys()))
        sql_text = query_map[chosen_q].strip()
        q1, q2 = st.columns([1.05, 1.15])
        with q1:
            st.code(sql_text, language="sql")
        with q2:
            result_df = run_sql_query(DB_PATH, sql_text)
            st.dataframe(result_df, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.subheader("📘 Plain-English Guide: TFR, Sankey Flows & Retry Economics")
        g1, g2, g3 = st.columns(3)
        with g1:
            st.markdown(
                """
                **What is Technical Failure Rate (TFR)?**
                - Not all failed payments are the platform's fault!
                - If a customer has ₹0 in their account (`INSUFFICIENT_FUNDS`), no engineering fix can make it succeed.
                - **TFR** isolates failures caused by tech infrastructure (`BANK_TIMEOUT` + `PSP_LATENCY`) so engineering teams focus only on *fixable* drops.
                """
            )
        with g2:
            st.markdown(
                """
                **How to read the Sankey Diagram:**
                - **Left:** Payment method (`UPI_INTENT`, `UPI_COLLECT`, etc.)
                - **Middle:** Exact reason the transaction failed
                - **Right:** Did a smart retry save the order (`Recovered`), or was revenue `Permanently Lost`?
                - Thicker bands = bigger transaction volumes to prioritize.
                """
            )
        with g3:
            st.markdown(
                """
                **Why Smart Retry Economics Matter:**
                - Retrying `INSUFFICIENT_FUNDS` wastes compute and annoys banks.
                - Routing `PSP_LATENCY` failures automatically to a healthy backup gateway (**PSP Auto-Failover**) or retrying `BANK_TIMEOUT` with **Exponential Backoff** rescues **60–80%+** of lost technical GMV cleanly!
                """
            )


if __name__ == "__main__":
    main()

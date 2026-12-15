"""Streamlit Dashboard: UPI Payment Failure Analysis."""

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
    page_title="UPI Payment Analysis",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #FFFFFF;
        color: #111827;
    }
    section[data-testid="stSidebar"] {
        background-color: #F9FAFB;
        border-right: 1px solid #E5E7EB;
    }
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
        max-width: 1220px;
    }
    .page-header {
        padding-bottom: 0.9rem;
        margin-bottom: 1.15rem;
        border-bottom: 1px solid #E5E7EB;
    }
    .page-header h1 {
        font-size: 1.6rem;
        font-weight: 600;
        color: #111827;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.02em;
        line-height: 1.25;
    }
    .page-header p {
        font-size: 0.92rem;
        color: #6B7280;
        margin: 0;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] {
        display: flex;
        flex-direction: row;
        gap: 1.75rem;
        border-bottom: 1px solid #E5E7EB;
        padding-bottom: 0;
        margin-bottom: 1.35rem;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label {
        margin: 0 !important;
        padding: 0.5rem 0.1rem 0.65rem 0.1rem !important;
        border-bottom: 2px solid transparent;
        margin-bottom: -1px !important;
        cursor: pointer;
        transition: color 0.15s ease, border-color 0.15s ease;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label > div:first-child {
        display: none !important;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label p {
        font-size: 0.92rem !important;
        font-weight: 500 !important;
        color: #6B7280 !important;
        margin: 0 !important;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label:hover p {
        color: #111827 !important;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {
        border-bottom: 2px solid #2563EB !important;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) p {
        color: #111827 !important;
        font-weight: 600 !important;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 0.9rem 1rem;
    }
    .kpi-label {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #6B7280;
        margin-bottom: 0.35rem;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.52rem;
        font-weight: 600;
        color: #111827;
        line-height: 1.2;
        font-variant-numeric: tabular-nums;
    }
    .kpi-delta {
        font-size: 0.80rem;
        color: #6B7280;
        margin-top: 0.35rem;
        font-variant-numeric: tabular-nums;
    }
    .kpi-delta.danger {
        color: #DC2626;
    }
    .kpi-delta.success {
        color: #059669;
    }
    .kpi-delta.accent {
        color: #2563EB;
    }
    .note-callout {
        background-color: #F9FAFB;
        border: 1px solid #E5E7EB;
        border-left: 3px solid #2563EB;
        border-radius: 6px;
        padding: 0.8rem 1rem;
        margin: 0.5rem 0 1.1rem 0;
        color: #374151;
        font-size: 0.9rem;
    }
    .section-heading {
        font-size: 1.05rem;
        font-weight: 600;
        color: #111827;
        margin: 0.25rem 0 0.65rem 0;
    }
    .spacer-md {
        height: 1.1rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    template="plotly_white",
    paper_bgcolor="#FFFFFF",
    plot_bgcolor="#FFFFFF",
    font=dict(color="#111827", family="sans-serif", size=12),
    margin=dict(l=40, r=24, t=40, b=40),
    xaxis=dict(showgrid=False, linecolor="#E5E7EB", tickfont=dict(color="#6B7280")),
    yaxis=dict(gridcolor="#F3F4F6", zerolinecolor="#E5E7EB", tickfont=dict(color="#6B7280")),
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


def render_kpi_card(label: str, value: str, delta: str, delta_tone: str = "") -> None:
    delta_cls = f"kpi-delta {delta_tone}".strip()
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="{delta_cls}">{delta}</div>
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
        <div class="page-header">
            <h1>UPI Payment Failure Analysis</h1>
            <p>36,000 payment events across UPI Intent, UPI Collect, Cards, and Wallets diagnosing bank timeouts, PSP latency, and retry recovery.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar Filters
    st.sidebar.header("Filters")
    selected_rails = st.sidebar.multiselect("Payment Rail", all_rails, default=all_rails)
    selected_banks = st.sidebar.multiselect("Issuing Bank", all_banks, default=all_banks)
    selected_gateways = st.sidebar.multiselect("PSP Gateway", all_gateways, default=all_gateways)
    selected_buckets = st.sidebar.multiselect("Ticket Size Bucket", all_buckets, default=all_buckets)

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Technical Failures: `BANK_TIMEOUT`, `PSP_LATENCY`\n\n"
        "Non-Recoverable: `INSUFFICIENT_FUNDS`\n\n"
        "Source: `data/payments.db`"
    )

    if not selected_rails or not selected_banks or not selected_gateways or not selected_buckets:
        st.warning("Select at least one option in every sidebar filter to view results.")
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

    # Top Navigation (renders only the active view)
    active_view = st.radio(
        "Navigation",
        ["Overview", "Bank & PSP", "Retry Simulator", "Notes"],
        horizontal=True,
        label_visibility="collapsed",
    )

    kpis = compute_payment_kpis(txns_df)

    # KPI Strip
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card(
            "Final Success Rate",
            f"{kpis['final_sr_pct']:.2f}%",
            f"Initial: {kpis['initial_sr_pct']:.2f}% (+{kpis['sr_lift_pp']:.2f} pp lift)",
            "success",
        )
    with c2:
        render_kpi_card(
            "Technical Failure (TFR)",
            f"{kpis['technical_failure_rate_pct']:.2f}%",
            "Bank Timeout + PSP Latency",
            "danger" if kpis["technical_failure_rate_pct"] > 5 else "",
        )
    with c3:
        render_kpi_card(
            "User Drop-off Rate",
            f"{kpis['user_dropoff_rate_pct']:.2f}%",
            f"Business/Limit: {kpis['business_failure_rate_pct']:.2f}%",
        )
    with c4:
        render_kpi_card(
            "Recovered GMV (Retries)",
            format_inr(kpis["recovered_gmv_inr"]),
            f"{kpis['gmv_recovery_rate_pct']:.1f}% of failed GMV",
            "success",
        )
    with c5:
        render_kpi_card(
            "Net Lost GMV",
            format_inr(kpis["net_lost_gmv_inr"]),
            f"From {kpis['total_txns']:,} total txns",
            "danger",
        )

    st.markdown("<div class='spacer-md'></div>", unsafe_allow_html=True)

    # ---------------- VIEW 1: Overview ----------------
    if active_view == "Overview":
        st.markdown(
            "<div class='section-heading'>Failed Payment Flow: Payment Rail -> Failure Category -> Retry Outcome</div>",
            unsafe_allow_html=True,
        )
        nodes, sources, targets, values, link_colors, _ = compute_sankey_flow(txns_df)
        if nodes:
            node_colors = []
            for n in nodes:
                if n == "Recovered (Retry Success)":
                    node_colors.append("#059669")
                elif n == "Permanently Lost":
                    node_colors.append("#DC2626")
                elif n in ("BANK_TIMEOUT", "PSP_LATENCY"):
                    node_colors.append("#2563EB")
                elif n in ("USER_ABORT", "INSUFFICIENT_FUNDS", "LIMIT_EXCEEDED"):
                    node_colors.append("#94A3B8")
                else:
                    node_colors.append("#1F2937")

            clean_link_colors = []
            for c in link_colors:
                if "16, 185, 129" in c:
                    clean_link_colors.append("rgba(5, 150, 105, 0.28)")
                elif "244, 63, 94" in c:
                    clean_link_colors.append("rgba(220, 38, 38, 0.24)")
                else:
                    clean_link_colors.append("rgba(148, 163, 184, 0.30)")

            sankey_fig = go.Figure(
                go.Sankey(
                    node=dict(
                        pad=16,
                        thickness=18,
                        line=dict(color="#E5E7EB", width=1),
                        label=nodes,
                        color=node_colors,
                    ),
                    link=dict(
                        source=sources,
                        target=targets,
                        value=values,
                        color=clean_link_colors,
                    ),
                )
            )
            sankey_fig.update_layout(
                template="plotly_white",
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                font=dict(color="#111827", family="sans-serif", size=12),
                margin=dict(l=16, r=16, t=20, b=20),
                height=410,
            )
            st.plotly_chart(sankey_fig, use_container_width=True)

        pareto_df = compute_failure_pareto(txns_df)
        if not pareto_df.empty:
            st.markdown("<div class='spacer-md'></div>", unsafe_allow_html=True)
            st.markdown("<div class='section-heading'>Failure Reason Pareto (Volume & Cumulative %)</div>", unsafe_allow_html=True)
            pareto_fig = make_subplots(specs=[[{"secondary_y": True}]])
            pareto_fig.add_trace(
                go.Bar(
                    x=pareto_df["failure_reason"],
                    y=pareto_df["failed_txns"],
                    name="Failed Transactions",
                    marker_color="#1F2937",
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
                    line=dict(color="#2563EB", width=2.5),
                    marker=dict(size=7, color="#2563EB"),
                ),
                secondary_y=True,
            )
            pareto_fig.update_layout(
                template="plotly_white",
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                font=dict(color="#111827", family="sans-serif", size=12),
                margin=dict(l=40, r=24, t=40, b=40),
                height=360,
                legend_title="",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            pareto_fig.update_xaxes(showgrid=False, linecolor="#E5E7EB", tickfont=dict(color="#6B7280"))
            pareto_fig.update_yaxes(
                title_text="Failed Txns",
                gridcolor="#F3F4F6",
                zerolinecolor="#E5E7EB",
                tickfont=dict(color="#6B7280"),
                secondary_y=False,
            )
            pareto_fig.update_yaxes(
                title_text="Cumulative %",
                range=[0, 108],
                showgrid=False,
                tickfont=dict(color="#6B7280"),
                secondary_y=True,
            )
            st.plotly_chart(pareto_fig, use_container_width=True)

    # ---------------- VIEW 2: Bank & PSP ----------------
    elif active_view == "Bank & PSP":
        st.markdown("<div class='section-heading'>Issuing Bank x Hour Initial Failure Rate (%)</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='note-callout'>"
            "Evening checkout hours (<strong>19:00-22:00</strong>) drive elevated bank switch congestion and timeout spikes, "
            "most visibly for <strong>SBI</strong> and <strong>YES_BANK</strong>."
            "</div>",
            unsafe_allow_html=True,
        )
        bank_matrix = compute_bank_hour_failure_matrix(txns_df)
        hm_fig = px.imshow(
            bank_matrix,
            labels=dict(x="Hour of Day (00-23)", y="Issuing Bank", color="Failure %"),
            x=[f"{h:02d}:00" for h in bank_matrix.columns],
            y=bank_matrix.index.tolist(),
            color_continuous_scale=["#F9FAFB", "#DBEAFE", "#2563EB", "#DC2626"],
            aspect="auto",
            text_auto=".0f",
        )
        hm_fig.update_layout(
            template="plotly_white",
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(color="#111827", family="sans-serif", size=12),
            margin=dict(l=40, r=24, t=24, b=40),
            height=350,
        )
        st.plotly_chart(hm_fig, use_container_width=True)

        st.markdown("<div class='spacer-md'></div>", unsafe_allow_html=True)
        col_b1, col_b2 = st.columns(2, gap="large")
        with col_b1:
            st.markdown("<div class='section-heading'>PSP Gateway: Avg Latency vs. Failure Rate</div>", unsafe_allow_html=True)
            psp_df = compute_psp_reliability(txns_df)
            psp_fig = px.scatter(
                psp_df,
                x="avg_latency_ms",
                y="initial_failure_pct",
                size="total_txns",
                color="psp_gateway",
                text="psp_gateway",
                hover_data=["p90_latency_ms", "psp_latency_fail_pct"],
                color_discrete_map={
                    "Gateway_A": "#2563EB",
                    "Gateway_B": "#DC2626",
                    "Gateway_C": "#94A3B8",
                },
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
            st.markdown("<div class='section-heading'>Salary Window (1st-3rd) vs. Normal Days Failure %</div>", unsafe_allow_html=True)
            sal_df = (
                txns_df.assign(
                    period=txns_df["is_salary_window"].map({1: "Salary Window (1st-3rd)", 0: "Normal Days (4th-31st)"}),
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
                    "Salary Window (1st-3rd)": "#2563EB",
                    "Normal Days (4th-31st)": "#94A3B8",
                },
            )
            sal_fig.update_layout(
                **PLOTLY_LAYOUT,
                height=340,
                xaxis_title="Issuing Bank",
                yaxis_title="Initial Failure Rate (%)",
                legend_title="",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(sal_fig, use_container_width=True)

    # ---------------- VIEW 3: Retry Simulator ----------------
    elif active_view == "Retry Simulator":
        st.markdown(
            "<div class='section-heading'>Smart Retry Policy Simulator (PSP Auto-Failover & Exponential Backoff)</div>",
            unsafe_allow_html=True,
        )
        st.caption(
            "Configure automated recovery policies for technical failures (PSP_LATENCY and BANK_TIMEOUT). "
            "INSUFFICIENT_FUNDS remains at 0% recovery because retries cannot resolve balance shortfalls."
        )

        sc1, sc2, sc3 = st.columns([1.2, 1.2, 0.9], gap="large")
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
            st.markdown(
                "<div class='note-callout' style='margin-top:0;'>"
                "<strong>Policy Rules</strong><br>"
                "<code>PSP_LATENCY</code> -> Switch to Gateway_A<br>"
                "<code>BANK_TIMEOUT</code> -> Backoff 2s / 5s retry<br>"
                "<code>INSUFFICIENT_FUNDS</code> -> 0% (Skip retry)"
                "</div>",
                unsafe_allow_html=True,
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
            tone = "success" if inc >= 0 else "danger"
            render_kpi_card(
                "Incremental GMV Uplift",
                f"{'+' if inc >= 0 else ''}{format_inr(inc)}",
                "Vs. observed retry baseline",
                tone,
            )
        with k3:
            render_kpi_card(
                "Simulated Final SR",
                f"{sim['simulated_final_sr_pct']:.2f}%",
                f"Initial: {sim['baseline_initial_sr_pct']:.2f}% | Baseline: {sim['baseline_final_sr_pct']:.2f}%",
                "accent",
            )
        with k4:
            render_kpi_card(
                "Recovered Transactions",
                f"{sim['simulated_recovered_txns']:,}",
                f"Baseline: {sim['baseline_recovered_txns']:,} txns",
                "success",
            )

        st.markdown("<div class='spacer-md'></div>", unsafe_allow_html=True)
        rec_breakdown = pd.DataFrame({
            "Component": [
                "PSP Auto-Failover (PSP_LATENCY)",
                "Smart Backoff (BANK_TIMEOUT)",
                "Manual User Retries (Non-Tech)",
            ],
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
            color_discrete_map={
                "PSP Auto-Failover (PSP_LATENCY)": "#2563EB",
                "Smart Backoff (BANK_TIMEOUT)": "#059669",
                "Manual User Retries (Non-Tech)": "#94A3B8",
            },
        )
        sim_bar.update_layout(**PLOTLY_LAYOUT, height=340, showlegend=False, xaxis_title="", yaxis_title="Recovered GMV (INR)")
        st.plotly_chart(sim_bar, use_container_width=True)

    # ---------------- VIEW 4: Notes ----------------
    else:
        st.markdown("<div class='section-heading'>SQLite Query Explorer</div>", unsafe_allow_html=True)
        query_map = {
            "1. Payment Rail Funnel & TFR Summary": SQL_RAIL_SUMMARY,
            "2. PSP Gateway Latency & Reliability": SQL_PSP_RELIABILITY,
            "3. Issuing Bank Salary-Day Congestion": SQL_BANK_CONGESTION,
            "4. Failure Reason Pareto & Recovery": SQL_FAILURE_PARETO,
        }
        chosen_q = st.selectbox("Select an analytical SQL query to run against `data/payments.db`:", list(query_map.keys()))
        sql_text = query_map[chosen_q].strip()
        q1, q2 = st.columns([1.05, 1.15], gap="large")
        with q1:
            st.code(sql_text, language="sql")
        with q2:
            result_df = run_sql_query(DB_PATH, sql_text)
            st.dataframe(result_df, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("<div class='section-heading'>Methodology & Metric Definitions</div>", unsafe_allow_html=True)
        g1, g2, g3 = st.columns(3, gap="large")
        with g1:
            st.markdown(
                """
                **Technical Failure Rate (TFR)**
                - Not all failed payments are caused by platform infrastructure.
                - If a customer has insufficient account balance (`INSUFFICIENT_FUNDS`), retries cannot succeed.
                - TFR isolates infrastructure drops (`BANK_TIMEOUT` + `PSP_LATENCY`) so engineering teams target fixable failures.
                """
            )
        with g2:
            st.markdown(
                """
                **Reading the Sankey Flow**
                - **Left:** Payment method (`UPI_INTENT`, `UPI_COLLECT`, `CARD`, `WALLET`).
                - **Middle:** Root failure reason.
                - **Right:** Retry outcome (`Recovered` vs. `Permanently Lost`).
                - Ribbon width is proportional to transaction count.
                """
            )
        with g3:
            st.markdown(
                """
                **Smart Retry Economics**
                - Retrying `INSUFFICIENT_FUNDS` wastes switch quota and degrades user experience.
                - Routing `PSP_LATENCY` failures to a healthy backup gateway (PSP Auto-Failover) and retrying `BANK_TIMEOUT` with Exponential Backoff recovers the majority of technical failures.
                """
            )


if __name__ == "__main__":
    main()

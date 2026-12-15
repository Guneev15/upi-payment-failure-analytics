"""Unit tests for UPI & Digital Payment Failure Root-Cause & Smart Retry Analytics."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.analytics import (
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
from src.data_generator import NUM_TXNS, SEED, build_dataset


class TestUPIPaymentAnalytics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.data_dir = Path(cls._tmpdir.name)
        cls.txns_df = build_dataset(cls.data_dir, seed=SEED)
        cls.db_path = cls.data_dir / "payments.db"

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_dataset_schema_and_retry_invariants(self) -> None:
        self.assertEqual(len(self.txns_df), NUM_TXNS)
        self.assertTrue(self.db_path.exists())
        self.assertTrue((self.data_dir / "transactions.csv").exists())

        # INSUFFICIENT_FUNDS must never be recovered
        insuff = self.txns_df[self.txns_df["failure_reason"] == "INSUFFICIENT_FUNDS"]
        self.assertGreater(len(insuff), 0)
        self.assertEqual(int(insuff["recovered_flag"].sum()), 0)

        # final_status consistency
        expected_final = (
            (self.txns_df["initial_status"] == "SUCCESS") | (self.txns_df["recovered_flag"] == 1)
        )
        self.assertTrue(((self.txns_df["final_status"] == "SUCCESS") == expected_final).all())

    def test_sqlite_queries_and_filters(self) -> None:
        upi_hdfc = load_filtered_transactions(
            self.db_path,
            rails=["UPI_INTENT"],
            banks=["HDFC_BANK"],
            gateways=["Gateway_A"],
        )
        self.assertGreater(len(upi_hdfc), 0)
        self.assertTrue((upi_hdfc["payment_rail"] == "UPI_INTENT").all())
        self.assertTrue((upi_hdfc["issuing_bank"] == "HDFC_BANK").all())
        self.assertTrue((upi_hdfc["psp_gateway"] == "Gateway_A").all())

        rail_sql = run_sql_query(self.db_path, SQL_RAIL_SUMMARY)
        self.assertEqual(len(rail_sql), 4)
        psp_sql = run_sql_query(self.db_path, SQL_PSP_RELIABILITY)
        self.assertEqual(len(psp_sql), 3)
        pareto_sql = run_sql_query(self.db_path, SQL_FAILURE_PARETO)
        self.assertEqual(len(pareto_sql), 5)

    def test_kpis_sankey_and_matrices(self) -> None:
        df = load_filtered_transactions(self.db_path)
        kpis = compute_payment_kpis(df)
        self.assertGreater(kpis["final_sr_pct"], kpis["initial_sr_pct"])
        self.assertGreater(kpis["technical_failure_rate_pct"], 0)
        self.assertGreater(kpis["recovered_gmv_inr"], 0)

        pareto = compute_failure_pareto(df)
        self.assertEqual(len(pareto), 5)
        self.assertAlmostEqual(float(pareto["cumulative_pct"].iloc[-1]), 100.0, places=0)

        nodes, sources, targets, values, _, summary = compute_sankey_flow(df)
        self.assertGreater(len(nodes), 0)
        self.assertEqual(len(sources), len(targets))
        self.assertEqual(len(sources), len(values))
        self.assertFalse(summary.empty)

        matrix = compute_bank_hour_failure_matrix(df)
        self.assertEqual(matrix.shape, (6, 24))

        psp = compute_psp_reliability(df).set_index("psp_gateway")
        # Gateway_B should exhibit the highest latency and PSP failure rate
        self.assertEqual(psp["avg_latency_ms"].idxmax(), "Gateway_B")

    def test_smart_retry_simulator(self) -> None:
        df = load_filtered_transactions(self.db_path)
        low_sim = simulate_smart_retry(df, failover_recovery_rate=0, backoff_recovery_rate=0)
        high_sim = simulate_smart_retry(df, failover_recovery_rate=85, backoff_recovery_rate=75)

        self.assertGreater(high_sim["simulated_recovered_gmv_inr"], low_sim["simulated_recovered_gmv_inr"])
        self.assertGreater(high_sim["simulated_final_sr_pct"], high_sim["baseline_final_sr_pct"])
        self.assertGreater(high_sim["incremental_gmv_saved_inr"], 0)


if __name__ == "__main__":
    unittest.main()

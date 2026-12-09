"""Unit tests for coke_outlier_gate subpackage."""

import unittest

from cdq_steam_accum.boiler_tree_reduce import BoilerTreeReducer
from cdq_steam_accum.cdq_policy_wal import CdqPolicyWalStore
from cdq_steam_accum.coke_outlier_gate import CokeOutlierGate
from cdq_steam_accum.flue_sentinel_clean import FlueSentinelCleaner
from cdq_steam_accum.quench_window_in import (
    QuenchObservation,
    WindowIngestor,
    generate_synthetic_observations,
)
from cdq_steam_accum.steam_step_sched import SteamStepScheduler


class TestCokeOutlierGate(unittest.TestCase):
    def setUp(self) -> None:
        self.store = CdqPolicyWalStore(":memory:")
        self.policy = self.store.get_active_policy()
        self.ingestor = WindowIngestor()
        self.cleaner = FlueSentinelCleaner()
        self.reducer = BoilerTreeReducer()
        self.scheduler = SteamStepScheduler()
        self.gate = CokeOutlierGate(self.reducer, self.scheduler)
        self.weights = (0.0, 0.0, 0.0, 0.0, 0.0)
        self.bias = 0.54

    def tearDown(self) -> None:
        self.store.close()

    def test_healthy_batch_commits_cleanly(self) -> None:
        obs = generate_synthetic_observations(count=18, include_padding=False)
        ing = self.ingestor.ingest_records("ok-b", obs, self.policy.version, cutoff_window_seq=50)
        cln = self.cleaner.clean_batch(ing, self.policy)
        red = self.reducer.reduce_batch(cln, self.policy, self.weights, self.bias)
        prop = self.scheduler.compute_step(red, self.policy, self.weights, self.bias, 0)
        decision = self.gate.evaluate(cln, red, prop, self.policy, self.weights, self.bias, 0)
        self.assertEqual(decision.action, "COMMIT")
        self.assertEqual(decision.quarantined_chambers, ())
        self.assertIsNotNone(decision.final_proposal)

    def test_anomalous_chamber_quarantined_while_healthy_chambers_commit(self) -> None:
        obs = generate_synthetic_observations(count=18, include_padding=False)
        spiked = [
            QuenchObservation(
                o.record_id, o.shift_id, o.chamber_id, o.window_seq, o.event_ts,
                o.red_coke_temp_c, o.circ_gas_flow_knm3h, o.outlet_gas_temp_c,
                o.inlet_gas_temp_c, o.coke_flow_tph, 4.5,
            ) if o.chamber_id == "CDQ-3" else o
            for o in obs
        ]
        ing = self.ingestor.ingest_records("spike-b", spiked, self.policy.version, cutoff_window_seq=50)
        cln = self.cleaner.clean_batch(ing, self.policy)
        red = self.reducer.reduce_batch(cln, self.policy, self.weights, self.bias)
        prop = self.scheduler.compute_step(red, self.policy, self.weights, self.bias, 0)
        decision = self.gate.evaluate(cln, red, prop, self.policy, self.weights, self.bias, 0)
        self.assertEqual(decision.action, "QUARANTINE_PARTIAL")
        self.assertEqual(decision.quarantined_chambers, ("CDQ-3",))
        assert decision.final_reduction is not None
        self.assertNotIn("CDQ-3", decision.final_reduction.chamber_summaries)
        self.assertGreater(decision.final_reduction.active_count, 0)

    def test_stale_policy_rejected_after_rollback(self) -> None:
        pol_v2 = self.store.publish_policy(
            "cdq-pol-v2", {"huber_delta": 0.25}, expected_lock_version=self.policy.lock_version
        )
        obs = generate_synthetic_observations(count=12, include_padding=False)
        ing = self.ingestor.ingest_records("v2-b", obs, pol_v2.version, cutoff_window_seq=50)
        cln = self.cleaner.clean_batch(ing, pol_v2)
        red = self.reducer.reduce_batch(cln, pol_v2, self.weights, self.bias)
        prop = self.scheduler.compute_step(red, pol_v2, self.weights, self.bias, 0)
        rolled_pol, _, _ = self.store.rollback_policy("cdq-pol-v1", pol_v2.lock_version)
        decision = self.gate.evaluate(cln, red, prop, rolled_pol, self.weights, self.bias, 0)
        self.assertEqual(decision.action, "REJECT_STALE")
        self.assertIsNone(decision.final_proposal)

    def test_low_active_ratio_triggers_skip_empty(self) -> None:
        obs = generate_synthetic_observations(count=2, include_padding=False) + [
            QuenchObservation(
                f"PAD-{i}", "SHIFT-A", "PAD", 1, 60.0,
                995.0, 200.0, 880.0, 140.0, 150.0, 0.54, is_padding=True,
            )
            for i in range(10)
        ]
        ing = self.ingestor.ingest_records("mostly-pad", obs, self.policy.version)
        cln = self.cleaner.clean_batch(ing, self.policy)
        red = self.reducer.reduce_batch(cln, self.policy, self.weights, self.bias)
        prop = self.scheduler.compute_step(red, self.policy, self.weights, self.bias, 0)
        decision = self.gate.evaluate(cln, red, prop, self.policy, self.weights, self.bias, 0)
        self.assertEqual(decision.action, "SKIP_EMPTY")
        self.assertIsNone(decision.final_proposal)

    def test_cross_shift_divergence_warning_triggered(self) -> None:
        obs = [
            QuenchObservation("R-A1", "SHIFT-A", "CDQ-1", 1, 60.0, 995.0, 200.0, 880.0, 140.0, 150.0, 0.54),
            QuenchObservation("R-B1", "SHIFT-B", "CDQ-1", 1, 70.0, 995.0, 200.0, 880.0, 140.0, 150.0, 0.64),
        ]
        ing = self.ingestor.ingest_records("div", obs, self.policy.version)
        cln = self.cleaner.clean_batch(ing, self.policy)
        red = self.reducer.reduce_batch(cln, self.policy, self.weights, self.bias)
        prop = self.scheduler.compute_step(red, self.policy, self.weights, self.bias, 0)
        decision = self.gate.evaluate(cln, red, prop, self.policy, self.weights, self.bias, 0)
        self.assertEqual(decision.action, "COMMIT")
        self.assertTrue(decision.shift_divergence_warning)
        self.assertGreater(decision.shift_divergence_ratio, self.policy.max_shift_divergence)

    def test_all_chambers_extreme_anomaly_defers_batch(self) -> None:
        obs = [
            QuenchObservation(
                f"EXT-{i}", "SHIFT-A", f"CDQ-{i}", 1, 60.0 + i,
                995.0, 200.0, 880.0, 140.0, 150.0, 8.0,
            )
            for i in (1, 2, 3)
        ]
        ing = self.ingestor.ingest_records("all-bad", obs, self.policy.version)
        cln = self.cleaner.clean_batch(ing, self.policy)
        red = self.reducer.reduce_batch(cln, self.policy, self.weights, self.bias)
        prop = self.scheduler.compute_step(red, self.policy, self.weights, self.bias, 0)
        decision = self.gate.evaluate(cln, red, prop, self.policy, self.weights, self.bias, 0)
        self.assertEqual(decision.action, "DEFERRED")
        self.assertEqual(len(decision.quarantined_chambers), 3)
        self.assertEqual(decision.deferred_chambers, ("CDQ-1", "CDQ-2", "CDQ-3"))
        self.assertIsNone(decision.final_proposal)

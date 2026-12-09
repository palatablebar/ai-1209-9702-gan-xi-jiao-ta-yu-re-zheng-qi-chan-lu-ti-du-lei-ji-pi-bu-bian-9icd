"""Per-chamber pipeline tests: deferral, borrowing, parity, concurrency, and state atomicity."""

import json
import threading
import unittest

from cdq_steam_accum.coordinator import CdqPipelineCoordinator
from cdq_steam_accum.cdq_policy_wal import CdqPolicyWalStore
from cdq_steam_accum.http_api import CdqHttpApp
from cdq_steam_accum.quench_replay_probe import QuenchReplayProbe
from cdq_steam_accum.quench_window_in import (
    QuenchObservation,
    generate_synthetic_observations,
)


def _rec(rid: str, chamber: str, seq: int, yield_val: float, shift: str = "SHIFT-A") -> QuenchObservation:
    return QuenchObservation(
        rid, shift, chamber, seq, float(seq * 60),
        995.0, 200.0, 880.0, 140.0, 150.0, yield_val,
    )


def _sentinel_rec(rid: str, chamber: str, seq: int, shift: str = "SHIFT-B") -> QuenchObservation:
    return QuenchObservation(
        rid, shift, chamber, seq, float(seq * 60),
        995.0, 200.0, -999.0, 140.0, 150.0, 0.54,
    )


class TestDisconnectedChamberDeferral(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = CdqPipelineCoordinator(":memory:")

    def tearDown(self) -> None:
        self.coord.close()

    def test_disconnected_chamber_does_not_stall_healthy_chambers(self) -> None:
        obs = generate_synthetic_observations(count=24, include_padding=False)
        mixed = [
            _sentinel_rec(o.record_id, o.chamber_id, o.window_seq, o.shift_id)
            if o.chamber_id == "CDQ-2"
            else o
            for o in obs
        ]
        res = self.coord.process_batch("disc-1", mixed, cutoff_window_seq=50)
        self.assertEqual(res["status"], "COMMITTED")
        self.assertEqual(res["active_count"], 16)
        self.assertIn("CDQ-2", res["deferred_chambers"])
        self.assertNotIn("CDQ-2", {u["chamber_id"] for u in res["chamber_updates"]})
        self.assertEqual(res["step_index"], 1)

        state = self.coord.get_state()
        self.assertIn("CDQ-2", state["checkpoint"]["deferred_chambers"])
        self.assertEqual(state["checkpoint"]["step_index"], 1)
        self.assertIn("CDQ-1", state["checkpoint"]["chambers"])

    def test_sentinel_storm_above_old_ratio_still_commits(self) -> None:
        healthy = [_rec(f"H-{i}", "CDQ-1", 1 + i // 3, 0.54 + 0.002 * (i % 3)) for i in range(9)]
        healthy += [_rec(f"H2-{i}", "CDQ-3", 2 + i // 3, 0.55 + 0.001 * (i % 2)) for i in range(9)]
        storm = [_sentinel_rec(f"S-{i}", "CDQ-2", 3 + i // 10) for i in range(80)]
        res = self.coord.process_batch("storm-1", healthy + storm, cutoff_window_seq=50)
        # 18 valid vs 80 disconnected: legacy global ratio gate would have skipped.
        self.assertEqual(res["status"], "COMMITTED")
        self.assertEqual(res["active_count"], 18)
        self.assertEqual(res["deferred_chambers"], ["CDQ-2"])
        self.assertGreater(res["step_index"], 0)

    def test_all_sentinel_batch_defers_without_param_change(self) -> None:
        first = self.coord.process_batch(
            "seed-1", generate_synthetic_observations(count=18, include_padding=False),
            cutoff_window_seq=50,
        )
        self.assertEqual(first["status"], "COMMITTED")
        step_before = first["step_index"]
        weights_before = list(first["weights"])

        storm = [_sentinel_rec(f"X-{i}", "CDQ-2", 5 + i // 10) for i in range(12)]
        res = self.coord.process_batch("dead-1", storm, cutoff_window_seq=50)
        self.assertEqual(res["status"], "DEFERRED")
        self.assertEqual(res["step_index"], step_before)
        self.assertEqual(list(res["weights"]), weights_before)
        self.assertIn("CDQ-2", res["deferred_chambers"])

        state = self.coord.get_state()
        self.assertEqual(state["checkpoint"]["step_index"], step_before)
        self.assertIn("CDQ-2", state["checkpoint"]["deferred_chambers"])

    def test_deferred_chamber_recovers_and_leaves_deferred_set(self) -> None:
        storm = [_sentinel_rec(f"X-{i}", "CDQ-2", 5 + i // 10) for i in range(8)]
        res1 = self.coord.process_batch("dead-2", storm, cutoff_window_seq=50)
        self.assertEqual(res1["status"], "DEFERRED")
        self.assertIn("CDQ-2", self.coord.get_state()["checkpoint"]["deferred_chambers"])

        healthy = [_rec(f"R-{i}", "CDQ-2", 8 + i // 4, 0.54 + 0.001 * i) for i in range(6)]
        res2 = self.coord.process_batch("heal-1", healthy, cutoff_window_seq=50)
        self.assertEqual(res2["status"], "COMMITTED")
        self.assertNotIn("CDQ-2", res2["deferred_chambers"])
        self.assertNotIn("CDQ-2", self.coord.get_state()["checkpoint"]["deferred_chambers"])


class TestNeighborBorrowGate(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = CdqPipelineCoordinator(":memory:")

    def tearDown(self) -> None:
        self.coord.close()

    def test_consistent_deficient_chamber_borrows_fleet_signal(self) -> None:
        obs = [_rec(f"W-{i}", "CDQ-1", 1 + i // 3, 0.54 + 0.001 * (i % 3)) for i in range(6)]
        obs += [_rec("B-1", "CDQ-2", 2, 0.555), _rec("B-2", "CDQ-2", 2, 0.565)]
        res = self.coord.process_batch("borrow-1", obs, cutoff_window_seq=50)
        self.assertEqual(res["status"], "COMMITTED")
        updates = {u["chamber_id"]: u for u in res["chamber_updates"]}
        self.assertEqual(updates["CDQ-1"]["action"], "own")
        self.assertEqual(updates["CDQ-2"]["action"], "borrow")
        self.assertNotEqual(updates["CDQ-2"]["next_offset"], 0.0)
        self.assertEqual(res["deferred_chambers"], [])

    def test_divergent_deficient_chamber_deferred_not_updated(self) -> None:
        obs = [_rec(f"W-{i}", "CDQ-1", 1 + i // 3, 0.54 + 0.001 * (i % 3)) for i in range(6)]
        obs += [_rec("D-1", "CDQ-3", 3, 0.84), _rec("D-2", "CDQ-3", 3, 0.86)]
        res = self.coord.process_batch("div-1", obs, cutoff_window_seq=50)
        self.assertEqual(res["status"], "COMMITTED")
        self.assertIn("CDQ-3", res["deferred_chambers"])
        updates = {u["chamber_id"]: u for u in res["chamber_updates"]}
        self.assertNotIn("CDQ-3", updates)
        self.assertIn("CDQ-3", res["chamber_divergences"])
        state = self.coord.get_state()
        self.assertNotIn("CDQ-3", state["checkpoint"]["chambers"])

    def test_deficient_chamber_prediction_stabilized_by_borrow(self) -> None:
        # A lone noisy sample must not swing the chamber offset unboundedly.
        obs = [_rec(f"W-{i}", "CDQ-1", 1 + i // 3, 0.54) for i in range(6)]
        obs += [_rec("N-1", "CDQ-2", 2, 0.60)]
        res = self.coord.process_batch("stab-1", obs, cutoff_window_seq=50)
        updates = {u["chamber_id"]: u for u in res["chamber_updates"]}
        borrowed = updates["CDQ-2"]
        self.assertEqual(borrowed["action"], "borrow")
        # Shrinkage: |offset move| strictly below the un-blended own-data step.
        lr = borrowed["applied_lr"]
        own_step = lr * (0.60 - 0.54)
        self.assertLess(abs(borrowed["next_offset"]), abs(own_step))


class TestBatchInvarianceAtCoordinatorLevel(unittest.TestCase):
    def _run_fresh(self, batch_id: str, records, **kwargs) -> dict:
        coord = CdqPipelineCoordinator(":memory:")
        try:
            return coord.process_batch(batch_id, records, cutoff_window_seq=50, **kwargs)
        finally:
            coord.close()

    def test_full_micro_sharded_shuffled_consistent_params_and_decisions(self) -> None:
        obs = generate_synthetic_observations(count=30, include_padding=True, include_sentinels=True)
        # Add a deficient + a divergent chamber so decisions are exercised.
        obs = list(obs) + [
            _rec("B-1", "CDQ-9", 3, 0.56),
            _rec("B-2", "CDQ-9", 3, 0.57),
            _rec("D-1", "CDQ-8", 4, 0.90),
            _rec("D-2", "CDQ-8", 4, 0.91),
        ]
        shuffled = list(reversed(obs))

        full = self._run_fresh("inv-full", obs)
        micro = self._run_fresh("inv-micro", obs, micro_batch_size=4)
        sharded = self._run_fresh("inv-shard", obs, sharded=True)
        shuf = self._run_fresh("inv-shuf", shuffled)

        self.assertEqual(full["status"], micro["status"])
        self.assertEqual(full["status"], sharded["status"])
        self.assertEqual(full["status"], shuf["status"])
        for other in (micro, sharded, shuf):
            self.assertEqual(full["deferred_chambers"], other["deferred_chambers"])
            self.assertEqual(full["quarantined_chambers"], other["quarantined_chambers"])
            self.assertEqual(
                {u["chamber_id"]: u["action"] for u in full["chamber_updates"]},
                {u["chamber_id"]: u["action"] for u in other["chamber_updates"]},
            )
            for w_a, w_b in zip(full["weights"], other["weights"]):
                self.assertAlmostEqual(w_a, w_b, places=10)
            self.assertAlmostEqual(full["bias"], other["bias"], places=10)
            full_off = {u["chamber_id"]: u["next_offset"] for u in full["chamber_updates"]}
            other_off = {u["chamber_id"]: u["next_offset"] for u in other["chamber_updates"]}
            for cid, off in full_off.items():
                self.assertAlmostEqual(off, other_off[cid], places=10)

    def test_probe_chamber_decision_parity(self) -> None:
        store = CdqPolicyWalStore(":memory:")
        try:
            policy = store.get_active_policy()
            ckpt = store.get_checkpoint(policy.version)
            obs = generate_synthetic_observations(count=33, include_padding=True, include_sentinels=True)
            obs = list(obs) + [_rec("B-1", "CDQ-9", 3, 0.56), _rec("B-2", "CDQ-9", 3, 0.57)]
            report = QuenchReplayProbe().run_chamber_decision_parity(
                obs, policy, ckpt.weights, ckpt.bias, chamber_states=ckpt.chambers
            )
            self.assertTrue(report.decisions_match)
            self.assertTrue(report.all_passed)
            self.assertLessEqual(report.max_offset_diff, 1e-12)
        finally:
            store.close()


class TestConcurrentRetryAndStateAtomicity(unittest.TestCase):
    def test_concurrent_identical_posts_commit_once(self) -> None:
        coord = CdqPipelineCoordinator(":memory:")
        try:
            app = CdqHttpApp(coord)
            body = json.dumps(
                {
                    "batch_id": "conc-http-1",
                    "idempotency_key": "conc-http-k",
                    "cutoff_window_seq": 50,
                    "records": [
                        {
                            "record_id": f"REC-{i:03d}",
                            "shift_id": ("SHIFT-A", "SHIFT-B", "SHIFT-C")[i % 3],
                            "chamber_id": ("CDQ-1", "CDQ-2", "CDQ-3")[i % 3],
                            "window_seq": 10 + (i // 3),
                            "event_ts": float(600 + i * 10),
                            "red_coke_temp_c": 995.0 + (i - 4) * 3.0,
                            "circ_gas_flow_knm3h": 200.0 + (i - 4) * 2.0,
                            "outlet_gas_temp_c": 880.0 + (i - 4) * 2.5,
                            "inlet_gas_temp_c": 140.0 + (i % 3),
                            "coke_flow_tph": 150.0 + (i % 4),
                            "steam_yield_t_per_t": 0.54 + 0.004 * (i - 4),
                        }
                        for i in range(9)
                    ],
                }
            ).encode("utf-8")
            results: list[tuple[int, dict]] = []
            lock = threading.Lock()

            def _fire() -> None:
                outcome = app.dispatch("POST", "/api/v1/cdq/batches", body)
                with lock:
                    results.append(outcome)

            threads = [threading.Thread(target=_fire) for _ in range(10)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(len(results), 10)
            self.assertTrue(all(status == 200 for status, _ in results))
            payloads = [p for _, p in results]
            self.assertEqual(sum(1 for p in payloads if not p["idempotent_replay"]), 1)
            self.assertEqual({p["step_index"] for p in payloads}, {1})
            self.assertEqual(len({json.dumps(p["weights"], sort_keys=True) for p in payloads}), 1)

            status, state = app.dispatch("GET", "/api/v1/cdq/state")
            self.assertEqual(status, 200)
            self.assertEqual(state["checkpoint"]["step_index"], 1)
            self.assertIn("deferred_chambers", state["checkpoint"])
            self.assertIn("chambers", state["checkpoint"])
        finally:
            coord.close()

    def test_state_reads_params_and_deferred_atomically(self) -> None:
        coord = CdqPipelineCoordinator(":memory:")
        try:
            app = CdqHttpApp(coord)
            healthy = [_rec(f"H-{i}", "CDQ-1", 1 + i // 3, 0.54 + 0.001 * i) for i in range(6)]
            storm = [_sentinel_rec(f"S-{i}", "CDQ-2", 3 + i // 5) for i in range(10)]
            res = coord.process_batch("mix-1", healthy + storm, cutoff_window_seq=50)
            self.assertEqual(res["status"], "COMMITTED")

            status, state = app.dispatch("GET", "/api/v1/cdq/state")
            self.assertEqual(status, 200)
            ckpt = state["checkpoint"]
            # Effective parameters and deferred chambers come from the same snapshot.
            self.assertEqual(ckpt["step_index"], 1)
            self.assertEqual(ckpt["deferred_chambers"], ["CDQ-2"])
            self.assertIn("CDQ-1", ckpt["chambers"])
            self.assertNotIn("CDQ-2", ckpt["chambers"])
            self.assertEqual(ckpt["weights"], res["weights"])
            self.assertEqual(ckpt["bias"], res["bias"])
        finally:
            coord.close()

    def test_idempotent_replay_returns_original_response(self) -> None:
        coord = CdqPipelineCoordinator(":memory:")
        try:
            obs = generate_synthetic_observations(count=18, include_padding=False)
            first = coord.process_batch("idem-1", obs, idempotency_key="k-idem", cutoff_window_seq=50)
            self.assertFalse(first["idempotent_replay"])
            replay = coord.process_batch("idem-1", obs, idempotency_key="k-idem", cutoff_window_seq=50)
            self.assertTrue(replay["idempotent_replay"])
            self.assertEqual(first["weights"], replay["weights"])
            self.assertEqual(first["step_index"], replay["step_index"])
            self.assertEqual(first["chamber_updates"], replay["chamber_updates"])
            self.assertEqual(first["deferred_chambers"], replay["deferred_chambers"])
            self.assertEqual(self.coord_step(coord), 1)
        finally:
            coord.close()

    @staticmethod
    def coord_step(coord: CdqPipelineCoordinator) -> int:
        return coord.get_state()["checkpoint"]["step_index"]


class TestLinearScaling(unittest.TestCase):
    def test_time_and_memory_stay_linear(self) -> None:
        probe = QuenchReplayProbe()
        small = probe.run_linear_benchmark(items=300, batch_size=30)
        large = probe.run_linear_benchmark(items=900, batch_size=30)
        self.assertLess(large.peak_kb, small.peak_kb * 4.5 + 128.0)
        self.assertLess(large.elapsed_ms, small.elapsed_ms * 6.0 + 500.0)


if __name__ == "__main__":
    unittest.main()

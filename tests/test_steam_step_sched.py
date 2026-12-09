"""Unit tests for steam_step_sched subpackage."""

import unittest

from cdq_steam_accum.boiler_tree_reduce import BoilerTreeReducer
from cdq_steam_accum.cdq_policy_wal import CdqPolicyWalStore
from cdq_steam_accum.flue_sentinel_clean import FlueSentinelCleaner
from cdq_steam_accum.quench_window_in import (
    QuenchObservation,
    WindowIngestor,
    generate_synthetic_observations,
)
from cdq_steam_accum.steam_step_sched import (
    MicroBatchAccumulator,
    SchedulePolicyMismatchError,
    SteamStepScheduler,
)


class TestSteamStepSched(unittest.TestCase):
    def setUp(self) -> None:
        self.store = CdqPolicyWalStore(":memory:")
        self.policy = self.store.get_active_policy()
        self.ingestor = WindowIngestor()
        self.cleaner = FlueSentinelCleaner()
        self.reducer = BoilerTreeReducer()
        self.scheduler = SteamStepScheduler()
        self.weights = (0.0, 0.0, 0.0, 0.0, 0.0)
        self.bias = 0.54

    def tearDown(self) -> None:
        self.store.close()

    def test_huber_clipping_bounds_extreme_residual_gradient(self) -> None:
        tight_pol = self.store.publish_policy(
            "cdq-pol-tight", {"max_grad_norm": 0.35}, expected_lock_version=self.policy.lock_version
        )
        extreme = [
            QuenchObservation(
                "CDQ-OUT-1", "SHIFT-A", "CDQ-1", 1, 60.0,
                1050.0, 240.0, 930.0, 155.0, 180.0, 50.0,
            )
        ]
        ing = self.ingestor.ingest_records("b-clip", extreme, tight_pol.version)
        red = self.reducer.reduce_batch(
            self.cleaner.clean_batch(ing, tight_pol), tight_pol, self.weights, self.bias
        )
        prop = self.scheduler.compute_step(red, tight_pol, self.weights, self.bias, 0)
        self.assertTrue(prop.clipped)
        norm = sum(g * g for g in prop.mean_grad_w) + prop.mean_grad_b * prop.mean_grad_b
        self.assertLessEqual(norm ** 0.5, tight_pol.max_grad_norm + 1e-9)

    def test_step_size_decay_decreases_monotonically(self) -> None:
        lr0 = self.scheduler.effective_lr(self.policy, 0)
        lr5 = self.scheduler.effective_lr(self.policy, 5)
        lr20 = self.scheduler.effective_lr(self.policy, 20)
        self.assertGreater(lr0, lr5)
        self.assertGreater(lr5, lr20)
        self.assertAlmostEqual(lr0, self.policy.base_lr)

    def test_micro_batch_accumulator_matches_full_batch_step(self) -> None:
        obs = generate_synthetic_observations(count=25, include_padding=True)
        full_ing = self.ingestor.ingest_records("full", obs, self.policy.version, cutoff_window_seq=50)
        full_red = self.reducer.reduce_batch(
            self.cleaner.clean_batch(full_ing, self.policy), self.policy, self.weights, self.bias
        )
        full_prop = self.scheduler.compute_step(full_red, self.policy, self.weights, self.bias, 2)

        acc = MicroBatchAccumulator(self.policy, self.reducer)
        for mb in self.ingestor.split_micro_batches(full_ing, 4):
            red = self.reducer.reduce_batch(
                self.cleaner.clean_batch(mb, self.policy), self.policy, self.weights, self.bias
            )
            acc.add_partial(red)
        _, mb_prop = acc.flush("mb-all", self.weights, self.bias, 2, self.scheduler)

        self.assertEqual(mb_prop.next_step_index, full_prop.next_step_index)
        for w1, w2 in zip(mb_prop.next_weights, full_prop.next_weights):
            self.assertAlmostEqual(w1, w2, places=14)
        self.assertAlmostEqual(mb_prop.next_bias, full_prop.next_bias, places=14)

    def test_empty_reduction_keeps_weights_and_step_index(self) -> None:
        empty_ing = self.ingestor.ingest_records("e", [], self.policy.version)
        red = self.reducer.reduce_batch(
            self.cleaner.clean_batch(empty_ing, self.policy), self.policy, self.weights, self.bias
        )
        prop = self.scheduler.compute_step(red, self.policy, self.weights, self.bias, 7)
        self.assertEqual(prop.next_step_index, 7)
        self.assertEqual(prop.next_weights, self.weights)
        self.assertEqual(prop.next_bias, self.bias)

    def test_stale_policy_rejected_by_scheduler_and_accumulator(self) -> None:
        obs = generate_synthetic_observations(count=6, include_padding=False)
        ing = self.ingestor.ingest_records("s", obs, self.policy.version)
        red = self.reducer.reduce_batch(
            self.cleaner.clean_batch(ing, self.policy), self.policy, self.weights, self.bias
        )
        new_pol = self.store.publish_policy(
            "cdq-pol-v2", {"base_lr": 0.05}, expected_lock_version=self.policy.lock_version
        )
        with self.assertRaises(SchedulePolicyMismatchError):
            self.scheduler.compute_step(red, new_pol, self.weights, self.bias, 0)
        acc = MicroBatchAccumulator(new_pol, self.reducer)
        with self.assertRaises(SchedulePolicyMismatchError):
            acc.add_partial(red)

    def test_gradient_update_reduces_loss_on_synthetic_data(self) -> None:
        obs = generate_synthetic_observations(count=40, include_padding=False)
        ing = self.ingestor.ingest_records("conv", obs, self.policy.version, cutoff_window_seq=50)
        cln = self.cleaner.clean_batch(ing, self.policy)
        w, b, step = self.weights, self.bias, 0
        losses = []
        for _ in range(5):
            red = self.reducer.reduce_batch(cln, self.policy, w, b)
            prop = self.scheduler.compute_step(red, self.policy, w, b, step)
            losses.append(prop.mean_loss)
            w, b, step = prop.next_weights, prop.next_bias, prop.next_step_index
        self.assertLess(losses[-1], losses[0])

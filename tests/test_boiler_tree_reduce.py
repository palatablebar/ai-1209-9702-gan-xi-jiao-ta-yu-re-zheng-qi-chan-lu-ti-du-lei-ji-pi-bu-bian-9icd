"""Unit tests for boiler_tree_reduce subpackage."""

import random
import unittest

from cdq_steam_accum.boiler_tree_reduce import (
    BoilerTreeReducer,
    ReductionPolicyError,
    dd_add,
    dd_finalize,
    two_sum,
)
from cdq_steam_accum.cdq_policy_wal import CdqPolicyWalStore
from cdq_steam_accum.flue_sentinel_clean import FlueSentinelCleaner
from cdq_steam_accum.quench_window_in import (
    QuenchObservation,
    WindowIngestor,
    generate_synthetic_observations,
)


class TestBoilerTreeReduce(unittest.TestCase):
    def setUp(self) -> None:
        self.store = CdqPolicyWalStore(":memory:")
        self.policy = self.store.get_active_policy()
        self.ingestor = WindowIngestor()
        self.cleaner = FlueSentinelCleaner()
        self.reducer = BoilerTreeReducer()
        self.weights = (0.02, 0.01, 0.015, -0.005, 0.008)
        self.bias = 0.54

    def tearDown(self) -> None:
        self.store.close()

    def test_order_invariance_under_random_permutations(self) -> None:
        obs = generate_synthetic_observations(count=45, include_padding=True, include_sentinels=True)
        ing_a = self.ingestor.ingest_records("red-a", obs, self.policy.version, cutoff_window_seq=50)
        red_a = self.reducer.reduce_batch(
            self.cleaner.clean_batch(ing_a, self.policy), self.policy, self.weights, self.bias
        )
        shuffled = list(obs)
        random.Random(123).shuffle(shuffled)
        ing_b = self.ingestor.ingest_records("red-b", shuffled, self.policy.version, cutoff_window_seq=50)
        red_b = self.reducer.reduce_batch(
            self.cleaner.clean_batch(ing_b, self.policy), self.policy, self.weights, self.bias
        )
        self.assertEqual(red_a.active_count, red_b.active_count)
        self.assertEqual(red_a.grad_w_sum, red_b.grad_w_sum)
        self.assertEqual(red_a.grad_b_sum, red_b.grad_b_sum)
        self.assertEqual(red_a.loss_sum, red_b.loss_sum)

    def test_shard_merge_matches_full_batch_reduction(self) -> None:
        obs = generate_synthetic_observations(count=36, include_padding=True)
        full_ing = self.ingestor.ingest_records("full", obs, self.policy.version, cutoff_window_seq=50)
        full_red = self.reducer.reduce_batch(
            self.cleaner.clean_batch(full_ing, self.policy), self.policy, self.weights, self.bias
        )
        shards = self.ingestor.partition_by_shard(full_ing, shard_count=4)
        partials = [
            self.reducer.reduce_batch(
                self.cleaner.clean_batch(s, self.policy), self.policy, self.weights, self.bias
            )
            for s in shards
        ]
        merged = self.reducer.merge_reductions("merged", self.policy, partials)
        self.assertEqual(merged.active_count, full_red.active_count)
        for a, b in zip(merged.grad_w_sum, full_red.grad_w_sum):
            self.assertAlmostEqual(a, b, places=14)
        self.assertAlmostEqual(merged.loss_sum, full_red.loss_sum, places=14)

    def test_large_offset_two_sum_avoids_catastrophic_cancellation(self) -> None:
        s, e = two_sum(1e16, 1.0)
        hi, lo = dd_add(s, e, -1e16, 0.0)
        self.assertEqual(dd_finalize(hi, lo), 1.0)

    def test_padding_records_produce_zero_gradient_difference(self) -> None:
        clean_obs = generate_synthetic_observations(count=18, include_padding=False)
        padded_obs = clean_obs + [
            QuenchObservation(
                "PAD-EXTRA-1", "SHIFT-A", "PAD", 1, 60.0,
                1800.0, 500.0, 1400.0, 300.0, 300.0, 4.0,
                sample_weight=0.0, is_padding=True,
            )
        ]
        r_clean = self.reducer.reduce_batch(
            self.cleaner.clean_batch(
                self.ingestor.ingest_records("c", clean_obs, self.policy.version, cutoff_window_seq=50),
                self.policy,
            ),
            self.policy,
            self.weights,
            self.bias,
        )
        r_pad = self.reducer.reduce_batch(
            self.cleaner.clean_batch(
                self.ingestor.ingest_records("p", padded_obs, self.policy.version, cutoff_window_seq=50),
                self.policy,
            ),
            self.policy,
            self.weights,
            self.bias,
        )
        self.assertEqual(r_clean.active_count, r_pad.active_count)
        self.assertEqual(r_clean.grad_w_sum, r_pad.grad_w_sum)
        self.assertEqual(r_clean.loss_sum, r_pad.loss_sum)

    def test_empty_batch_returns_zero_reduction(self) -> None:
        empty_ing = self.ingestor.ingest_records("empty", [], self.policy.version)
        empty_cln = self.cleaner.clean_batch(empty_ing, self.policy)
        red = self.reducer.reduce_batch(empty_cln, self.policy, self.weights, self.bias)
        self.assertEqual(red.active_count, 0)
        self.assertEqual(red.weight_sum, 0.0)
        self.assertEqual(red.grad_w_sum, (0.0, 0.0, 0.0, 0.0, 0.0))

    def test_checksum_mismatch_raises_reduction_policy_error(self) -> None:
        obs = generate_synthetic_observations(count=6, include_padding=False)
        ing = self.ingestor.ingest_records("b", obs, self.policy.version)
        cln = self.cleaner.clean_batch(ing, self.policy)
        new_pol = self.store.publish_policy(
            "cdq-pol-v2", {"huber_delta": 0.3}, expected_lock_version=self.policy.lock_version
        )
        with self.assertRaises(ReductionPolicyError):
            self.reducer.reduce_batch(cln, new_pol, self.weights, self.bias)

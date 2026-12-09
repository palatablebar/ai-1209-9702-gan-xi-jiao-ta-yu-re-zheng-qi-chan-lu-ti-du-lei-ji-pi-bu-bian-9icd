"""Unit tests for quench_replay_probe subpackage."""

import unittest

from cdq_steam_accum.cdq_policy_wal import CdqPolicyWalStore
from cdq_steam_accum.quench_replay_probe import QuenchReplayProbe
from cdq_steam_accum.quench_window_in import generate_synthetic_observations


class TestQuenchReplayProbe(unittest.TestCase):
    def setUp(self) -> None:
        self.probe = QuenchReplayProbe()
        self.store = CdqPolicyWalStore(":memory:")
        self.policy = self.store.get_active_policy()

    def tearDown(self) -> None:
        self.store.close()

    def test_five_way_parity_all_modes_equivalent(self) -> None:
        obs = generate_synthetic_observations(count=35, include_padding=True, include_sentinels=True)
        ckpt = self.store.get_checkpoint(self.policy.version)
        report = self.probe.run_five_way_parity(
            obs, self.policy, ckpt.weights, ckpt.bias, micro_batch_size=4, shard_count=3
        )
        self.assertTrue(report.all_passed)
        self.assertLessEqual(report.max_weight_diff, 1e-12)
        self.assertLessEqual(report.max_bias_diff, 1e-12)
        self.assertLessEqual(report.max_loss_diff, 1e-12)
        self.assertEqual(len(report.outcomes), 5)

    def test_five_way_parity_under_large_offset(self) -> None:
        offset = 1.0e8
        off_pol = self.store.publish_policy(
            "cdq-pol-off",
            {"feature_means": [offset + 995.0, 200.0, 880.0, 140.0, 150.0]},
            expected_lock_version=self.policy.lock_version,
        )
        obs = generate_synthetic_observations(count=30, include_padding=True, offset_temp=offset)
        ckpt = self.store.get_checkpoint(off_pol.version)
        report = self.probe.run_five_way_parity(obs, off_pol, ckpt.weights, ckpt.bias)
        self.assertTrue(report.all_passed)
        self.assertLessEqual(report.max_weight_diff, 1e-12)

    def test_five_way_parity_handles_empty_observations(self) -> None:
        ckpt = self.store.get_checkpoint(self.policy.version)
        report = self.probe.run_five_way_parity([], self.policy, ckpt.weights, ckpt.bias)
        self.assertTrue(report.all_passed)
        self.assertEqual(report.outcomes[0].active_count, 0)

    def test_linear_benchmark_reports_positive_throughput_and_bounded_memory(self) -> None:
        bench = self.probe.run_linear_benchmark(items=300, batch_size=30)
        self.assertEqual(bench.items, 300)
        self.assertEqual(bench.batches, 10)
        self.assertGreater(bench.throughput_items_per_sec, 0.0)
        self.assertGreater(bench.peak_kb, 0.0)
        self.assertLess(bench.peak_kb, 20480.0)

    def test_fault_replay_passes_all_scenarios(self) -> None:
        results = self.probe.run_fault_replay()
        self.assertGreaterEqual(len(results), 4)
        self.assertTrue(all(item.passed for item in results))

    def test_linear_scaling_between_two_sizes(self) -> None:
        b_small = self.probe.run_linear_benchmark(items=120, batch_size=20)
        b_large = self.probe.run_linear_benchmark(items=360, batch_size=20)
        self.assertLess(b_large.peak_kb, b_small.peak_kb * 4.5 + 128.0)

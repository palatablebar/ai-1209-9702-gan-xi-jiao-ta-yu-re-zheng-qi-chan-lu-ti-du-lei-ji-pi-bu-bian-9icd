"""Unit tests for flue_sentinel_clean subpackage."""

import math
import unittest

from cdq_steam_accum.cdq_policy_wal import CdqPolicyWalStore
from cdq_steam_accum.flue_sentinel_clean import (
    FlueSentinelCleaner,
    SentinelPolicyMismatchError,
)
from cdq_steam_accum.quench_window_in import (
    QuenchObservation,
    WindowIngestor,
    generate_synthetic_observations,
)


class TestFlueSentinelClean(unittest.TestCase):
    def setUp(self) -> None:
        self.store = CdqPolicyWalStore(":memory:")
        self.policy = self.store.get_active_policy()
        self.ingestor = WindowIngestor()
        self.cleaner = FlueSentinelCleaner()

    def tearDown(self) -> None:
        self.store.close()

    def test_padding_and_future_window_masked_to_exact_zero(self) -> None:
        obs = [
            QuenchObservation("PAD-99", "SHIFT-A", "PAD", 1, 60.0, 1900.0, 900.0, 1500.0, 400.0, 400.0, 2.5, is_padding=True),
            QuenchObservation("CDQ-FUT-1", "SHIFT-B", "CDQ-1", 500, 30000.0, 1020.0, 210.0, 900.0, 145.0, 155.0, 0.58),
        ]
        ing = self.ingestor.ingest_records("b-mask", obs, self.policy.version, cutoff_window_seq=10)
        cln = self.cleaner.clean_batch(ing, self.policy)
        self.assertEqual(cln.active_count, 0)
        self.assertEqual(cln.padding_masked_count, 1)
        self.assertEqual(cln.future_isolated_count, 1)
        for sample in cln.samples:
            self.assertFalse(sample.is_active)
            self.assertEqual(sample.effective_weight, 0.0)
            self.assertEqual(sample.target_steam, 0.0)
            self.assertEqual(sample.scaled_features, (0.0, 0.0, 0.0, 0.0, 0.0))

    def test_missing_thermocouple_sentinel_and_nan_isolated(self) -> None:
        obs = generate_synthetic_observations(count=4, include_padding=False)
        obs[1] = QuenchObservation("CDQ-SENT-1", "SHIFT-B", "CDQ-2", 2, 120.0, -999.0, 200.0, 880.0, 140.0, 150.0, 0.54)
        obs[2] = QuenchObservation("CDQ-NAN-1", "SHIFT-C", "CDQ-3", 2, 130.0, 995.0, 200.0, math.nan, 140.0, 150.0, 0.54)
        ing = self.ingestor.ingest_records("b-sent", obs, self.policy.version)
        cln = self.cleaner.clean_batch(ing, self.policy)
        self.assertEqual(cln.active_count, 2)
        self.assertEqual(cln.sentinel_isolated_count, 2)

    def test_zero_variance_scale_guards_against_division_by_zero(self) -> None:
        z_pol = self.store.publish_policy(
            "cdq-pol-zero",
            {"feature_scales": [0.0, 20.0, 0.0, 8.0, 15.0]},
            expected_lock_version=self.policy.lock_version,
        )
        obs = generate_synthetic_observations(count=3, include_padding=False)
        ing = self.ingestor.ingest_records("b-zero", obs, z_pol.version)
        cln = self.cleaner.clean_batch(ing, z_pol)
        self.assertEqual(cln.zero_scale_dims, (0, 2))
        for sample in cln.samples:
            self.assertEqual(sample.scaled_features[0], 0.0)
            self.assertEqual(sample.scaled_features[2], 0.0)
            self.assertTrue(all(math.isfinite(x) for x in sample.scaled_features))

    def test_extreme_scale_values_clamped_without_overflow(self) -> None:
        ext_pol = self.store.publish_policy(
            "cdq-pol-ext",
            {"feature_scales": [1e-11, 20.0, 30.0, 8.0, 15.0]},
            expected_lock_version=self.policy.lock_version,
        )
        obs = [
            QuenchObservation(
                record_id="CDQ-EXT-1",
                shift_id="SHIFT-A",
                chamber_id="CDQ-1",
                window_seq=1,
                event_ts=60.0,
                red_coke_temp_c=1e20,
                circ_gas_flow_knm3h=200.0,
                outlet_gas_temp_c=880.0,
                inlet_gas_temp_c=140.0,
                coke_flow_tph=150.0,
                steam_yield_t_per_t=0.55,
            )
        ]
        ing = self.ingestor.ingest_records("b-ext", obs, ext_pol.version)
        cln = self.cleaner.clean_batch(ing, ext_pol)
        self.assertEqual(cln.active_count, 1)
        self.assertLessEqual(abs(cln.samples[0].scaled_features[0]), 1e4)

    def test_large_offset_centering_preserves_small_delta(self) -> None:
        offset = 1e8
        off_pol = self.store.publish_policy(
            "cdq-pol-off",
            {"feature_means": [offset + 995.0, 200.0, 880.0, 140.0, 150.0]},
            expected_lock_version=self.policy.lock_version,
        )
        obs = generate_synthetic_observations(count=5, include_padding=False, offset_temp=offset)
        ing = self.ingestor.ingest_records("b-off", obs, off_pol.version)
        cln = self.cleaner.clean_batch(ing, off_pol)
        self.assertTrue(any(abs(s.scaled_features[0]) > 0.0 for s in cln.samples))

    def test_policy_version_mismatch_raises_error(self) -> None:
        obs = generate_synthetic_observations(count=3, include_padding=False)
        ing = self.ingestor.ingest_records("b-mis", obs, "cdq-pol-stale")
        with self.assertRaises(SentinelPolicyMismatchError):
            self.cleaner.clean_batch(ing, self.policy)

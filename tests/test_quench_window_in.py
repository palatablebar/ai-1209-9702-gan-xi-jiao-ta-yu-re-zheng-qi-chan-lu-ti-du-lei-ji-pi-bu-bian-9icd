"""Unit tests for quench_window_in subpackage."""

import math
import unittest

from cdq_steam_accum.quench_window_in import (
    BatchIngestError,
    QuenchObservation,
    WindowConfig,
    WindowIngestor,
    generate_synthetic_observations,
)


class TestQuenchWindowIn(unittest.TestCase):
    def test_ingest_marks_padding_by_prefix_chamber_and_weight(self) -> None:
        ingestor = WindowIngestor(WindowConfig(cutoff_window_seq=10))
        base = {
            "window_seq": 5, "red_coke_temp_c": 1000.0, "circ_gas_flow_knm3h": 200.0,
            "outlet_gas_temp_c": 880.0, "inlet_gas_temp_c": 140.0, "coke_flow_tph": 150.0,
            "steam_yield_t_per_t": 0.54,
        }
        batch = ingestor.ingest_records(
            "b-pad",
            [
                {**base, "record_id": "PAD-01", "shift_id": "SHIFT-A", "chamber_id": "CDQ-1", "sample_weight": 1.0},
                {**base, "record_id": "R-02", "shift_id": "SHIFT-B", "chamber_id": "PAD"},
                {**base, "record_id": "R-03", "shift_id": "SHIFT-C", "chamber_id": "CDQ-2", "sample_weight": 0.0},
            ],
            policy_version="cdq-pol-v1",
        )
        self.assertEqual(batch.total_count, 3)
        self.assertEqual(batch.padding_count, 3)
        self.assertTrue(all(o.sample_weight == 0.0 for o in batch.observations))

    def test_future_window_and_timestamp_boundary_flagged(self) -> None:
        ingestor = WindowIngestor(WindowConfig(cutoff_window_seq=10, max_event_ts=1000.0))
        obs = generate_synthetic_observations(count=4, start_seq=9, include_padding=False)
        future_seq = QuenchObservation("R-FUT-SEQ", "SHIFT-A", "CDQ-1", 11, 660.0, 995.0, 200.0, 880.0, 140.0, 150.0, 0.55)
        future_ts = QuenchObservation("R-FUT-TS", "SHIFT-B", "CDQ-2", 10, 1500.0, 995.0, 200.0, 880.0, 140.0, 150.0, 0.55)
        batch = ingestor.ingest_records("b-fut", obs + [future_seq, future_ts], "cdq-pol-v1")
        self.assertEqual(batch.future_leaked_count, 2)
        self.assertFalse(batch.observations[0].future_leaked)
        self.assertTrue(batch.observations[-1].future_leaked)

    def test_split_micro_batches_preserves_all_observations(self) -> None:
        ingestor = WindowIngestor()
        obs = generate_synthetic_observations(count=13, include_padding=False)
        batch = ingestor.ingest_records("b-split", obs, "cdq-pol-v1", cutoff_window_seq=50)
        chunks = ingestor.split_micro_batches(batch, micro_batch_size=5)
        self.assertEqual(len(chunks), 3)
        self.assertEqual([c.total_count for c in chunks], [5, 5, 3])
        reconstructed = [o.record_id for c in chunks for o in c.observations]
        self.assertEqual(reconstructed, [o.record_id for o in obs])

    def test_partition_by_shard_covers_all_records(self) -> None:
        ingestor = WindowIngestor()
        obs = generate_synthetic_observations(count=18, include_padding=False)
        batch = ingestor.ingest_records("b-shard", obs, "cdq-pol-v1", cutoff_window_seq=50)
        shards = ingestor.partition_by_shard(batch, shard_count=3)
        self.assertEqual(sum(s.total_count for s in shards), len(obs))
        ids_from_shards = sorted(o.record_id for s in shards for o in s.observations)
        self.assertEqual(ids_from_shards, sorted(o.record_id for o in obs))

    def test_invalid_inputs_raise_batch_ingest_error(self) -> None:
        ingestor = WindowIngestor()
        with self.assertRaises(BatchIngestError):
            ingestor.ingest_records("", [], "cdq-pol-v1")
        with self.assertRaises(BatchIngestError):
            ingestor.ingest_records("b-1", [{"shift_id": "SHIFT-A"}], "cdq-pol-v1")
        batch = ingestor.ingest_records("b-2", [], "cdq-pol-v1")
        with self.assertRaises(BatchIngestError):
            ingestor.split_micro_batches(batch, 0)
        with self.assertRaises(BatchIngestError):
            ingestor.partition_by_shard(batch, 0)

    def test_non_numeric_field_coerces_to_nan_for_downstream_isolation(self) -> None:
        ingestor = WindowIngestor()
        batch = ingestor.ingest_records(
            "b-nan",
            [
                {
                    "record_id": "R-BAD-FLOAT",
                    "shift_id": "SHIFT-A",
                    "chamber_id": "CDQ-1",
                    "window_seq": 1,
                    "red_coke_temp_c": "bad-sensor",
                    "circ_gas_flow_knm3h": 200.0,
                    "outlet_gas_temp_c": 880.0,
                    "inlet_gas_temp_c": 140.0,
                    "coke_flow_tph": 150.0,
                    "steam_yield_t_per_t": 0.54,
                }
            ],
            "cdq-pol-v1",
        )
        self.assertTrue(math.isnan(batch.observations[0].red_coke_temp_c))

"""Unit tests for cdq_policy_wal subpackage."""

import tempfile
import unittest
from pathlib import Path

from cdq_steam_accum.cdq_policy_wal import (
    CdqPolicyWalStore,
    IdempotencyConflictError,
    OptimisticLockError,
    StalePolicyVersionError,
)


class TestCdqPolicyWal(unittest.TestCase):
    def test_file_backed_wal_mode_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "cdq_wal.db"
            store = CdqPolicyWalStore(db_path)
            pol = store.get_active_policy()
            ckpt = store.get_checkpoint(pol.version)
            store.commit_batch(
                batch_id="b-wal-1",
                idempotency_key="k-wal-1",
                payload_hash="hash-1",
                policy_version=pol.version,
                expected_ckpt_lock=ckpt.lock_version,
                status="COMMITTED",
                new_weights=(0.1, 0.2, 0.3, 0.4, 0.5),
                new_bias=0.55,
                new_step_index=1,
                active_count=10,
                mean_loss=0.01,
                quarantined_chambers=(),
            )
            store.close()

            reopened = CdqPolicyWalStore(db_path)
            try:
                ckpt2 = reopened.get_checkpoint(pol.version)
                self.assertEqual(ckpt2.step_index, 1)
                self.assertAlmostEqual(ckpt2.bias, 0.55)
            finally:
                reopened.close()

    def test_idempotent_replay_returns_existing_and_conflict_raises(self) -> None:
        store = CdqPolicyWalStore(":memory:")
        try:
            pol = store.get_active_policy()
            ckpt = store.get_checkpoint(pol.version)
            args = (
                "b-idem", "idem-1", "digest-aaa", pol.version, ckpt.lock_version,
                "COMMITTED", (0.01, 0.02, 0.0, 0.0, 0.0), 0.545, 1, 12, 0.002, (),
            )
            r1 = store.commit_batch(*args)
            self.assertFalse(r1.idempotent_replay)
            r2 = store.commit_batch(*args)
            self.assertTrue(r2.idempotent_replay)
            self.assertEqual(store.get_checkpoint(pol.version).step_index, 1)

            with self.assertRaises(IdempotencyConflictError):
                store.commit_batch(
                    "b-idem", "idem-1", "digest-bbb", pol.version, ckpt.lock_version,
                    "COMMITTED", (0.01, 0.02, 0.0, 0.0, 0.0), 0.545, 1, 12, 0.002, (),
                )
        finally:
            store.close()

    def test_optimistic_lock_mismatch_rejected(self) -> None:
        store = CdqPolicyWalStore(":memory:")
        try:
            pol = store.get_active_policy()
            with self.assertRaises(OptimisticLockError):
                store.publish_policy("cdq-pol-v2", {"huber_delta": 0.2}, expected_lock_version=99)
            ckpt = store.get_checkpoint(pol.version)
            with self.assertRaises(OptimisticLockError):
                store.commit_batch(
                    "b-lock-fail", "k-lock-fail", "h1", pol.version, ckpt.lock_version + 5,
                    "COMMITTED", (0.0, 0.0, 0.0, 0.0, 0.0), 0.54, 1, 5, 0.01, (),
                )
        finally:
            store.close()

    def test_rollback_isolates_superseded_batches_and_restores_checkpoint(self) -> None:
        store = CdqPolicyWalStore(":memory:")
        try:
            v1 = store.get_active_policy()
            c1 = store.get_checkpoint(v1.version)
            store.commit_batch(
                "b-v1", "k-v1", "h1", v1.version, c1.lock_version,
                "COMMITTED", (0.1, 0.0, 0.0, 0.0, 0.0), 0.56, 1, 8, 0.01, (),
            )
            v2 = store.publish_policy("cdq-pol-v2", {"huber_delta": 0.3}, v1.lock_version)
            c2 = store.get_checkpoint(v2.version)
            store.commit_batch(
                "b-v2", "k-v2", "h2", v2.version, c2.lock_version,
                "COMMITTED", (0.9, 0.9, 0.0, 0.0, 0.0), 0.88, 1, 8, 0.05, (),
            )
            pol_rb, ckpt_rb, isolated = store.rollback_policy("cdq-pol-v1", v2.lock_version, "drift")
            self.assertEqual(pol_rb.version, "cdq-pol-v1")
            self.assertEqual(isolated, 1)
            self.assertEqual(ckpt_rb.step_index, 1)
            self.assertAlmostEqual(ckpt_rb.weights[0], 0.1)
            batches = {b["batch_id"]: b["status"] for b in store.list_batches()}
            self.assertEqual(batches["b-v2"], "ROLLED_BACK_ISOLATED")
        finally:
            store.close()

    def test_retract_batch_restores_previous_checkpoint(self) -> None:
        store = CdqPolicyWalStore(":memory:")
        try:
            pol = store.get_active_policy()
            c0 = store.get_checkpoint(pol.version)
            store.commit_batch(
                "b-1", "k-1", "h1", pol.version, c0.lock_version,
                "COMMITTED", (0.05, 0.0, 0.0, 0.0, 0.0), 0.55, 1, 10, 0.01, (),
            )
            c1 = store.get_checkpoint(pol.version)
            store.commit_batch(
                "b-2", "k-2", "h2", pol.version, c1.lock_version,
                "COMMITTED", (0.55, 0.0, 0.0, 0.0, 0.0), 0.99, 2, 10, 0.25, (),
            )
            restored = store.retract_batch("b-2", "late_sensor_fault")
            self.assertEqual(restored.step_index, 1)
            self.assertAlmostEqual(restored.bias, 0.55)
        finally:
            store.close()

    def test_commit_against_inactive_policy_raises_stale_error(self) -> None:
        store = CdqPolicyWalStore(":memory:")
        try:
            v1 = store.get_active_policy()
            store.publish_policy("cdq-pol-v2", {"base_lr": 0.04}, v1.lock_version)
            c2 = store.get_checkpoint("cdq-pol-v2")
            with self.assertRaises(StalePolicyVersionError):
                store.commit_batch(
                    "b-stale", "k-stale", "hs", v1.version, c2.lock_version,
                    "COMMITTED", (0.0, 0.0, 0.0, 0.0, 0.0), 0.54, 1, 5, 0.01, (),
                )
        finally:
            store.close()

"""End-to-end pipeline coordinator for CDQ steam yield regression and version control."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from cdq_steam_accum.boiler_tree_reduce.service import BoilerTreeReducer
from cdq_steam_accum.cdq_policy_wal.service import CdqPolicyWalStore
from cdq_steam_accum.coke_outlier_gate.service import CokeOutlierGate
from cdq_steam_accum.flue_sentinel_clean.service import FlueSentinelCleaner
from cdq_steam_accum.quench_replay_probe.service import QuenchReplayProbe
from cdq_steam_accum.quench_window_in.contracts import QuenchObservation
from cdq_steam_accum.quench_window_in.service import (
    WindowIngestor,
    generate_synthetic_observations,
)
from cdq_steam_accum.steam_step_sched.service import (
    MicroBatchAccumulator,
    SteamStepScheduler,
)


def _hash_records(records: Sequence[QuenchObservation | dict[str, Any]], cutoff_seq: int) -> str:
    serializable: list[dict[str, Any]] = []
    for item in records:
        if isinstance(item, QuenchObservation):
            serializable.append(
                {
                    "record_id": item.record_id,
                    "shift_id": item.shift_id,
                    "chamber_id": item.chamber_id,
                    "window_seq": item.window_seq,
                    "event_ts": item.event_ts,
                    "red_coke_temp_c": item.red_coke_temp_c,
                    "circ_gas_flow_knm3h": item.circ_gas_flow_knm3h,
                    "outlet_gas_temp_c": item.outlet_gas_temp_c,
                    "inlet_gas_temp_c": item.inlet_gas_temp_c,
                    "coke_flow_tph": item.coke_flow_tph,
                    "steam_yield_t_per_t": item.steam_yield_t_per_t,
                    "sample_weight": item.sample_weight,
                    "is_padding": item.is_padding,
                }
            )
        else:
            serializable.append(dict(item))
    payload = json.dumps({"cutoff": cutoff_seq, "records": serializable}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


class CdqPipelineCoordinator:
    """Coordinates ingestion, cleaning, tree reduction, step scheduling, gating, and WAL persistence."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._store = CdqPolicyWalStore(db_path)
        self._ingestor = WindowIngestor()
        self._cleaner = FlueSentinelCleaner()
        self._reducer = BoilerTreeReducer()
        self._scheduler = SteamStepScheduler()
        self._gate = CokeOutlierGate(self._reducer, self._scheduler)
        self._probe = QuenchReplayProbe()

    @property
    def store(self) -> CdqPolicyWalStore:
        return self._store

    def close(self) -> None:
        """Release underlying SQLite WAL resources."""
        self._store.close()

    def process_batch(
        self,
        batch_id: str,
        records: Sequence[QuenchObservation | dict[str, Any]],
        idempotency_key: str = "",
        cutoff_window_seq: int = 100,
        micro_batch_size: int = 0,
        sharded: bool = False,
    ) -> dict[str, Any]:
        """Run a CDQ batch through all pipeline stages and commit atomically."""
        policy = self._store.get_active_policy()
        ckpt = self._store.get_checkpoint(policy.version)
        payload_hash = _hash_records(records, cutoff_window_seq)

        ingested = self._ingestor.ingest_records(
            batch_id=batch_id,
            records=records,
            policy_version=policy.version,
            idempotency_key=idempotency_key or batch_id,
            cutoff_window_seq=cutoff_window_seq,
        )
        cleaned_full = self._cleaner.clean_batch(ingested, policy)

        if sharded:
            chunks = self._ingestor.partition_by_shard(ingested, shard_count=3)
            acc = MicroBatchAccumulator(policy, self._reducer)
            for chunk in chunks:
                cln = self._cleaner.clean_batch(chunk, policy)
                red = self._reducer.reduce_batch(cln, policy, ckpt.weights, ckpt.bias)
                acc.add_partial(red)
            reduced, proposal = acc.flush(
                batch_id, ckpt.weights, ckpt.bias, ckpt.step_index, self._scheduler
            )
        elif micro_batch_size > 0:
            chunks = self._ingestor.split_micro_batches(ingested, micro_batch_size)
            acc = MicroBatchAccumulator(policy, self._reducer)
            for chunk in chunks:
                cln = self._cleaner.clean_batch(chunk, policy)
                red = self._reducer.reduce_batch(cln, policy, ckpt.weights, ckpt.bias)
                acc.add_partial(red)
            reduced, proposal = acc.flush(
                batch_id, ckpt.weights, ckpt.bias, ckpt.step_index, self._scheduler
            )
        else:
            reduced = self._reducer.reduce_batch(cleaned_full, policy, ckpt.weights, ckpt.bias)
            proposal = self._scheduler.compute_step(
                reduced, policy, ckpt.weights, ckpt.bias, ckpt.step_index
            )

        decision = self._gate.evaluate(
            cleaned=cleaned_full,
            reduced=reduced,
            proposal=proposal,
            active_policy=policy,
            current_weights=ckpt.weights,
            current_bias=ckpt.bias,
            step_index=ckpt.step_index,
        )

        if decision.action in {"COMMIT", "QUARANTINE_PARTIAL"} and decision.final_proposal is not None:
            commit_status = "COMMITTED" if decision.action == "COMMIT" else "QUARANTINE_PARTIAL"
            receipt = self._store.commit_batch(
                batch_id=batch_id,
                idempotency_key=idempotency_key or batch_id,
                payload_hash=payload_hash,
                policy_version=policy.version,
                expected_ckpt_lock=ckpt.lock_version,
                status=commit_status,
                new_weights=decision.final_proposal.next_weights,
                new_bias=decision.final_proposal.next_bias,
                new_step_index=decision.final_proposal.next_step_index,
                active_count=decision.final_proposal.active_count,
                mean_loss=decision.final_proposal.mean_loss,
                quarantined_chambers=decision.quarantined_chambers,
            )
            return {
                "status": receipt.status,
                "batch_id": receipt.batch_id,
                "policy_version": receipt.policy_version,
                "step_index": receipt.step_index,
                "weights": list(decision.final_proposal.next_weights),
                "bias": decision.final_proposal.next_bias,
                "active_count": receipt.active_count,
                "padding_masked": cleaned_full.padding_masked_count,
                "sentinel_isolated": cleaned_full.sentinel_isolated_count,
                "future_isolated": cleaned_full.future_isolated_count,
                "mean_loss": receipt.mean_loss,
                "quarantined_chambers": list(receipt.quarantined_chambers),
                "shift_divergence_ratio": decision.shift_divergence_ratio,
                "idempotent_replay": receipt.idempotent_replay,
                "reason": decision.reason,
            }

        return {
            "status": decision.action,
            "batch_id": batch_id,
            "policy_version": policy.version,
            "step_index": ckpt.step_index,
            "weights": list(ckpt.weights),
            "bias": ckpt.bias,
            "active_count": cleaned_full.active_count,
            "padding_masked": cleaned_full.padding_masked_count,
            "sentinel_isolated": cleaned_full.sentinel_isolated_count,
            "future_isolated": cleaned_full.future_isolated_count,
            "mean_loss": 0.0,
            "quarantined_chambers": list(decision.quarantined_chambers),
            "shift_divergence_ratio": decision.shift_divergence_ratio,
            "idempotent_replay": False,
            "reason": decision.reason,
        }

    def publish_policy(
        self,
        new_version: str,
        updates: dict[str, Any],
        expected_lock_version: int,
        carry_weights: bool = False,
    ) -> dict[str, Any]:
        """Publish a new calibration policy version."""
        snap = self._store.publish_policy(new_version, updates, expected_lock_version, carry_weights)
        return snap.to_dict()

    def rollback_policy(
        self,
        target_version: str,
        expected_lock_version: int,
        reason: str = "api_rollback",
    ) -> dict[str, Any]:
        """Roll back to a prior policy version and isolate superseded commits."""
        pol, ckpt, isolated = self._store.rollback_policy(target_version, expected_lock_version, reason)
        return {
            "status": "ROLLED_BACK",
            "active_policy": pol.to_dict(),
            "checkpoint": ckpt.to_dict(),
            "isolated_batches": isolated,
            "reason": reason,
        }

    def retract_batch(self, batch_id: str, reason: str = "late_retraction") -> dict[str, Any]:
        """Retract a previously committed batch and restore checkpoint state."""
        ckpt = self._store.retract_batch(batch_id, reason)
        return {"status": "RETRACTED", "batch_id": batch_id, "checkpoint": ckpt.to_dict()}

    def get_state(self) -> dict[str, Any]:
        """Return active policy, latest valid checkpoint, and batch summary counts."""
        pol = self._store.get_active_policy()
        ckpt = self._store.get_checkpoint(pol.version)
        batches = self._store.list_batches(limit=20)
        return {
            "policy": pol.to_dict(),
            "checkpoint": ckpt.to_dict(),
            "committed_batches": len([b for b in batches if b["status"] in {"COMMITTED", "QUARANTINE_PARTIAL"}]),
            "recent_batches": batches,
        }

    def get_audit(self, limit: int = 50) -> dict[str, Any]:
        """Return audit trail events and batch commit records."""
        events = [
            {
                "seq": ev.seq,
                "event_type": ev.event_type,
                "policy_version": ev.policy_version,
                "batch_id": ev.batch_id,
                "detail": ev.detail,
                "created_at": ev.created_at,
            }
            for ev in self._store.list_audit_events(limit=limit)
        ]
        batches = self._store.list_batches(limit=limit)
        return {"events": events, "batches": batches}

    def run_demo(self) -> dict[str, Any]:
        """Run an end-to-end diagnostic demo including 5-way parity verification."""
        obs = generate_synthetic_observations(count=36, start_seq=1, include_padding=True, include_sentinels=True)
        batch_res = self.process_batch("demo-shift-batch-01", obs, cutoff_window_seq=20)
        pol = self._store.get_active_policy()
        ckpt = self._store.get_checkpoint(pol.version)
        parity = self._probe.run_five_way_parity(
            obs, pol, ckpt.weights, ckpt.bias, step_index=ckpt.step_index
        )
        return {
            "batch_result": batch_res,
            "parity": parity.to_dict(),
            "state": self.get_state(),
        }

"""Five-way parity probe, tracemalloc linear benchmark, and fault-injection replay."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from cdq_steam_accum.boiler_tree_reduce.service import BoilerTreeReducer
from cdq_steam_accum.cdq_policy_wal.contracts import PolicySnapshot, StalePolicyVersionError
from cdq_steam_accum.cdq_policy_wal.service import CdqPolicyWalStore
from cdq_steam_accum.coke_outlier_gate.service import CokeOutlierGate
from cdq_steam_accum.flue_sentinel_clean.service import FlueSentinelCleaner
from cdq_steam_accum.quench_replay_probe.contracts import (
    BenchReport,
    FaultCheckResult,
    ModeOutcome,
    ParityReport,
)
from cdq_steam_accum.quench_window_in.contracts import QuenchObservation
from cdq_steam_accum.quench_window_in.service import (
    WindowIngestor,
    generate_synthetic_observations,
)
from cdq_steam_accum.steam_step_sched.service import (
    MicroBatchAccumulator,
    SteamStepScheduler,
)


class QuenchReplayProbe:
    """Runs 5-way numerical parity checks, linear memory benchmarks, and fault replays."""

    def __init__(self) -> None:
        self._ingestor = WindowIngestor()
        self._cleaner = FlueSentinelCleaner()
        self._reducer = BoilerTreeReducer()
        self._scheduler = SteamStepScheduler()
        self._gate = CokeOutlierGate(self._reducer, self._scheduler)

    def _run_accumulated_chunks(
        self,
        mode: str,
        chunks: Sequence[Sequence[QuenchObservation]],
        policy: PolicySnapshot,
        weights: tuple[float, ...],
        bias: float,
        step_index: int,
        cutoff_seq: int,
    ) -> ModeOutcome:
        acc = MicroBatchAccumulator(policy, self._reducer)
        for idx, chunk in enumerate(chunks):
            ingested = self._ingestor.ingest_records(
                batch_id=f"{mode}-chunk-{idx}",
                records=chunk,
                policy_version=policy.version,
                cutoff_window_seq=cutoff_seq,
            )
            cleaned = self._cleaner.clean_batch(ingested, policy)
            reduced = self._reducer.reduce_batch(cleaned, policy, weights, bias)
            acc.add_partial(reduced)
        _, proposal = acc.flush(
            batch_id=f"{mode}-flush",
            current_weights=weights,
            current_bias=bias,
            step_index=step_index,
            scheduler=self._scheduler,
        )
        return ModeOutcome(
            mode=mode,
            active_count=proposal.active_count,
            next_weights=proposal.next_weights,
            next_bias=proposal.next_bias,
            mean_loss=proposal.mean_loss,
            grad_norm=proposal.grad_norm,
        )

    def run_five_way_parity(
        self,
        observations: Sequence[QuenchObservation],
        policy: PolicySnapshot,
        weights: tuple[float, ...],
        bias: float,
        step_index: int = 0,
        micro_batch_size: int = 5,
        shard_count: int = 3,
        seed: int = 42,
        tolerance: float = 1e-12,
    ) -> ParityReport:
        """Verify per_item, micro_batch, full_batch, shuffled, and sharded equivalence."""
        cutoff_seq = max((o.window_seq for o in observations), default=100)
        full_ingested = self._ingestor.ingest_records(
            batch_id="parity-full",
            records=observations,
            policy_version=policy.version,
            cutoff_window_seq=cutoff_seq,
        )
        full_cleaned = self._cleaner.clean_batch(full_ingested, policy)
        full_reduced = self._reducer.reduce_batch(full_cleaned, policy, weights, bias)
        full_prop = self._scheduler.compute_step(full_reduced, policy, weights, bias, step_index)
        full_outcome = ModeOutcome(
            mode="full_batch",
            active_count=full_prop.active_count,
            next_weights=full_prop.next_weights,
            next_bias=full_prop.next_bias,
            mean_loss=full_prop.mean_loss,
            grad_norm=full_prop.grad_norm,
        )

        per_item_chunks = [[obs] for obs in observations] if observations else [[]]
        per_item = self._run_accumulated_chunks(
            "per_item", per_item_chunks, policy, weights, bias, step_index, cutoff_seq
        )

        mb_batches = self._ingestor.split_micro_batches(full_ingested, max(1, micro_batch_size))
        micro_batch = self._run_accumulated_chunks(
            "micro_batch",
            [b.observations for b in mb_batches],
            policy,
            weights,
            bias,
            step_index,
            cutoff_seq,
        )

        shuffled_obs = list(observations)
        random.Random(seed).shuffle(shuffled_obs)
        shuffled = self._run_accumulated_chunks(
            "shuffled", [shuffled_obs], policy, weights, bias, step_index, cutoff_seq
        )

        shard_batches = self._ingestor.partition_by_shard(full_ingested, max(1, shard_count))
        sharded = self._run_accumulated_chunks(
            "sharded",
            [b.observations for b in shard_batches],
            policy,
            weights,
            bias,
            step_index,
            cutoff_seq,
        )

        outcomes = (full_outcome, per_item, micro_batch, shuffled, sharded)
        max_w_diff = 0.0
        max_b_diff = 0.0
        max_l_diff = 0.0
        counts_match = True
        for item in outcomes[1:]:
            if item.active_count != full_outcome.active_count:
                counts_match = False
            for w_a, w_b in zip(item.next_weights, full_outcome.next_weights):
                max_w_diff = max(max_w_diff, abs(w_a - w_b))
            max_b_diff = max(max_b_diff, abs(item.next_bias - full_outcome.next_bias))
            max_l_diff = max(max_l_diff, abs(item.mean_loss - full_outcome.mean_loss))

        passed = (
            counts_match
            and max_w_diff <= tolerance
            and max_b_diff <= tolerance
            and max_l_diff <= tolerance
        )
        return ParityReport(
            all_passed=passed,
            tolerance=tolerance,
            max_weight_diff=max_w_diff,
            max_bias_diff=max_b_diff,
            max_loss_diff=max_l_diff,
            outcomes=outcomes,
        )

    def run_linear_benchmark(self, items: int = 1500, batch_size: int = 50) -> BenchReport:
        """Profile throughput, P95 batch latency, and tracemalloc peak memory."""
        safe_items = max(10, items)
        safe_batch = max(1, min(batch_size, safe_items))
        store = CdqPolicyWalStore(":memory:")
        try:
            policy = store.get_active_policy()
            ckpt = store.get_checkpoint(policy.version)
            weights, bias, step_idx = ckpt.weights, ckpt.bias, ckpt.step_index
            obs = generate_synthetic_observations(count=safe_items, include_padding=False)
            cutoff = max(o.window_seq for o in obs)

            tracemalloc.start()
            t_start = time.perf_counter()
            batch_times_ms: list[float] = []
            for start in range(0, safe_items, safe_batch):
                b0 = time.perf_counter()
                chunk = obs[start : start + safe_batch]
                ing = self._ingestor.ingest_records(
                    f"bench-{start}", chunk, policy.version, cutoff_window_seq=cutoff
                )
                cln = self._cleaner.clean_batch(ing, policy)
                red = self._reducer.reduce_batch(cln, policy, weights, bias)
                prop = self._scheduler.compute_step(red, policy, weights, bias, step_idx)
                weights, bias, step_idx = prop.next_weights, prop.next_bias, prop.next_step_index
                batch_times_ms.append((time.perf_counter() - b0) * 1000.0)
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            ordered_lat = sorted(batch_times_ms)
            p95_idx = min(len(ordered_lat) - 1, int(0.95 * len(ordered_lat)))
            throughput = safe_items / max(elapsed_ms / 1000.0, 1e-9)
            return BenchReport(
                items=safe_items,
                batch_size=safe_batch,
                batches=len(batch_times_ms),
                elapsed_ms=elapsed_ms,
                throughput_items_per_sec=throughput,
                p95_batch_ms=ordered_lat[p95_idx],
                peak_kb=peak_bytes / 1024.0,
            )
        finally:
            if tracemalloc.is_tracing():
                tracemalloc.stop()
            store.close()

    def run_fault_replay(self) -> list[FaultCheckResult]:
        """Replay numerical boundary, sentinel, window leak, and version rollback faults."""
        results: list[FaultCheckResult] = []
        store = CdqPolicyWalStore(":memory:")
        try:
            pol = store.get_active_policy()
            ckpt = store.get_checkpoint(pol.version)

            # 1. Large-offset baseline parity
            offset = 1.0e8
            offset_pol = store.publish_policy(
                "cdq-pol-offset",
                {"feature_means": [offset + 995.0, 200.0, 880.0, 140.0, 150.0]},
                expected_lock_version=pol.lock_version,
            )
            offset_obs = generate_synthetic_observations(count=30, offset_temp=offset)
            parity_offset = self.run_five_way_parity(offset_obs, offset_pol, ckpt.weights, ckpt.bias)
            results.append(
                FaultCheckResult(
                    "large_offset_five_way_parity",
                    parity_offset.all_passed,
                    f"max_weight_diff={parity_offset.max_weight_diff:.2e}",
                )
            )

            # 2. Zero-variance scale & extreme values
            z_pol = store.publish_policy(
                "cdq-pol-zeroscale",
                {"feature_scales": [0.0, 20.0, 30.0, 0.0, 15.0]},
                expected_lock_version=offset_pol.lock_version,
            )
            extreme_obs = generate_synthetic_observations(count=12, include_sentinels=True)
            ing_ext = self._ingestor.ingest_records("ext-1", extreme_obs, z_pol.version)
            cln_ext = self._cleaner.clean_batch(ing_ext, z_pol)
            red_ext = self._reducer.reduce_batch(cln_ext, z_pol, ckpt.weights, ckpt.bias)
            prop_ext = self._scheduler.compute_step(red_ext, z_pol, ckpt.weights, ckpt.bias, 0)
            finite_ok = all(math.isfinite(w) for w in prop_ext.next_weights) and math.isfinite(
                prop_ext.mean_loss
            )
            results.append(
                FaultCheckResult(
                    "zero_scale_and_sentinel_guard",
                    finite_ok and cln_ext.zero_scale_dims == (0, 3),
                    f"zero_dims={cln_ext.zero_scale_dims}, active={cln_ext.active_count}",
                )
            )

            # 3. Padding & future window exclusion
            base_obs = generate_synthetic_observations(count=12, start_seq=5, include_padding=False)
            future_rec = QuenchObservation(
                record_id="CDQ-FUT-999",
                shift_id="SHIFT-C",
                chamber_id="CDQ-2",
                window_seq=999,
                event_ts=99999.0,
                red_coke_temp_c=1040.0,
                circ_gas_flow_knm3h=220.0,
                outlet_gas_temp_c=910.0,
                inlet_gas_temp_c=145.0,
                coke_flow_tph=160.0,
                steam_yield_t_per_t=1.2,
            )
            pad_rec = QuenchObservation(
                record_id="PAD-0001",
                shift_id="SHIFT-A",
                chamber_id="PAD",
                window_seq=5,
                event_ts=300.0,
                red_coke_temp_c=2000.0,
                circ_gas_flow_knm3h=500.0,
                outlet_gas_temp_c=1500.0,
                inlet_gas_temp_c=300.0,
                coke_flow_tph=300.0,
                steam_yield_t_per_t=3.0,
                sample_weight=0.0,
                is_padding=True,
            )
            pol_base, _, _ = store.rollback_policy("cdq-pol-v1", z_pol.lock_version, "reset_for_mask")
            ing_clean = self._ingestor.ingest_records("m-clean", base_obs, pol_base.version, cutoff_window_seq=10)
            ing_noisy = self._ingestor.ingest_records(
                "m-noisy", base_obs + [pad_rec, future_rec], pol_base.version, cutoff_window_seq=10
            )
            r_clean = self._reducer.reduce_batch(
                self._cleaner.clean_batch(ing_clean, pol_base), pol_base, ckpt.weights, ckpt.bias
            )
            r_noisy = self._reducer.reduce_batch(
                self._cleaner.clean_batch(ing_noisy, pol_base), pol_base, ckpt.weights, ckpt.bias
            )
            mask_exact = (
                r_clean.active_count == r_noisy.active_count
                and all(abs(a - b) <= 1e-15 for a, b in zip(r_clean.grad_w_sum, r_noisy.grad_w_sum))
            )
            results.append(
                FaultCheckResult(
                    "padding_and_future_window_zero_mask",
                    mask_exact,
                    f"active={r_noisy.active_count}, pad_masked={ing_noisy.padding_count}, future={ing_noisy.future_leaked_count}",
                )
            )

            # 4. Stale version rejection after rollback
            pol_v2 = store.publish_policy("cdq-pol-v2", {"huber_delta": 0.25}, pol_base.lock_version)
            stale_ing = self._ingestor.ingest_records("stale-b1", base_obs, pol_v2.version, cutoff_window_seq=10)
            stale_cln = self._cleaner.clean_batch(stale_ing, pol_v2)
            stale_red = self._reducer.reduce_batch(stale_cln, pol_v2, ckpt.weights, ckpt.bias)
            stale_prop = self._scheduler.compute_step(stale_red, pol_v2, ckpt.weights, ckpt.bias, 0)
            active_rb, rb_ckpt, _ = store.rollback_policy("cdq-pol-v1", pol_v2.lock_version, "stale_check")
            decision = self._gate.evaluate(
                stale_cln, stale_red, stale_prop, active_rb, rb_ckpt.weights, rb_ckpt.bias, rb_ckpt.step_index
            )
            wal_blocked = False
            try:
                store.commit_batch(
                    batch_id="stale-b1",
                    idempotency_key="stale-b1",
                    payload_hash="abc",
                    policy_version=pol_v2.version,
                    expected_ckpt_lock=rb_ckpt.lock_version,
                    status="COMMITTED",
                    new_weights=stale_prop.next_weights,
                    new_bias=stale_prop.next_bias,
                    new_step_index=1,
                    active_count=stale_red.active_count,
                    mean_loss=stale_prop.mean_loss,
                    quarantined_chambers=(),
                )
            except StalePolicyVersionError:
                wal_blocked = True
            results.append(
                FaultCheckResult(
                    "stale_version_rollback_isolation",
                    decision.action == "REJECT_STALE" and wal_blocked,
                    f"gate={decision.action}, wal_blocked={wal_blocked}",
                )
            )
        finally:
            store.close()
        return results

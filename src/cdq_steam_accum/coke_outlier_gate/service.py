"""Cross-shift divergence evaluation, chamber quarantine, deferral, and commit gate."""

from __future__ import annotations

import statistics
from typing import Mapping

from cdq_steam_accum.boiler_tree_reduce.contracts import ReducedGradient
from cdq_steam_accum.boiler_tree_reduce.service import BoilerTreeReducer, dd_finalize
from cdq_steam_accum.cdq_policy_wal.contracts import PolicySnapshot
from cdq_steam_accum.coke_outlier_gate.contracts import GateDecision
from cdq_steam_accum.flue_sentinel_clean.contracts import CleanedBatch
from cdq_steam_accum.steam_step_sched.contracts import StepProposal
from cdq_steam_accum.steam_step_sched.service import SteamStepScheduler

_DISCONNECT_REASONS = frozenset({"sentinel_thermocouple", "zero_weight"})


class CokeOutlierGate:
    """Evaluates policy currency, chamber spikes, deferral, and cross-shift divergence."""

    def __init__(
        self,
        reducer: BoilerTreeReducer | None = None,
        scheduler: SteamStepScheduler | None = None,
    ) -> None:
        self._reducer = reducer or BoilerTreeReducer()
        self._scheduler = scheduler or SteamStepScheduler()

    @staticmethod
    def _compute_shift_divergence(reduced: ReducedGradient) -> float:
        losses = [
            summary.mean_loss
            for summary in reduced.shift_summaries.values()
            if summary.active_count > 0
        ]
        if len(losses) < 2:
            return 1.0
        min_l = max(min(losses), 1e-6)
        max_l = max(losses)
        return max_l / min_l

    @staticmethod
    def _detect_anomalous_chambers(
        reduced: ReducedGradient,
        policy: PolicySnapshot,
    ) -> tuple[str, ...]:
        summaries = [
            s for s in reduced.chamber_summaries.values() if s.active_count > 0
        ]
        if not summaries:
            return ()
        median_loss = statistics.median(s.mean_loss for s in summaries)
        anomalous: list[str] = []
        for s in sorted(summaries, key=lambda item: item.key):
            extreme_spike = s.max_abs_residual > (policy.chamber_spike_threshold * 2.5)
            relative_spike = (
                len(summaries) >= 2
                and s.max_abs_residual > policy.chamber_spike_threshold
                and s.mean_loss > max(median_loss * 2.5, 1e-4)
            )
            if extreme_spike or relative_spike:
                anomalous.append(s.key)
        return tuple(anomalous)

    @staticmethod
    def _disconnected_chambers(cleaned: CleanedBatch) -> tuple[str, ...]:
        """Chambers whose non-padding samples were all isolated as disconnected probes."""
        active_chambers = {s.chamber_id for s in cleaned.samples if s.is_active}
        sentinel_chambers = {
            s.chamber_id
            for s in cleaned.samples
            if not s.is_active and s.isolation_reason in _DISCONNECT_REASONS
        }
        return tuple(sorted(c for c in sentinel_chambers if c not in active_chambers))

    @staticmethod
    def _classify_chambers(
        reduced: ReducedGradient,
        policy: PolicySnapshot,
        quarantined: frozenset[str],
    ) -> tuple[dict[str, str], dict[str, float], tuple[str, ...]]:
        """Split chambers into own-data updates, neighbor-borrowed updates, and deferrals.

        Sample-deficient chambers borrow the fleet signal only when their mean
        pseudo-residual stays within neighbor_divergence_threshold of the fleet
        reference; otherwise updating them from neighbor data would import bias,
        so the system defers them instead.
        """
        min_samples = max(1, int(policy.chamber_min_samples))
        accs = reduced.chamber_accumulators

        ref_grad_pairs: list[tuple[float, float]] = []
        for cid in sorted(accs):
            if cid in quarantined:
                continue
            acc = accs[cid]
            if acc.active_count >= min_samples:
                ref_grad_pairs.append(
                    (dd_finalize(acc.grad_b_hi, acc.grad_b_lo), dd_finalize(acc.weight_hi, acc.weight_lo))
                )
        ref_weight = sum(w for _, w in ref_grad_pairs)
        fleet_ref = sum(g for g, _ in ref_grad_pairs) / ref_weight if ref_weight > 0.0 else 0.0

        actions: dict[str, str] = {}
        divergences: dict[str, float] = {}
        deferred: list[str] = []
        for cid in sorted(accs):
            if cid in quarantined:
                continue
            acc = accs[cid]
            weight_sum = dd_finalize(acc.weight_hi, acc.weight_lo)
            if acc.active_count >= min_samples:
                actions[cid] = "own"
            elif acc.active_count > 0 and weight_sum > 0.0:
                mean_residual = dd_finalize(acc.grad_b_hi, acc.grad_b_lo) / weight_sum
                divergence = abs(mean_residual - fleet_ref)
                divergences[cid] = divergence
                if divergence <= policy.neighbor_divergence_threshold:
                    actions[cid] = "borrow"
                else:
                    deferred.append(cid)
        return actions, divergences, tuple(deferred)

    def evaluate(
        self,
        cleaned: CleanedBatch,
        reduced: ReducedGradient,
        proposal: StepProposal,
        active_policy: PolicySnapshot,
        current_weights: tuple[float, ...],
        current_bias: float,
        step_index: int,
        chamber_offsets: Mapping[str, float] | None = None,
    ) -> GateDecision:
        """Arbitrate whether a batch update is committed, partially quarantined, deferred, or rejected."""
        if (
            cleaned.policy_version != active_policy.version
            or cleaned.policy_checksum != active_policy.checksum
            or reduced.policy_version != active_policy.version
            or proposal.policy_version != active_policy.version
        ):
            return GateDecision(
                batch_id=cleaned.batch_id,
                action="REJECT_STALE",
                policy_version=active_policy.version,
                quarantined_chambers=(),
                shift_divergence_ratio=0.0,
                shift_divergence_warning=False,
                reason=(
                    f"Batch policy '{cleaned.policy_version}' mismatches active policy "
                    f"'{active_policy.version}'."
                ),
                final_reduction=None,
                final_proposal=None,
            )

        total_samples = len(cleaned.samples)
        if cleaned.active_count <= 0:
            disconnected = self._disconnected_chambers(cleaned)
            if disconnected:
                return GateDecision(
                    batch_id=cleaned.batch_id,
                    action="DEFERRED",
                    policy_version=active_policy.version,
                    quarantined_chambers=(),
                    shift_divergence_ratio=1.0,
                    shift_divergence_warning=False,
                    reason=(
                        "No valid readings remain; disconnected chambers deferred: "
                        + ", ".join(disconnected)
                        + "."
                    ),
                    final_reduction=reduced,
                    final_proposal=None,
                    deferred_chambers=disconnected,
                )
            return GateDecision(
                batch_id=cleaned.batch_id,
                action="SKIP_EMPTY",
                policy_version=active_policy.version,
                quarantined_chambers=(),
                shift_divergence_ratio=1.0,
                shift_divergence_warning=False,
                reason="No active samples after masking.",
                final_reduction=reduced,
                final_proposal=None,
            )

        # Disconnected-probe (sentinel) samples must not stall healthy chambers:
        # they are excluded from the effective denominator before ratio gating.
        effective_total = max(1, total_samples - cleaned.sentinel_isolated_count)
        active_ratio = cleaned.active_count / effective_total
        if active_ratio < active_policy.min_active_ratio:
            return GateDecision(
                batch_id=cleaned.batch_id,
                action="SKIP_EMPTY",
                policy_version=active_policy.version,
                quarantined_chambers=(),
                shift_divergence_ratio=1.0,
                shift_divergence_warning=False,
                reason=(
                    f"Active sample ratio {active_ratio:.3f} below minimum "
                    f"{active_policy.min_active_ratio:.3f}."
                ),
                final_reduction=reduced,
                final_proposal=None,
            )

        quarantined = self._detect_anomalous_chambers(reduced, active_policy)
        quarantined_set = frozenset(quarantined)
        chamber_actions, chamber_divergences, divergent_deferred = self._classify_chambers(
            reduced, active_policy, quarantined_set
        )
        disconnected = self._disconnected_chambers(cleaned)
        deferred = tuple(sorted(set(quarantined) | set(divergent_deferred) | set(disconnected)))

        final_red = reduced
        if deferred:
            final_red = self._reducer.reduce_batch(
                cleaned,
                active_policy,
                current_weights,
                current_bias,
                exclude_chambers=frozenset(deferred),
                chamber_offsets=chamber_offsets,
            )

        if final_red.active_count <= 0:
            return GateDecision(
                batch_id=cleaned.batch_id,
                action="DEFERRED",
                policy_version=active_policy.version,
                quarantined_chambers=quarantined,
                shift_divergence_ratio=self._compute_shift_divergence(reduced),
                shift_divergence_warning=True,
                reason="No updatable chambers remain after quarantine/deferral; batch deferred.",
                final_reduction=reduced,
                final_proposal=None,
                deferred_chambers=deferred,
                chamber_actions={},
                chamber_divergences=chamber_divergences,
            )

        final_prop = proposal
        if final_red is not reduced:
            final_prop = self._scheduler.compute_step(
                final_red, active_policy, current_weights, current_bias, step_index
            )
        action = "QUARANTINE_PARTIAL" if quarantined else "COMMIT"
        if deferred:
            reason = f"Deferred chambers: {', '.join(deferred)}; committed updatable chambers."
        else:
            reason = "All active shifts and quench chambers passed stability checks."
        if quarantined:
            reason = f"Quarantined anomalous chambers: {', '.join(quarantined)}. " + reason

        divergence = self._compute_shift_divergence(final_red)
        div_warn = divergence > active_policy.max_shift_divergence
        if div_warn and action == "COMMIT":
            reason += (
                f" Committed with cross-shift divergence warning (ratio={divergence:.2f} > "
                f"{active_policy.max_shift_divergence:.2f})."
            )

        return GateDecision(
            batch_id=cleaned.batch_id,
            action=action,
            policy_version=active_policy.version,
            quarantined_chambers=quarantined,
            shift_divergence_ratio=divergence,
            shift_divergence_warning=div_warn,
            reason=reason,
            final_reduction=final_red,
            final_proposal=final_prop,
            deferred_chambers=deferred,
            chamber_actions=chamber_actions,
            chamber_divergences=chamber_divergences,
        )

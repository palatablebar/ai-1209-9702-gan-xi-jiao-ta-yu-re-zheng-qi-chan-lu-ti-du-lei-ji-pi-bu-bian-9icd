"""Cross-shift divergence evaluation, chamber quarantine, and commit gate."""

from __future__ import annotations

import statistics

from cdq_steam_accum.boiler_tree_reduce.contracts import ReducedGradient
from cdq_steam_accum.boiler_tree_reduce.service import BoilerTreeReducer
from cdq_steam_accum.cdq_policy_wal.contracts import PolicySnapshot
from cdq_steam_accum.coke_outlier_gate.contracts import GateDecision
from cdq_steam_accum.flue_sentinel_clean.contracts import CleanedBatch
from cdq_steam_accum.steam_step_sched.contracts import StepProposal
from cdq_steam_accum.steam_step_sched.service import SteamStepScheduler


class CokeOutlierGate:
    """Evaluates policy currency, chamber spikes, and cross-shift divergence."""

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

    def evaluate(
        self,
        cleaned: CleanedBatch,
        reduced: ReducedGradient,
        proposal: StepProposal,
        active_policy: PolicySnapshot,
        current_weights: tuple[float, ...],
        current_bias: float,
        step_index: int,
    ) -> GateDecision:
        """Arbitrate whether a batch update is committed, partially quarantined, or rejected."""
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
        active_ratio = (cleaned.active_count / total_samples) if total_samples > 0 else 0.0
        if cleaned.active_count <= 0 or active_ratio < active_policy.min_active_ratio:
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
        final_red = reduced
        final_prop = proposal
        action = "COMMIT"
        reason = "All active shifts and quench chambers passed stability checks."

        if quarantined:
            exclude_set = frozenset(quarantined)
            filtered_red = self._reducer.reduce_batch(
                cleaned,
                active_policy,
                current_weights,
                current_bias,
                exclude_chambers=exclude_set,
            )
            if filtered_red.active_count > 0:
                final_red = filtered_red
                final_prop = self._scheduler.compute_step(
                    filtered_red, active_policy, current_weights, current_bias, step_index
                )
                action = "QUARANTINE_PARTIAL"
                reason = f"Quarantined anomalous chambers: {', '.join(quarantined)}."
            else:
                return GateDecision(
                    batch_id=cleaned.batch_id,
                    action="SKIP_EMPTY",
                    policy_version=active_policy.version,
                    quarantined_chambers=quarantined,
                    shift_divergence_ratio=self._compute_shift_divergence(reduced),
                    shift_divergence_warning=True,
                    reason="All active chambers exceeded anomaly thresholds; batch deferred.",
                    final_reduction=reduced,
                    final_proposal=None,
                )

        divergence = self._compute_shift_divergence(final_red)
        div_warn = divergence > active_policy.max_shift_divergence
        if div_warn and action == "COMMIT":
            reason = (
                f"Committed with cross-shift divergence warning (ratio={divergence:.2f} > "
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
        )

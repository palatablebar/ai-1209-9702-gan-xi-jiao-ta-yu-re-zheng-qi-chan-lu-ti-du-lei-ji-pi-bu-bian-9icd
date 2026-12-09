"""Huber gradient norm clipping, step decay schedule, and multi-microbatch accumulator."""

from __future__ import annotations

import math

from cdq_steam_accum.boiler_tree_reduce.contracts import ReducedGradient
from cdq_steam_accum.boiler_tree_reduce.service import BoilerTreeReducer, dd_finalize
from cdq_steam_accum.cdq_policy_wal.contracts import ChamberState, PolicySnapshot
from cdq_steam_accum.steam_step_sched.contracts import (
    ChamberOffsetProposal,
    SchedulePolicyMismatchError,
    StepProposal,
)


class SteamStepScheduler:
    """Applies gradient normalization, L2 norm clipping, and decayed step updates."""

    @staticmethod
    def effective_lr(policy: PolicySnapshot, step_index: int) -> float:
        """Compute deterministic inverse-decay learning rate for the given step index."""
        safe_step = max(0, step_index)
        denom = 1.0 + max(0.0, policy.lr_decay) * safe_step
        return max(1e-7, policy.base_lr / denom)

    @staticmethod
    def clip_gradients(
        grad_w: tuple[float, ...],
        grad_b: float,
        max_norm: float,
    ) -> tuple[tuple[float, ...], float, float, bool]:
        """Clip (grad_w, grad_b) to global L2 norm <= max_norm."""
        sq_sum = grad_b * grad_b
        for g in grad_w:
            sq_sum += g * g
        norm = math.sqrt(sq_sum)
        if not math.isfinite(norm):
            return (0.0,) * len(grad_w), 0.0, 0.0, True
        if max_norm > 0.0 and norm > max_norm:
            scale = max_norm / norm
            return tuple(g * scale for g in grad_w), grad_b * scale, norm, True
        return grad_w, grad_b, norm, False

    def compute_step(
        self,
        reduced: ReducedGradient,
        policy: PolicySnapshot,
        current_weights: tuple[float, ...],
        current_bias: float,
        step_index: int,
    ) -> StepProposal:
        """Compute deterministic parameter update from a ReducedGradient."""
        if reduced.policy_version != policy.version or reduced.policy_checksum != policy.checksum:
            raise SchedulePolicyMismatchError(
                f"ReducedGradient policy '{reduced.policy_version}' ({reduced.policy_checksum}) "
                f"does not match active policy '{policy.version}' ({policy.checksum})."
            )

        if reduced.active_count <= 0 or reduced.weight_sum <= 0.0:
            return StepProposal(
                batch_id=reduced.batch_id,
                policy_version=policy.version,
                policy_checksum=policy.checksum,
                prev_step_index=step_index,
                next_step_index=step_index,
                next_weights=current_weights,
                next_bias=current_bias,
                mean_grad_w=(0.0,) * len(current_weights),
                mean_grad_b=0.0,
                mean_loss=0.0,
                grad_norm=0.0,
                clipped=False,
                applied_lr=0.0,
                active_count=0,
                weight_sum=0.0,
            )

        inv_w = 1.0 / reduced.weight_sum
        raw_mean_w = tuple(g * inv_w for g in reduced.grad_w_sum)
        raw_mean_b = reduced.grad_b_sum * inv_w
        mean_loss = reduced.loss_sum * inv_w

        clipped_w, clipped_b, raw_norm, was_clipped = self.clip_gradients(
            raw_mean_w, raw_mean_b, policy.max_grad_norm
        )
        lr = self.effective_lr(policy, step_index)
        next_weights = tuple(w - lr * g for w, g in zip(current_weights, clipped_w))
        next_bias = current_bias - lr * clipped_b

        return StepProposal(
            batch_id=reduced.batch_id,
            policy_version=policy.version,
            policy_checksum=policy.checksum,
            prev_step_index=step_index,
            next_step_index=step_index + 1,
            next_weights=next_weights,
            next_bias=next_bias,
            mean_grad_w=clipped_w,
            mean_grad_b=clipped_b,
            mean_loss=mean_loss,
            grad_norm=raw_norm,
            clipped=was_clipped,
            applied_lr=lr,
            active_count=reduced.active_count,
            weight_sum=reduced.weight_sum,
        )

    def compute_chamber_offsets(
        self,
        reduced: ReducedGradient,
        policy: PolicySnapshot,
        chamber_states: dict[str, ChamberState],
        chamber_actions: dict[str, str],
        step_index: int,
    ) -> dict[str, ChamberOffsetProposal]:
        """Compute per-chamber bias-offset updates from the canonical chamber accumulators.

        Chambers marked "own" update from their samples alone; chambers marked
        "borrow" blend their samples with a shrinkage pull toward the fleet model
        (offset 0) using the policy's neighbor_borrow_strength pseudo-count.
        """
        if reduced.policy_version != policy.version or reduced.policy_checksum != policy.checksum:
            raise SchedulePolicyMismatchError(
                f"ReducedGradient policy '{reduced.policy_version}' ({reduced.policy_checksum}) "
                f"does not match active policy '{policy.version}' ({policy.checksum})."
            )
        lr = self.effective_lr(policy, step_index)
        borrow_strength = max(0.0, policy.neighbor_borrow_strength)
        updates: dict[str, ChamberOffsetProposal] = {}
        for chamber_id in sorted(chamber_actions):
            action = chamber_actions[chamber_id]
            if action not in {"own", "borrow"}:
                continue
            acc = reduced.chamber_accumulators.get(chamber_id)
            if acc is None or acc.active_count <= 0:
                continue
            weight_sum = dd_finalize(acc.weight_hi, acc.weight_lo)
            if weight_sum <= 0.0:
                continue
            grad_b_sum = dd_finalize(acc.grad_b_hi, acc.grad_b_lo)
            prev_state = chamber_states.get(chamber_id)
            prev_offset = prev_state.offset if prev_state is not None else 0.0
            if action == "borrow" and borrow_strength > 0.0:
                mean_grad = (grad_b_sum + borrow_strength * prev_offset) / (weight_sum + borrow_strength)
            else:
                mean_grad = grad_b_sum / weight_sum
            if not math.isfinite(mean_grad):
                mean_grad = 0.0
            if policy.max_grad_norm > 0.0 and abs(mean_grad) > policy.max_grad_norm:
                mean_grad = math.copysign(policy.max_grad_norm, mean_grad)
            next_offset = prev_offset - lr * mean_grad
            updates[chamber_id] = ChamberOffsetProposal(
                chamber_id=chamber_id,
                action=action,
                prev_offset=prev_offset,
                next_offset=next_offset,
                active_count=acc.active_count,
                weight_sum=weight_sum,
                applied_lr=lr,
            )
        return updates


class MicroBatchAccumulator:
    """Accumulates partial ReducedGradients across micro-batches under one policy snapshot."""

    def __init__(self, policy: PolicySnapshot, reducer: BoilerTreeReducer | None = None) -> None:
        self._policy = policy
        self._reducer = reducer or BoilerTreeReducer()
        self._partials: list[ReducedGradient] = []

    @property
    def policy(self) -> PolicySnapshot:
        return self._policy

    @property
    def partial_count(self) -> int:
        return len(self._partials)

    def add_partial(self, partial: ReducedGradient) -> None:
        """Register a micro-batch or shard reduction after verifying policy version."""
        if partial.policy_version != self._policy.version or partial.policy_checksum != self._policy.checksum:
            raise SchedulePolicyMismatchError(
                f"Accumulated partial '{partial.batch_id}' policy '{partial.policy_version}' "
                f"mismatches accumulator policy '{self._policy.version}'."
            )
        self._partials.append(partial)

    def flush(
        self,
        batch_id: str,
        current_weights: tuple[float, ...],
        current_bias: float,
        step_index: int,
        scheduler: SteamStepScheduler | None = None,
    ) -> tuple[ReducedGradient, StepProposal]:
        """Merge all accumulated partials and compute a single invariant parameter update."""
        merged = self._reducer.merge_reductions(batch_id, self._policy, self._partials)
        sched = scheduler or SteamStepScheduler()
        proposal = sched.compute_step(merged, self._policy, current_weights, current_bias, step_index)
        self._partials.clear()
        return merged, proposal

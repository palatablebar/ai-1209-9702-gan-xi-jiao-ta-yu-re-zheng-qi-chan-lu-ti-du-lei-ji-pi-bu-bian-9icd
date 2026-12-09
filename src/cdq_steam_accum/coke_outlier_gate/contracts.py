"""Data contracts for CDQ outlier gating and cross-shift divergence checks."""

from dataclasses import dataclass

from cdq_steam_accum.boiler_tree_reduce.contracts import ReducedGradient
from cdq_steam_accum.steam_step_sched.contracts import StepProposal


@dataclass(frozen=True)
class GateDecision:
    """Arbitration verdict determining commit, partial quarantine, or stale rejection."""

    batch_id: str
    action: str  # COMMIT | QUARANTINE_PARTIAL | REJECT_STALE | SKIP_EMPTY
    policy_version: str
    quarantined_chambers: tuple[str, ...]
    shift_divergence_ratio: float
    shift_divergence_warning: bool
    reason: str
    final_reduction: ReducedGradient | None
    final_proposal: StepProposal | None

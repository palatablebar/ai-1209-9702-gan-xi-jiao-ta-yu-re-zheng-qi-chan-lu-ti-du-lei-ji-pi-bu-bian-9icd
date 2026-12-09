"""Data contracts for CDQ step-size scheduling and gradient clipping."""

from dataclasses import dataclass


class SchedulePolicyMismatchError(RuntimeError):
    """Raised when a scheduled gradient step mismatches the active policy."""


@dataclass(frozen=True)
class StepProposal:
    """Proposed parameter update after gradient normalization, clipping, and decay."""

    batch_id: str
    policy_version: str
    policy_checksum: str
    prev_step_index: int
    next_step_index: int
    next_weights: tuple[float, ...]
    next_bias: float
    mean_grad_w: tuple[float, ...]
    mean_grad_b: float
    mean_loss: float
    grad_norm: float
    clipped: bool
    applied_lr: float
    active_count: int
    weight_sum: float


@dataclass(frozen=True)
class ChamberOffsetProposal:
    """Deterministic per-chamber bias-offset update (own data or neighbor-borrowed)."""

    chamber_id: str
    action: str  # "own" | "borrow"
    prev_offset: float
    next_offset: float
    active_count: int
    weight_sum: float
    applied_lr: float

    def to_dict(self) -> dict[str, object]:
        """Serialize the chamber offset update for JSON payloads."""
        return {
            "chamber_id": self.chamber_id,
            "action": self.action,
            "prev_offset": self.prev_offset,
            "next_offset": self.next_offset,
            "active_count": self.active_count,
            "weight_sum": self.weight_sum,
            "applied_lr": self.applied_lr,
        }

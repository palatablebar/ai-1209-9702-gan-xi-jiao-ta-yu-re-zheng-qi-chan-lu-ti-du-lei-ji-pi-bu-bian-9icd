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

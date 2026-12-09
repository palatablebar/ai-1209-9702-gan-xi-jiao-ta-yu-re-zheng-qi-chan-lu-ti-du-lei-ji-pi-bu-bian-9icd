"""Data contracts for pairwise binary-tree CDQ gradient reduction."""

from dataclasses import dataclass, field


class ReductionPolicyError(RuntimeError):
    """Raised when a reduction encounters mismatched policy version or checksum."""


@dataclass(frozen=True)
class CompensatedAccumulator:
    """Double-double compensated accumulator vector for deterministic tree merges."""

    grad_w_hi: tuple[float, ...]
    grad_w_lo: tuple[float, ...]
    grad_b_hi: float
    grad_b_lo: float
    loss_hi: float
    loss_lo: float
    weight_hi: float
    weight_lo: float
    active_count: int


@dataclass(frozen=True)
class SampleGradient:
    """Per-sample gradient and loss contribution prior to tree reduction."""

    canonical_key: tuple[str, int, str, str]
    shift_id: str
    chamber_id: str
    grad_w: tuple[float, ...]
    grad_b: float
    weighted_loss: float
    weight: float
    abs_residual: float


@dataclass(frozen=True)
class ChamberSummary:
    """Aggregated residual and sample count summary for a chamber or shift."""

    key: str
    active_count: int
    weight_sum: float
    loss_sum: float
    max_abs_residual: float

    @property
    def mean_loss(self) -> float:
        if self.weight_sum <= 0.0:
            return 0.0
        return self.loss_sum / self.weight_sum


@dataclass(frozen=True)
class ReducedGradient:
    """Deterministic reduction result invariant to batch size, ordering, and sharding."""

    batch_id: str
    policy_version: str
    policy_checksum: str
    accumulator: CompensatedAccumulator
    grad_w_sum: tuple[float, ...]
    grad_b_sum: float
    loss_sum: float
    weight_sum: float
    active_count: int
    shift_summaries: dict[str, ChamberSummary] = field(default_factory=dict)
    chamber_summaries: dict[str, ChamberSummary] = field(default_factory=dict)
    chamber_accumulators: dict[str, CompensatedAccumulator] = field(default_factory=dict)

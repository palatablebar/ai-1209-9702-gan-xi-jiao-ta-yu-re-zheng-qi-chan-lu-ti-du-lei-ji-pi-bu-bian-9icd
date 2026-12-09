"""Data contracts for CDQ parity verification, benchmarking, and fault replay."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModeOutcome:
    """Numerical outcome for a single batching/partitioning execution mode."""

    mode: str
    active_count: int
    next_weights: tuple[float, ...]
    next_bias: float
    mean_loss: float
    grad_norm: float


@dataclass(frozen=True)
class ParityReport:
    """Five-way parity verification result across all execution strategies."""

    all_passed: bool
    tolerance: float
    max_weight_diff: float
    max_bias_diff: float
    max_loss_diff: float
    outcomes: tuple[ModeOutcome, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize parity verification metrics for JSON output."""
        return {
            "all_passed": self.all_passed,
            "tolerance": self.tolerance,
            "max_weight_diff": self.max_weight_diff,
            "max_bias_diff": self.max_bias_diff,
            "max_loss_diff": self.max_loss_diff,
            "modes": [
                {
                    "mode": o.mode,
                    "active_count": o.active_count,
                    "next_bias": o.next_bias,
                    "mean_loss": o.mean_loss,
                    "grad_norm": o.grad_norm,
                }
                for o in self.outcomes
            ],
        }


@dataclass(frozen=True)
class ChamberModeOutcome:
    """Per-mode chamber gating and offset outcome for decision parity checks."""

    mode: str
    action: str
    quarantined: tuple[str, ...]
    deferred: tuple[str, ...]
    chamber_actions: dict[str, str] = field(default_factory=dict)
    chamber_offsets: dict[str, float] = field(default_factory=dict)
    next_weights: tuple[float, ...] = ()
    next_bias: float = 0.0


@dataclass(frozen=True)
class ChamberParityReport:
    """Five-mode equivalence report for chamber decisions and per-chamber parameters."""

    all_passed: bool
    decisions_match: bool
    tolerance: float
    max_offset_diff: float
    max_weight_diff: float
    max_bias_diff: float
    outcomes: tuple[ChamberModeOutcome, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize chamber parity metrics for JSON output."""
        return {
            "all_passed": self.all_passed,
            "decisions_match": self.decisions_match,
            "tolerance": self.tolerance,
            "max_offset_diff": self.max_offset_diff,
            "max_weight_diff": self.max_weight_diff,
            "max_bias_diff": self.max_bias_diff,
            "modes": [
                {
                    "mode": o.mode,
                    "action": o.action,
                    "quarantined": list(o.quarantined),
                    "deferred": list(o.deferred),
                    "chamber_actions": dict(o.chamber_actions),
                    "chamber_offsets": dict(o.chamber_offsets),
                }
                for o in self.outcomes
            ],
        }


@dataclass(frozen=True)
class BenchReport:
    """Linear latency and tracemalloc memory profile for CDQ batch reduction."""

    items: int
    batch_size: int
    batches: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_kb: float

    def to_dict(self) -> dict[str, object]:
        """Serialize benchmark metrics for JSON output."""
        return {
            "items": self.items,
            "batch_size": self.batch_size,
            "batches": self.batches,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_batch_ms": round(self.p95_batch_ms, 3),
            "peak_kb": round(self.peak_kb, 2),
        }


@dataclass(frozen=True)
class FaultCheckResult:
    """Outcome of a single fault-injection replay scenario."""

    scenario: str
    passed: bool
    detail: str

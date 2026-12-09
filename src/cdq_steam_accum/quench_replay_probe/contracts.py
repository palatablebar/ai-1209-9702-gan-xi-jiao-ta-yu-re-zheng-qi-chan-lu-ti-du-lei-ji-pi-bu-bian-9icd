"""Data contracts for CDQ parity verification, benchmarking, and fault replay."""

from dataclasses import dataclass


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

"""Data contracts for CDQ quench window batch ingestion."""

from dataclasses import dataclass, field


class BatchIngestError(ValueError):
    """Raised when an incoming CDQ batch payload violates structural requirements."""


@dataclass(frozen=True)
class QuenchObservation:
    """Single CDQ red-coke circulation gas and boiler steam yield observation."""

    record_id: str
    shift_id: str
    chamber_id: str
    window_seq: int
    event_ts: float
    red_coke_temp_c: float
    circ_gas_flow_knm3h: float
    outlet_gas_temp_c: float
    inlet_gas_temp_c: float
    coke_flow_tph: float
    steam_yield_t_per_t: float
    sample_weight: float = 1.0
    is_padding: bool = False
    future_leaked: bool = False
    shard_tag: str = ""

    def feature_tuple(self) -> tuple[float, float, float, float, float]:
        """Return the raw 5-dimensional sensor feature tuple."""
        return (
            self.red_coke_temp_c,
            self.circ_gas_flow_knm3h,
            self.outlet_gas_temp_c,
            self.inlet_gas_temp_c,
            self.coke_flow_tph,
        )

    def canonical_key(self) -> tuple[str, int, str, str]:
        """Return a deterministic ordering key invariant to arrival order."""
        return (self.shift_id, self.window_seq, self.chamber_id, self.record_id)


@dataclass(frozen=True)
class WindowConfig:
    """Shift window cutoff and ingestion policy parameters."""

    cutoff_window_seq: int = 100
    max_event_ts: float = 1_000_000_000.0
    allowed_shifts: tuple[str, ...] = ("SHIFT-A", "SHIFT-B", "SHIFT-C")
    default_shard_by: str = "chamber"


@dataclass(frozen=True)
class IngestBatch:
    """Normalized ingestion batch with shift tagging and boundary flags."""

    batch_id: str
    idempotency_key: str
    policy_version: str
    cutoff_window_seq: int
    observations: tuple[QuenchObservation, ...]
    total_count: int
    padding_count: int
    future_leaked_count: int
    shift_counts: dict[str, int] = field(default_factory=dict)
    shard_label: str = "all"

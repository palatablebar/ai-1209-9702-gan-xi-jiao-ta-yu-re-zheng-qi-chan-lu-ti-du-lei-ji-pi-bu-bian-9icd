"""Data contracts for CDQ flue gas feature scaling and sentinel isolation."""

from dataclasses import dataclass


class SentinelPolicyMismatchError(RuntimeError):
    """Raised when batch ingestion version does not match active policy snapshot."""


@dataclass(frozen=True)
class CleanedSample:
    """Scaled, masked CDQ observation ready for deterministic tree reduction."""

    record_id: str
    shift_id: str
    chamber_id: str
    window_seq: int
    scaled_features: tuple[float, ...]
    target_steam: float
    effective_weight: float
    is_active: bool
    isolation_reason: str = ""

    def canonical_key(self) -> tuple[str, int, str, str]:
        """Return canonical ordering key matching QuenchObservation."""
        return (self.shift_id, self.window_seq, self.chamber_id, self.record_id)


@dataclass(frozen=True)
class CleanedBatch:
    """Cleaned CDQ batch bound to a specific policy version and checksum."""

    batch_id: str
    idempotency_key: str
    policy_version: str
    policy_checksum: str
    samples: tuple[CleanedSample, ...]
    active_count: int
    padding_masked_count: int
    sentinel_isolated_count: int
    future_isolated_count: int
    zero_scale_dims: tuple[int, ...]

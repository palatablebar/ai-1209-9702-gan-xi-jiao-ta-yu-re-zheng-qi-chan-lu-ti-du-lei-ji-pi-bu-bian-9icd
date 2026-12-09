"""Data contracts and errors for the CDQ policy WAL ledger."""

from dataclasses import dataclass


class OptimisticLockError(RuntimeError):
    """Raised when a policy or checkpoint update encounters a lock version mismatch."""


class IdempotencyConflictError(ValueError):
    """Raised when a batch_id is replayed with a mismatched payload digest."""


class PolicyNotFoundError(LookupError):
    """Raised when a requested policy version does not exist in the ledger."""


class StalePolicyVersionError(RuntimeError):
    """Raised when an operation references an inactive or rolled-back policy version."""


@dataclass(frozen=True)
class PolicySnapshot:
    """Immutable snapshot of an active or historical CDQ calibration policy."""

    version: str
    lock_version: int
    checksum: str
    feature_means: tuple[float, ...]
    feature_scales: tuple[float, ...]
    huber_delta: float
    base_lr: float
    lr_decay: float
    max_grad_norm: float
    min_active_ratio: float
    max_shift_divergence: float
    chamber_spike_threshold: float
    sentinel_values: tuple[float, ...]
    is_active: bool = True

    def to_dict(self) -> dict[str, object]:
        """Serialize policy fields for JSON payloads."""
        return {
            "version": self.version,
            "lock_version": self.lock_version,
            "checksum": self.checksum,
            "feature_means": list(self.feature_means),
            "feature_scales": list(self.feature_scales),
            "huber_delta": self.huber_delta,
            "base_lr": self.base_lr,
            "lr_decay": self.lr_decay,
            "max_grad_norm": self.max_grad_norm,
            "min_active_ratio": self.min_active_ratio,
            "max_shift_divergence": self.max_shift_divergence,
            "chamber_spike_threshold": self.chamber_spike_threshold,
            "sentinel_values": list(self.sentinel_values),
            "is_active": self.is_active,
        }


@dataclass(frozen=True)
class CheckpointState:
    """Committed regression parameters bound to a policy version."""

    ckpt_id: int
    policy_version: str
    step_index: int
    weights: tuple[float, ...]
    bias: float
    lock_version: int

    def to_dict(self) -> dict[str, object]:
        """Serialize checkpoint state for JSON payloads."""
        return {
            "ckpt_id": self.ckpt_id,
            "policy_version": self.policy_version,
            "step_index": self.step_index,
            "weights": list(self.weights),
            "bias": self.bias,
            "lock_version": self.lock_version,
        }


@dataclass(frozen=True)
class BatchReceipt:
    """Persistent commit receipt for a processed CDQ batch."""

    batch_id: str
    idempotency_key: str
    payload_hash: str
    policy_version: str
    status: str
    step_index: int
    active_count: int
    mean_loss: float
    quarantined_chambers: tuple[str, ...]
    idempotent_replay: bool = False

    def to_dict(self) -> dict[str, object]:
        """Serialize receipt fields for JSON responses."""
        return {
            "batch_id": self.batch_id,
            "idempotency_key": self.idempotency_key,
            "payload_hash": self.payload_hash,
            "policy_version": self.policy_version,
            "status": self.status,
            "step_index": self.step_index,
            "active_count": self.active_count,
            "mean_loss": self.mean_loss,
            "quarantined_chambers": list(self.quarantined_chambers),
            "idempotent_replay": self.idempotent_replay,
        }


@dataclass(frozen=True)
class AuditRecord:
    """Immutable audit log entry from the SQLite WAL ledger."""

    seq: int
    event_type: str
    policy_version: str
    batch_id: str
    detail: dict[str, object]
    created_at: str

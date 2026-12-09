"""Data contracts and errors for the CDQ policy WAL ledger."""

from dataclasses import dataclass, field


class OptimisticLockError(RuntimeError):
    """Raised when a policy or checkpoint update encounters a lock version mismatch."""


class IdempotencyConflictError(ValueError):
    """Raised when a batch_id is replayed with a mismatched payload digest."""


class PolicyNotFoundError(LookupError):
    """Raised when a requested policy version does not exist in the ledger."""


class StalePolicyVersionError(RuntimeError):
    """Raised when an operation references an inactive or rolled-back policy version."""


@dataclass(frozen=True)
class ChamberState:
    """Persistent per-chamber regression offset and cumulative sample statistics."""

    chamber_id: str
    offset: float = 0.0
    cum_samples: int = 0
    cum_weight: float = 0.0

    def to_dict(self) -> dict[str, object]:
        """Serialize chamber state for JSON payloads."""
        return {
            "chamber_id": self.chamber_id,
            "offset": self.offset,
            "cum_samples": self.cum_samples,
            "cum_weight": self.cum_weight,
        }

    @staticmethod
    def from_dict(chamber_id: str, raw: dict[str, object]) -> "ChamberState":
        """Rebuild a ChamberState from its JSON mapping."""
        return ChamberState(
            chamber_id=chamber_id,
            offset=float(raw.get("offset", 0.0)),
            cum_samples=int(raw.get("cum_samples", 0)),
            cum_weight=float(raw.get("cum_weight", 0.0)),
        )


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
    chamber_min_samples: int = 4
    neighbor_borrow_strength: float = 4.0
    neighbor_divergence_threshold: float = 0.12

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
            "chamber_min_samples": self.chamber_min_samples,
            "neighbor_borrow_strength": self.neighbor_borrow_strength,
            "neighbor_divergence_threshold": self.neighbor_divergence_threshold,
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
    chambers: dict[str, ChamberState] = field(default_factory=dict)
    deferred_chambers: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        """Serialize checkpoint state for JSON payloads."""
        return {
            "ckpt_id": self.ckpt_id,
            "policy_version": self.policy_version,
            "step_index": self.step_index,
            "weights": list(self.weights),
            "bias": self.bias,
            "lock_version": self.lock_version,
            "chambers": {cid: state.to_dict() for cid, state in sorted(self.chambers.items())},
            "deferred_chambers": list(self.deferred_chambers),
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
    deferred_chambers: tuple[str, ...] = ()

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
            "deferred_chambers": list(self.deferred_chambers),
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

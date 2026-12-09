"""SQLite WAL ledger for CDQ policy versioning, checkpoints, and rollback isolation."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cdq_steam_accum.cdq_policy_wal.contracts import (
    AuditRecord,
    BatchReceipt,
    CheckpointState,
    IdempotencyConflictError,
    OptimisticLockError,
    PolicyNotFoundError,
    PolicySnapshot,
    StalePolicyVersionError,
)

FALLBACK_DEFAULTS: dict[str, Any] = {
    "policy_version": "cdq-pol-v1",
    "feature_means": [995.0, 200.0, 880.0, 140.0, 150.0],
    "feature_scales": [25.0, 20.0, 30.0, 8.0, 15.0],
    "huber_delta": 0.15,
    "base_lr": 0.08,
    "lr_decay": 0.05,
    "max_grad_norm": 1.5,
    "min_active_ratio": 0.25,
    "max_shift_divergence": 4.0,
    "chamber_spike_threshold": 0.45,
    "sentinel_values": [-999.0, -9999.0, 9999.0],
}


def load_default_policy_params(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load default CDQ policy configuration from disk or fallback constants."""
    candidates = []
    if config_path is not None:
        candidates.append(Path(config_path))
    candidates.append(Path(__file__).resolve().parents[3] / "config" / "defaults.json")
    for path in candidates:
        if path.is_file():
            with path.open("r", encoding="utf-8") as handle:
                loaded = json.load(handle)
            merged = dict(FALLBACK_DEFAULTS)
            merged.update(loaded)
            return merged
    return dict(FALLBACK_DEFAULTS)


def compute_policy_checksum(params: dict[str, Any]) -> str:
    """Compute a stable SHA-256 prefix digest over normalized policy parameters."""
    canonical = {
        "feature_means": [float(v) for v in params["feature_means"]],
        "feature_scales": [float(v) for v in params["feature_scales"]],
        "huber_delta": float(params["huber_delta"]),
        "base_lr": float(params["base_lr"]),
        "lr_decay": float(params["lr_decay"]),
        "max_grad_norm": float(params["max_grad_norm"]),
        "min_active_ratio": float(params["min_active_ratio"]),
        "max_shift_divergence": float(params["max_shift_divergence"]),
        "chamber_spike_threshold": float(params["chamber_spike_threshold"]),
        "sentinel_values": [float(v) for v in params["sentinel_values"]],
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class CdqPolicyWalStore:
    """Transactional SQLite WAL store for policies, checkpoints, and batch receipts."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()
        self.ensure_seeded()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS policies (
                version TEXT PRIMARY KEY,
                lock_version INTEGER NOT NULL,
                checksum TEXT NOT NULL,
                params_json TEXT NOT NULL,
                is_active INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS model_checkpoints (
                ckpt_id INTEGER PRIMARY KEY AUTOINCREMENT,
                policy_version TEXT NOT NULL,
                step_index INTEGER NOT NULL,
                weights_json TEXT NOT NULL,
                bias REAL NOT NULL,
                lock_version INTEGER NOT NULL,
                is_isolated INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS batch_commits (
                batch_id TEXT PRIMARY KEY,
                idempotency_key TEXT NOT NULL,
                payload_hash TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                status TEXT NOT NULL,
                step_index INTEGER NOT NULL,
                active_count INTEGER NOT NULL,
                mean_loss REAL NOT NULL,
                quarantined_json TEXT NOT NULL,
                pre_ckpt_id INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS audit_events (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                batch_id TEXT NOT NULL,
                detail_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def ensure_seeded(self, config_path: str | Path | None = None) -> PolicySnapshot:
        """Seed the initial policy and baseline checkpoint if the store is empty."""
        row = self._conn.execute("SELECT version FROM policies LIMIT 1").fetchone()
        if row is not None:
            return self.get_active_policy()
        params = load_default_policy_params(config_path)
        version = str(params.get("policy_version", "cdq-pol-v1"))
        checksum = compute_policy_checksum(params)
        now = _utc_now()
        dim = len(params["feature_means"])
        with self._conn:
            self._conn.execute(
                "INSERT INTO policies (version, lock_version, checksum, params_json, is_active, created_at) "
                "VALUES (?, ?, ?, ?, 1, ?)",
                (version, 1, checksum, json.dumps(params, sort_keys=True), now),
            )
            self._conn.execute(
                "INSERT INTO model_checkpoints (policy_version, step_index, weights_json, bias, lock_version, is_isolated, created_at) "
                "VALUES (?, 0, ?, 0.54, 1, 0, ?)",
                (version, json.dumps([0.0] * dim), now),
            )
            self._insert_audit("POLICY_SEEDED", version, "", {"checksum": checksum})
        return self.get_active_policy()

    def _insert_audit(self, event_type: str, policy_version: str, batch_id: str, detail: dict[str, Any]) -> None:
        self._conn.execute(
            "INSERT INTO audit_events (event_type, policy_version, batch_id, detail_json, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (event_type, policy_version, batch_id, json.dumps(detail, sort_keys=True), _utc_now()),
        )

    @staticmethod
    def _row_to_policy(row: sqlite3.Row) -> PolicySnapshot:
        params = json.loads(row["params_json"])
        return PolicySnapshot(
            version=str(row["version"]),
            lock_version=int(row["lock_version"]),
            checksum=str(row["checksum"]),
            feature_means=tuple(float(x) for x in params["feature_means"]),
            feature_scales=tuple(float(x) for x in params["feature_scales"]),
            huber_delta=float(params["huber_delta"]),
            base_lr=float(params["base_lr"]),
            lr_decay=float(params["lr_decay"]),
            max_grad_norm=float(params["max_grad_norm"]),
            min_active_ratio=float(params["min_active_ratio"]),
            max_shift_divergence=float(params["max_shift_divergence"]),
            chamber_spike_threshold=float(params["chamber_spike_threshold"]),
            sentinel_values=tuple(float(x) for x in params["sentinel_values"]),
            is_active=bool(row["is_active"]),
        )

    def get_active_policy(self) -> PolicySnapshot:
        """Return the currently active PolicySnapshot."""
        row = self._conn.execute("SELECT * FROM policies WHERE is_active = 1 LIMIT 1").fetchone()
        if row is None:
            raise PolicyNotFoundError("No active CDQ policy found.")
        return self._row_to_policy(row)

    def get_policy(self, version: str) -> PolicySnapshot:
        """Return a specific PolicySnapshot by version."""
        row = self._conn.execute("SELECT * FROM policies WHERE version = ?", (version,)).fetchone()
        if row is None:
            raise PolicyNotFoundError(f"Policy version '{version}' not found.")
        return self._row_to_policy(row)

    def get_checkpoint(self, policy_version: str | None = None) -> CheckpointState:
        """Return the latest non-isolated checkpoint for the active or given policy version."""
        target = policy_version or self.get_active_policy().version
        row = self._conn.execute(
            "SELECT * FROM model_checkpoints WHERE policy_version = ? AND is_isolated = 0 "
            "ORDER BY ckpt_id DESC LIMIT 1",
            (target,),
        ).fetchone()
        if row is None:
            raise PolicyNotFoundError(f"No valid checkpoint for policy '{target}'.")
        return CheckpointState(
            ckpt_id=int(row["ckpt_id"]),
            policy_version=str(row["policy_version"]),
            step_index=int(row["step_index"]),
            weights=tuple(float(x) for x in json.loads(row["weights_json"])),
            bias=float(row["bias"]),
            lock_version=int(row["lock_version"]),
        )

    def publish_policy(
        self,
        new_version: str,
        updates: dict[str, Any],
        expected_lock_version: int,
        carry_weights: bool = False,
    ) -> PolicySnapshot:
        """Publish a new active policy version under optimistic locking."""
        active = self.get_active_policy()
        if active.lock_version != expected_lock_version:
            raise OptimisticLockError(
                f"Expected lock_version {expected_lock_version}, actual {active.lock_version}."
            )
        exists = self._conn.execute("SELECT 1 FROM policies WHERE version = ?", (new_version,)).fetchone()
        if exists is not None:
            raise ValueError(f"Policy version '{new_version}' already exists.")
        merged = active.to_dict()
        merged.update(updates)
        checksum = compute_policy_checksum(merged)
        now = _utc_now()
        cur_ckpt = self.get_checkpoint(active.version)
        init_weights = list(cur_ckpt.weights) if carry_weights else [0.0] * len(merged["feature_means"])
        init_bias = cur_ckpt.bias if carry_weights else 0.54
        init_step = cur_ckpt.step_index if carry_weights else 0
        with self._conn:
            self._conn.execute("UPDATE policies SET is_active = 0 WHERE is_active = 1")
            self._conn.execute(
                "INSERT INTO policies (version, lock_version, checksum, params_json, is_active, created_at) "
                "VALUES (?, ?, ?, ?, 1, ?)",
                (new_version, expected_lock_version + 1, checksum, json.dumps(merged, sort_keys=True), now),
            )
            self._conn.execute(
                "INSERT INTO model_checkpoints (policy_version, step_index, weights_json, bias, lock_version, is_isolated, created_at) "
                "VALUES (?, ?, ?, ?, 1, 0, ?)",
                (new_version, init_step, json.dumps(init_weights), init_bias, now),
            )
            self._insert_audit(
                "POLICY_PUBLISHED",
                new_version,
                "",
                {"from_version": active.version, "checksum": checksum},
            )
        return self.get_active_policy()

    def commit_batch(
        self,
        batch_id: str,
        idempotency_key: str,
        payload_hash: str,
        policy_version: str,
        expected_ckpt_lock: int,
        status: str,
        new_weights: tuple[float, ...],
        new_bias: float,
        new_step_index: int,
        active_count: int,
        mean_loss: float,
        quarantined_chambers: tuple[str, ...],
    ) -> BatchReceipt:
        """Atomically persist batch commit and updated checkpoint with idempotency and lock checks."""
        existing = self._conn.execute(
            "SELECT * FROM batch_commits WHERE batch_id = ? OR (idempotency_key = ? AND status NOT IN ('RETRACTED', 'ROLLED_BACK_ISOLATED'))",
            (batch_id, idempotency_key),
        ).fetchone()
        if existing is not None:
            if str(existing["payload_hash"]) != payload_hash:
                raise IdempotencyConflictError(
                    f"Batch '{batch_id}' / key '{idempotency_key}' replayed with mismatched payload hash."
                )
            return BatchReceipt(
                batch_id=str(existing["batch_id"]),
                idempotency_key=str(existing["idempotency_key"]),
                payload_hash=str(existing["payload_hash"]),
                policy_version=str(existing["policy_version"]),
                status=str(existing["status"]),
                step_index=int(existing["step_index"]),
                active_count=int(existing["active_count"]),
                mean_loss=float(existing["mean_loss"]),
                quarantined_chambers=tuple(json.loads(existing["quarantined_json"])),
                idempotent_replay=True,
            )

        active = self.get_active_policy()
        if policy_version != active.version:
            raise StalePolicyVersionError(
                f"Batch bound to stale policy '{policy_version}', active is '{active.version}'."
            )
        cur_ckpt = self.get_checkpoint(active.version)
        if cur_ckpt.lock_version != expected_ckpt_lock:
            raise OptimisticLockError(
                f"Checkpoint lock mismatch: expected {expected_ckpt_lock}, actual {cur_ckpt.lock_version}."
            )

        now = _utc_now()
        with self._conn:
            if status in {"COMMITTED", "QUARANTINE_PARTIAL"}:
                self._conn.execute(
                    "INSERT INTO model_checkpoints (policy_version, step_index, weights_json, bias, lock_version, is_isolated, created_at) "
                    "VALUES (?, ?, ?, ?, ?, 0, ?)",
                    (
                        active.version,
                        new_step_index,
                        json.dumps([float(w) for w in new_weights]),
                        float(new_bias),
                        cur_ckpt.lock_version + 1,
                        now,
                    ),
                )
            self._conn.execute(
                "INSERT INTO batch_commits "
                "(batch_id, idempotency_key, payload_hash, policy_version, status, step_index, active_count, mean_loss, quarantined_json, pre_ckpt_id, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    batch_id,
                    idempotency_key,
                    payload_hash,
                    active.version,
                    status,
                    new_step_index,
                    active_count,
                    mean_loss,
                    json.dumps(list(quarantined_chambers)),
                    cur_ckpt.ckpt_id,
                    now,
                ),
            )
            self._insert_audit(
                "BATCH_COMMITTED",
                active.version,
                batch_id,
                {"status": status, "step_index": new_step_index, "quarantined": list(quarantined_chambers)},
            )

        return BatchReceipt(
            batch_id=batch_id,
            idempotency_key=idempotency_key,
            payload_hash=payload_hash,
            policy_version=active.version,
            status=status,
            step_index=new_step_index,
            active_count=active_count,
            mean_loss=mean_loss,
            quarantined_chambers=quarantined_chambers,
            idempotent_replay=False,
        )

    def rollback_policy(
        self,
        target_version: str,
        expected_lock_version: int,
        reason: str = "manual_rollback",
    ) -> tuple[PolicySnapshot, CheckpointState, int]:
        """Roll back active policy to target_version and isolate superseded commits/checkpoints."""
        active = self.get_active_policy()
        if active.lock_version != expected_lock_version:
            raise OptimisticLockError(
                f"Expected lock_version {expected_lock_version}, actual {active.lock_version}."
            )
        target_row = self._conn.execute(
            "SELECT * FROM policies WHERE version = ?", (target_version,)
        ).fetchone()
        if target_row is None:
            raise PolicyNotFoundError(f"Target policy version '{target_version}' not found.")

        with self._conn:
            isolated_batches = self._conn.execute(
                "UPDATE batch_commits SET status = 'ROLLED_BACK_ISOLATED' "
                "WHERE policy_version != ? AND status IN ('COMMITTED', 'QUARANTINE_PARTIAL')",
                (target_version,),
            ).rowcount
            self._conn.execute(
                "UPDATE model_checkpoints SET is_isolated = 1 WHERE policy_version != ?",
                (target_version,),
            )
            self._conn.execute("UPDATE policies SET is_active = 0")
            self._conn.execute(
                "UPDATE policies SET is_active = 1, lock_version = ? WHERE version = ?",
                (expected_lock_version + 1, target_version),
            )
            self._insert_audit(
                "POLICY_ROLLBACK",
                target_version,
                "",
                {
                    "from_version": active.version,
                    "reason": reason,
                    "isolated_batches": isolated_batches,
                },
            )
        return self.get_active_policy(), self.get_checkpoint(target_version), int(isolated_batches)

    def retract_batch(self, batch_id: str, reason: str = "late_retraction") -> CheckpointState:
        """Retract a committed batch and restore the pre-batch checkpoint if needed."""
        row = self._conn.execute(
            "SELECT * FROM batch_commits WHERE batch_id = ?", (batch_id,)
        ).fetchone()
        if row is None:
            raise PolicyNotFoundError(f"Batch '{batch_id}' not found.")
        pre_ckpt_id = int(row["pre_ckpt_id"])
        policy_version = str(row["policy_version"])
        with self._conn:
            self._conn.execute(
                "UPDATE batch_commits SET status = 'RETRACTED' WHERE batch_id = ?",
                (batch_id,),
            )
            self._conn.execute(
                "UPDATE model_checkpoints SET is_isolated = 1 WHERE policy_version = ? AND ckpt_id > ?",
                (policy_version, pre_ckpt_id),
            )
            self._insert_audit(
                "BATCH_RETRACTED",
                policy_version,
                batch_id,
                {"reason": reason, "restored_ckpt_id": pre_ckpt_id},
            )
        return self.get_checkpoint(policy_version)

    def list_batches(self, limit: int = 50) -> list[dict[str, Any]]:
        """List recent batch commit records."""
        rows = self._conn.execute(
            "SELECT * FROM batch_commits ORDER BY rowid DESC LIMIT ?", (limit,)
        ).fetchall()
        return [
            {
                "batch_id": r["batch_id"],
                "idempotency_key": r["idempotency_key"],
                "policy_version": r["policy_version"],
                "status": r["status"],
                "step_index": r["step_index"],
                "active_count": r["active_count"],
                "mean_loss": r["mean_loss"],
                "quarantined_chambers": json.loads(r["quarantined_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def list_audit_events(self, limit: int = 100) -> list[AuditRecord]:
        """List recent audit trail events in reverse chronological sequence."""
        rows = self._conn.execute(
            "SELECT * FROM audit_events ORDER BY seq DESC LIMIT ?", (limit,)
        ).fetchall()
        return [
            AuditRecord(
                seq=int(r["seq"]),
                event_type=str(r["event_type"]),
                policy_version=str(r["policy_version"]),
                batch_id=str(r["batch_id"]),
                detail=json.loads(r["detail_json"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

"""Ingestion, shift window tagging, padding detection, and micro-batch splitting."""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

from cdq_steam_accum.quench_window_in.contracts import (
    BatchIngestError,
    IngestBatch,
    QuenchObservation,
    WindowConfig,
)

REQUIRED_NUMERIC_FIELDS = (
    "red_coke_temp_c",
    "circ_gas_flow_knm3h",
    "outlet_gas_temp_c",
    "inlet_gas_temp_c",
    "coke_flow_tph",
    "steam_yield_t_per_t",
)


def _coerce_float(raw: Any, default: float = 0.0) -> float:
    if raw is None:
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return math.nan


class WindowIngestor:
    """Ingests raw CDQ records, enforces shift window cutoffs, and marks padding."""

    def __init__(self, config: WindowConfig | None = None) -> None:
        self._config = config or WindowConfig()

    @property
    def config(self) -> WindowConfig:
        return self._config

    def parse_record(
        self,
        item: QuenchObservation | dict[str, Any],
        cutoff_window_seq: int | None = None,
        max_event_ts: float | None = None,
    ) -> QuenchObservation:
        """Convert a dict or observation object and apply padding/future-window flags."""
        cutoff = self._config.cutoff_window_seq if cutoff_window_seq is None else cutoff_window_seq
        ts_limit = self._config.max_event_ts if max_event_ts is None else max_event_ts

        if isinstance(item, QuenchObservation):
            is_pad = item.is_padding or self._looks_like_padding(
                item.record_id, item.chamber_id, item.sample_weight
            )
            leaked = item.future_leaked or (item.window_seq > cutoff) or (item.event_ts > ts_limit)
            shard_tag = item.shard_tag or f"{item.shift_id}:{item.chamber_id}"
            return QuenchObservation(
                record_id=item.record_id,
                shift_id=item.shift_id,
                chamber_id=item.chamber_id,
                window_seq=item.window_seq,
                event_ts=item.event_ts,
                red_coke_temp_c=item.red_coke_temp_c,
                circ_gas_flow_knm3h=item.circ_gas_flow_knm3h,
                outlet_gas_temp_c=item.outlet_gas_temp_c,
                inlet_gas_temp_c=item.inlet_gas_temp_c,
                coke_flow_tph=item.coke_flow_tph,
                steam_yield_t_per_t=item.steam_yield_t_per_t,
                sample_weight=0.0 if is_pad else float(item.sample_weight),
                is_padding=is_pad,
                future_leaked=leaked,
                shard_tag=shard_tag,
            )

        if not isinstance(item, dict):
            raise BatchIngestError("Observation record must be a dict or QuenchObservation.")
        record_id = str(item.get("record_id", "")).strip()
        if not record_id:
            raise BatchIngestError("Observation record is missing non-empty record_id.")
        shift_id = str(item.get("shift_id", "SHIFT-A")).strip() or "SHIFT-A"
        chamber_id = str(item.get("chamber_id", "CDQ-1")).strip() or "CDQ-1"
        window_seq = int(item.get("window_seq", cutoff))
        event_ts = _coerce_float(item.get("event_ts"), float(window_seq * 60))
        weight_raw = _coerce_float(item.get("sample_weight"), 1.0)
        explicit_pad = bool(item.get("is_padding", False))
        is_pad = explicit_pad or self._looks_like_padding(record_id, chamber_id, weight_raw)
        leaked = bool(item.get("future_leaked", False)) or (window_seq > cutoff) or (event_ts > ts_limit)
        values = {field: _coerce_float(item.get(field), math.nan) for field in REQUIRED_NUMERIC_FIELDS}
        shard_tag = str(item.get("shard_tag") or f"{shift_id}:{chamber_id}")
        return QuenchObservation(
            record_id=record_id,
            shift_id=shift_id,
            chamber_id=chamber_id,
            window_seq=window_seq,
            event_ts=event_ts,
            red_coke_temp_c=values["red_coke_temp_c"],
            circ_gas_flow_knm3h=values["circ_gas_flow_knm3h"],
            outlet_gas_temp_c=values["outlet_gas_temp_c"],
            inlet_gas_temp_c=values["inlet_gas_temp_c"],
            coke_flow_tph=values["coke_flow_tph"],
            steam_yield_t_per_t=values["steam_yield_t_per_t"],
            sample_weight=0.0 if is_pad else weight_raw,
            is_padding=is_pad,
            future_leaked=leaked,
            shard_tag=shard_tag,
        )

    @staticmethod
    def _looks_like_padding(record_id: str, chamber_id: str, sample_weight: float) -> bool:
        upper_id = record_id.upper()
        upper_chamber = chamber_id.upper()
        if upper_id.startswith("PAD-") or upper_id.startswith("PADDING"):
            return True
        if upper_chamber in {"PAD", "EMPTY", "NULL"}:
            return True
        if not math.isfinite(sample_weight) or sample_weight <= 0.0:
            return True
        return False

    def ingest_records(
        self,
        batch_id: str,
        records: Iterable[QuenchObservation | dict[str, Any]],
        policy_version: str,
        idempotency_key: str = "",
        cutoff_window_seq: int | None = None,
        max_event_ts: float | None = None,
        shard_label: str = "all",
    ) -> IngestBatch:
        """Build a validated IngestBatch from raw observations."""
        if not batch_id or not str(batch_id).strip():
            raise BatchIngestError("batch_id must be non-empty.")
        cutoff = self._config.cutoff_window_seq if cutoff_window_seq is None else cutoff_window_seq
        parsed: list[QuenchObservation] = []
        padding_count = 0
        future_count = 0
        shift_counts: dict[str, int] = {}

        for raw in records:
            obs = self.parse_record(raw, cutoff_window_seq=cutoff, max_event_ts=max_event_ts)
            parsed.append(obs)
            if obs.is_padding:
                padding_count += 1
            if obs.future_leaked:
                future_count += 1
            shift_counts[obs.shift_id] = shift_counts.get(obs.shift_id, 0) + 1

        return IngestBatch(
            batch_id=str(batch_id).strip(),
            idempotency_key=(idempotency_key or str(batch_id)).strip(),
            policy_version=policy_version,
            cutoff_window_seq=cutoff,
            observations=tuple(parsed),
            total_count=len(parsed),
            padding_count=padding_count,
            future_leaked_count=future_count,
            shift_counts=shift_counts,
            shard_label=shard_label,
        )

    def split_micro_batches(
        self,
        batch: IngestBatch,
        micro_batch_size: int,
    ) -> list[IngestBatch]:
        """Split an IngestBatch sequentially into fixed-size micro-batches."""
        if micro_batch_size <= 0:
            raise BatchIngestError("micro_batch_size must be positive.")
        obs = batch.observations
        if not obs:
            return [batch]
        chunks: list[IngestBatch] = []
        for idx in range(0, len(obs), micro_batch_size):
            slice_obs = obs[idx : idx + micro_batch_size]
            sub_id = f"{batch.batch_id}::mb-{idx // micro_batch_size}"
            chunks.append(
                self.ingest_records(
                    batch_id=sub_id,
                    records=slice_obs,
                    policy_version=batch.policy_version,
                    idempotency_key=f"{batch.idempotency_key}:mb-{idx // micro_batch_size}",
                    cutoff_window_seq=batch.cutoff_window_seq,
                    shard_label=f"mb-{idx // micro_batch_size}",
                )
            )
        return chunks

    def partition_by_shard(
        self,
        batch: IngestBatch,
        shard_count: int = 3,
    ) -> list[IngestBatch]:
        """Partition an IngestBatch across logical shards deterministically by chamber/index."""
        if shard_count <= 0:
            raise BatchIngestError("shard_count must be positive.")
        buckets: list[list[QuenchObservation]] = [[] for _ in range(shard_count)]
        for idx, obs in enumerate(batch.observations):
            chamber_num = sum(ord(ch) for ch in obs.chamber_id) + idx
            buckets[chamber_num % shard_count].append(obs)
        result: list[IngestBatch] = []
        for s_idx, items in enumerate(buckets):
            if not items:
                continue
            result.append(
                self.ingest_records(
                    batch_id=f"{batch.batch_id}::shard-{s_idx}",
                    records=items,
                    policy_version=batch.policy_version,
                    idempotency_key=f"{batch.idempotency_key}:shard-{s_idx}",
                    cutoff_window_seq=batch.cutoff_window_seq,
                    shard_label=f"shard-{s_idx}",
                )
            )
        return result or [batch]


def generate_synthetic_observations(
    count: int = 60,
    start_seq: int = 1,
    include_padding: bool = True,
    include_sentinels: bool = False,
    offset_temp: float = 0.0,
) -> list[QuenchObservation]:
    """Generate realistic multi-shift CDQ observations for pipelines and probes."""
    shifts = ("SHIFT-A", "SHIFT-B", "SHIFT-C")
    chambers = ("CDQ-1", "CDQ-2", "CDQ-3")
    records: list[QuenchObservation] = []
    for i in range(count):
        shift_id = shifts[i % len(shifts)]
        chamber_id = chambers[(i // 2) % len(chambers)]
        w_seq = start_seq + (i // 6)
        phase = (i % 17) - 8
        red_temp = 995.0 + offset_temp + phase * 2.4
        gas_flow = 200.0 + ((i % 11) - 5) * 3.1
        out_temp = 880.0 + phase * 2.9
        in_temp = 140.0 + ((i % 7) - 3) * 1.1
        coke_flow = 150.0 + ((i % 9) - 4) * 1.8

        # True linear steam yield relation around 0.54 t/t
        yield_val = (
            0.54
            + 0.0018 * ((red_temp - offset_temp) - 995.0)
            + 0.0009 * (gas_flow - 200.0)
            + 0.0012 * (out_temp - 880.0)
            - 0.0008 * (in_temp - 140.0)
            + 0.0006 * (coke_flow - 150.0)
        )
        if include_sentinels and i % 19 == 18:
            out_temp = -999.0

        records.append(
            QuenchObservation(
                record_id=f"CDQ-{w_seq:04d}-{i:05d}",
                shift_id=shift_id,
                chamber_id=chamber_id,
                window_seq=w_seq,
                event_ts=float(w_seq * 60 + (i % 60)),
                red_coke_temp_c=red_temp,
                circ_gas_flow_knm3h=gas_flow,
                outlet_gas_temp_c=out_temp,
                inlet_gas_temp_c=in_temp,
                coke_flow_tph=coke_flow,
                steam_yield_t_per_t=yield_val,
                sample_weight=1.0,
                is_padding=False,
            )
        )
    if include_padding and count >= 6:
        records.append(
            QuenchObservation(
                record_id=f"PAD-{start_seq:04d}-01",
                shift_id="SHIFT-A",
                chamber_id="PAD",
                window_seq=start_seq,
                event_ts=float(start_seq * 60),
                red_coke_temp_c=1500.0,
                circ_gas_flow_knm3h=500.0,
                outlet_gas_temp_c=1400.0,
                inlet_gas_temp_c=300.0,
                coke_flow_tph=250.0,
                steam_yield_t_per_t=2.5,
                sample_weight=0.0,
                is_padding=True,
            )
        )
    return records

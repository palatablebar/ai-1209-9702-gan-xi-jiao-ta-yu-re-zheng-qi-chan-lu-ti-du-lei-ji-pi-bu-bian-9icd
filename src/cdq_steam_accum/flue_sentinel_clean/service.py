"""CDQ feature normalization, missing-thermocouple isolation, and padding masking."""

from __future__ import annotations

import math

from cdq_steam_accum.cdq_policy_wal.contracts import PolicySnapshot
from cdq_steam_accum.flue_sentinel_clean.contracts import (
    CleanedBatch,
    CleanedSample,
    SentinelPolicyMismatchError,
)
from cdq_steam_accum.quench_window_in.contracts import IngestBatch, QuenchObservation

MIN_SCALE_EPS = 1e-12
MAX_ABS_Z = 1e4
MAX_ABS_TARGET = 1e4


class FlueSentinelCleaner:
    """Applies policy-bound feature scaling, sentinel isolation, and zero-contribution masking."""

    def __init__(self, min_scale_eps: float = MIN_SCALE_EPS, max_abs_z: float = MAX_ABS_Z) -> None:
        self._min_scale_eps = min_scale_eps
        self._max_abs_z = max_abs_z

    def _is_sentinel_value(self, value: float, sentinels: tuple[float, ...]) -> bool:
        if not math.isfinite(value):
            return True
        for s_val in sentinels:
            if math.isclose(value, s_val, rel_tol=0.0, abs_tol=1e-9):
                return True
        return False

    def _scale_features(
        self,
        raw_features: tuple[float, ...],
        means: tuple[float, ...],
        scales: tuple[float, ...],
    ) -> tuple[tuple[float, ...], tuple[int, ...]]:
        scaled: list[float] = []
        zero_dims: list[int] = []
        for idx, raw_val in enumerate(raw_features):
            mean_val = means[idx] if idx < len(means) else 0.0
            scale_val = scales[idx] if idx < len(scales) else 1.0
            if not math.isfinite(scale_val) or abs(scale_val) <= self._min_scale_eps:
                zero_dims.append(idx)
                scaled.append(0.0)
                continue
            delta = raw_val - mean_val
            if not math.isfinite(delta):
                scaled.append(0.0)
                continue
            z_val = delta / scale_val
            if not math.isfinite(z_val):
                z_val = math.copysign(self._max_abs_z, delta * scale_val)
            elif abs(z_val) > self._max_abs_z:
                z_val = math.copysign(self._max_abs_z, z_val)
            scaled.append(z_val)
        return tuple(scaled), tuple(zero_dims)

    def clean_observation(
        self,
        obs: QuenchObservation,
        policy: PolicySnapshot,
    ) -> tuple[CleanedSample, tuple[int, ...]]:
        """Clean and mask a single QuenchObservation under the given PolicySnapshot."""
        dim = len(policy.feature_means)
        zeros = (0.0,) * dim

        if obs.is_padding:
            return (
                CleanedSample(
                    record_id=obs.record_id,
                    shift_id=obs.shift_id,
                    chamber_id=obs.chamber_id,
                    window_seq=obs.window_seq,
                    scaled_features=zeros,
                    target_steam=0.0,
                    effective_weight=0.0,
                    is_active=False,
                    isolation_reason="padding",
                ),
                (),
            )

        if obs.future_leaked:
            return (
                CleanedSample(
                    record_id=obs.record_id,
                    shift_id=obs.shift_id,
                    chamber_id=obs.chamber_id,
                    window_seq=obs.window_seq,
                    scaled_features=zeros,
                    target_steam=0.0,
                    effective_weight=0.0,
                    is_active=False,
                    isolation_reason="future_window",
                ),
                (),
            )

        raw_feats = obs.feature_tuple()
        has_sentinel = any(self._is_sentinel_value(v, policy.sentinel_values) for v in raw_feats)
        if has_sentinel or self._is_sentinel_value(obs.steam_yield_t_per_t, policy.sentinel_values):
            return (
                CleanedSample(
                    record_id=obs.record_id,
                    shift_id=obs.shift_id,
                    chamber_id=obs.chamber_id,
                    window_seq=obs.window_seq,
                    scaled_features=zeros,
                    target_steam=0.0,
                    effective_weight=0.0,
                    is_active=False,
                    isolation_reason="sentinel_thermocouple",
                ),
                (),
            )

        weight = obs.sample_weight if math.isfinite(obs.sample_weight) and obs.sample_weight > 0.0 else 0.0
        if weight == 0.0:
            return (
                CleanedSample(
                    record_id=obs.record_id,
                    shift_id=obs.shift_id,
                    chamber_id=obs.chamber_id,
                    window_seq=obs.window_seq,
                    scaled_features=zeros,
                    target_steam=0.0,
                    effective_weight=0.0,
                    is_active=False,
                    isolation_reason="zero_weight",
                ),
                (),
            )

        scaled_feats, zero_dims = self._scale_features(
            raw_feats, policy.feature_means, policy.feature_scales
        )
        target = obs.steam_yield_t_per_t
        if abs(target) > MAX_ABS_TARGET:
            target = math.copysign(MAX_ABS_TARGET, target)

        return (
            CleanedSample(
                record_id=obs.record_id,
                shift_id=obs.shift_id,
                chamber_id=obs.chamber_id,
                window_seq=obs.window_seq,
                scaled_features=scaled_feats,
                target_steam=target,
                effective_weight=weight,
                is_active=True,
                isolation_reason="",
            ),
            zero_dims,
        )

    def clean_batch(self, batch: IngestBatch, policy: PolicySnapshot) -> CleanedBatch:
        """Transform an IngestBatch into a policy-verified CleanedBatch."""
        if batch.policy_version != policy.version:
            raise SentinelPolicyMismatchError(
                f"IngestBatch version '{batch.policy_version}' mismatches active policy '{policy.version}'."
            )

        cleaned: list[CleanedSample] = []
        active_count = 0
        padding_masked = 0
        sentinel_isolated = 0
        future_isolated = 0
        zero_dims_all: set[int] = set()

        for obs in batch.observations:
            sample, z_dims = self.clean_observation(obs, policy)
            cleaned.append(sample)
            zero_dims_all.update(z_dims)
            if sample.is_active:
                active_count += 1
            elif sample.isolation_reason == "padding":
                padding_masked += 1
            elif sample.isolation_reason == "future_window":
                future_isolated += 1
            else:
                sentinel_isolated += 1

        return CleanedBatch(
            batch_id=batch.batch_id,
            idempotency_key=batch.idempotency_key,
            policy_version=policy.version,
            policy_checksum=policy.checksum,
            samples=tuple(cleaned),
            active_count=active_count,
            padding_masked_count=padding_masked,
            sentinel_isolated_count=sentinel_isolated,
            future_isolated_count=future_isolated,
            zero_scale_dims=tuple(sorted(zero_dims_all)),
        )

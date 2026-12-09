"""Pairwise binary-tree gradient reduction with double-double compensation."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from cdq_steam_accum.boiler_tree_reduce.contracts import (
    ChamberSummary,
    CompensatedAccumulator,
    ReducedGradient,
    ReductionPolicyError,
    SampleGradient,
)
from cdq_steam_accum.cdq_policy_wal.contracts import PolicySnapshot
from cdq_steam_accum.flue_sentinel_clean.contracts import CleanedBatch, CleanedSample


def two_sum(a: float, b: float) -> tuple[float, float]:
    """Exact error-free transformation returning (s, e) where a + b == s + e."""
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def dd_add(a_hi: float, a_lo: float, b_hi: float, b_lo: float) -> tuple[float, float]:
    """Add two double-double pairs (a_hi, a_lo) + (b_hi, b_lo)."""
    s1, s2 = two_sum(a_hi, b_hi)
    t1, t2 = two_sum(a_lo, b_lo)
    c = s2 + t1
    v_hi, v_lo = two_sum(s1, c)
    w_hi, w_lo = two_sum(v_lo, t2)
    z_hi, z_lo = two_sum(v_hi, w_hi)
    return z_hi, z_lo + w_lo


def dd_finalize(hi: float, lo: float) -> float:
    """Convert a double-double pair back to a single IEEE-754 float."""
    return hi + lo


def _zero_accumulator(dim: int) -> CompensatedAccumulator:
    zeros = (0.0,) * dim
    return CompensatedAccumulator(
        grad_w_hi=zeros,
        grad_w_lo=zeros,
        grad_b_hi=0.0,
        grad_b_lo=0.0,
        loss_hi=0.0,
        loss_lo=0.0,
        weight_hi=0.0,
        weight_lo=0.0,
        active_count=0,
    )


def _merge_two_acc(left: CompensatedAccumulator, right: CompensatedAccumulator) -> CompensatedAccumulator:
    dim = len(left.grad_w_hi)
    w_hi: list[float] = []
    w_lo: list[float] = []
    for k in range(dim):
        hi_k, lo_k = dd_add(left.grad_w_hi[k], left.grad_w_lo[k], right.grad_w_hi[k], right.grad_w_lo[k])
        w_hi.append(hi_k)
        w_lo.append(lo_k)
    b_hi, b_lo = dd_add(left.grad_b_hi, left.grad_b_lo, right.grad_b_hi, right.grad_b_lo)
    l_hi, l_lo = dd_add(left.loss_hi, left.loss_lo, right.loss_hi, right.loss_lo)
    wt_hi, wt_lo = dd_add(left.weight_hi, left.weight_lo, right.weight_hi, right.weight_lo)
    return CompensatedAccumulator(
        grad_w_hi=tuple(w_hi),
        grad_w_lo=tuple(w_lo),
        grad_b_hi=b_hi,
        grad_b_lo=b_lo,
        loss_hi=l_hi,
        loss_lo=l_lo,
        weight_hi=wt_hi,
        weight_lo=wt_lo,
        active_count=left.active_count + right.active_count,
    )


def _pairwise_tree_acc(nodes: Sequence[CompensatedAccumulator], dim: int) -> CompensatedAccumulator:
    n = len(nodes)
    if n == 0:
        return _zero_accumulator(dim)
    if n == 1:
        return nodes[0]
    mid = n // 2
    left = _pairwise_tree_acc(nodes[:mid], dim)
    right = _pairwise_tree_acc(nodes[mid:], dim)
    return _merge_two_acc(left, right)


def _pairwise_dd_sum(values: Sequence[tuple[float, float]]) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return (0.0, 0.0)
    if n == 1:
        return values[0]
    mid = n // 2
    l_hi, l_lo = _pairwise_dd_sum(values[:mid])
    r_hi, r_lo = _pairwise_dd_sum(values[mid:])
    return dd_add(l_hi, l_lo, r_hi, r_lo)


class BoilerTreeReducer:
    """Computes Huber per-sample gradients and reduces them in a canonical binary tree."""

    @staticmethod
    def sample_gradient(
        sample: CleanedSample,
        weights: tuple[float, ...],
        bias: float,
        huber_delta: float,
        chamber_offset: float = 0.0,
    ) -> SampleGradient:
        """Compute Huber loss and weighted gradient contribution for one active sample."""
        pred = bias + chamber_offset
        for w_k, x_k in zip(weights, sample.scaled_features):
            pred += w_k * x_k
        residual = pred - sample.target_steam
        abs_r = abs(residual)
        delta = max(1e-9, huber_delta)
        if abs_r <= delta:
            huber_loss = 0.5 * residual * residual
            huber_grad = residual
        else:
            huber_loss = delta * (abs_r - 0.5 * delta)
            huber_grad = math.copysign(delta, residual)
        wt = sample.effective_weight
        grad_w = tuple(wt * huber_grad * x_k for x_k in sample.scaled_features)
        return SampleGradient(
            canonical_key=sample.canonical_key(),
            shift_id=sample.shift_id,
            chamber_id=sample.chamber_id,
            grad_w=grad_w,
            grad_b=wt * huber_grad,
            weighted_loss=wt * huber_loss,
            weight=wt,
            abs_residual=abs_r,
        )

    @staticmethod
    def _build_summaries(
        items: Sequence[SampleGradient],
        attr: str,
    ) -> dict[str, ChamberSummary]:
        grouped: dict[str, list[SampleGradient]] = {}
        for item in items:
            grouped.setdefault(getattr(item, attr), []).append(item)
        summaries: dict[str, ChamberSummary] = {}
        for key in sorted(grouped):
            bucket = grouped[key]
            w_hi, w_lo = _pairwise_dd_sum([(s.weight, 0.0) for s in bucket])
            l_hi, l_lo = _pairwise_dd_sum([(s.weighted_loss, 0.0) for s in bucket])
            max_res = max((s.abs_residual for s in bucket), default=0.0)
            summaries[key] = ChamberSummary(
                key=key,
                active_count=len(bucket),
                weight_sum=dd_finalize(w_hi, w_lo),
                loss_sum=dd_finalize(l_hi, l_lo),
                max_abs_residual=max_res,
            )
        return summaries

    def reduce_batch(
        self,
        batch: CleanedBatch,
        policy: PolicySnapshot,
        weights: tuple[float, ...],
        bias: float,
        exclude_chambers: set[str] | frozenset[str] = frozenset(),
        chamber_offsets: Mapping[str, float] | None = None,
    ) -> ReducedGradient:
        """Reduce a CleanedBatch into a canonical, order-invariant ReducedGradient."""
        if batch.policy_version != policy.version or batch.policy_checksum != policy.checksum:
            raise ReductionPolicyError(
                f"CleanedBatch policy '{batch.policy_version}' ({batch.policy_checksum}) "
                f"does not match active policy '{policy.version}' ({policy.checksum})."
            )

        dim = len(weights)
        offsets = chamber_offsets or {}
        active_samples = [
            s
            for s in batch.samples
            if s.is_active and s.effective_weight > 0.0 and s.chamber_id not in exclude_chambers
        ]
        active_samples.sort(key=lambda s: s.canonical_key())

        per_sample = [
            self.sample_gradient(
                sample, weights, bias, policy.huber_delta, offsets.get(sample.chamber_id, 0.0)
            )
            for sample in active_samples
        ]
        leaves = [
            CompensatedAccumulator(
                grad_w_hi=sg.grad_w,
                grad_w_lo=(0.0,) * dim,
                grad_b_hi=sg.grad_b,
                grad_b_lo=0.0,
                loss_hi=sg.weighted_loss,
                loss_lo=0.0,
                weight_hi=sg.weight,
                weight_lo=0.0,
                active_count=1,
            )
            for sg in per_sample
        ]
        acc = _pairwise_tree_acc(leaves, dim)
        chamber_leaves: dict[str, list[CompensatedAccumulator]] = {}
        for sg, leaf in zip(per_sample, leaves):
            chamber_leaves.setdefault(sg.chamber_id, []).append(leaf)
        chamber_accs = {
            cid: _pairwise_tree_acc(group, dim) for cid, group in sorted(chamber_leaves.items())
        }
        return self._finalize_reduction(
            batch_id=batch.batch_id,
            policy=policy,
            acc=acc,
            shift_summaries=self._build_summaries(per_sample, "shift_id"),
            chamber_summaries=self._build_summaries(per_sample, "chamber_id"),
            chamber_accumulators=chamber_accs,
        )

    @staticmethod
    def _merge_summary_maps(
        maps: Sequence[dict[str, ChamberSummary]],
    ) -> dict[str, ChamberSummary]:
        keys = sorted({k for m in maps for k in m})
        merged: dict[str, ChamberSummary] = {}
        for key in keys:
            buckets = [m[key] for m in maps if key in m]
            w_hi, w_lo = _pairwise_dd_sum([(b.weight_sum, 0.0) for b in buckets])
            l_hi, l_lo = _pairwise_dd_sum([(b.loss_sum, 0.0) for b in buckets])
            merged[key] = ChamberSummary(
                key=key,
                active_count=sum(b.active_count for b in buckets),
                weight_sum=dd_finalize(w_hi, w_lo),
                loss_sum=dd_finalize(l_hi, l_lo),
                max_abs_residual=max((b.max_abs_residual for b in buckets), default=0.0),
            )
        return merged

    def merge_reductions(
        self,
        batch_id: str,
        policy: PolicySnapshot,
        partials: Sequence[ReducedGradient],
    ) -> ReducedGradient:
        """Merge partial reductions from micro-batches or shards deterministically."""
        for part in partials:
            if part.policy_version != policy.version or part.policy_checksum != policy.checksum:
                raise ReductionPolicyError(
                    f"Partial reduction '{part.batch_id}' policy '{part.policy_version}' "
                    f"mismatches active policy '{policy.version}'."
                )
        dim = len(policy.feature_means)
        ordered = sorted(partials, key=lambda p: p.batch_id)
        acc = _pairwise_tree_acc([p.accumulator for p in ordered], dim)
        shift_map = self._merge_summary_maps([p.shift_summaries for p in ordered])
        chamber_map = self._merge_summary_maps([p.chamber_summaries for p in ordered])
        chamber_keys = sorted({k for p in ordered for k in p.chamber_accumulators})
        chamber_accs = {
            key: _pairwise_tree_acc(
                [p.chamber_accumulators[key] for p in ordered if key in p.chamber_accumulators], dim
            )
            for key in chamber_keys
        }
        return self._finalize_reduction(
            batch_id=batch_id,
            policy=policy,
            acc=acc,
            shift_summaries=shift_map,
            chamber_summaries=chamber_map,
            chamber_accumulators=chamber_accs,
        )

    @staticmethod
    def _finalize_reduction(
        batch_id: str,
        policy: PolicySnapshot,
        acc: CompensatedAccumulator,
        shift_summaries: dict[str, ChamberSummary],
        chamber_summaries: dict[str, ChamberSummary],
        chamber_accumulators: dict[str, CompensatedAccumulator] | None = None,
    ) -> ReducedGradient:
        grad_w_sum = tuple(
            dd_finalize(hi, lo) for hi, lo in zip(acc.grad_w_hi, acc.grad_w_lo)
        )
        return ReducedGradient(
            batch_id=batch_id,
            policy_version=policy.version,
            policy_checksum=policy.checksum,
            accumulator=acc,
            grad_w_sum=grad_w_sum,
            grad_b_sum=dd_finalize(acc.grad_b_hi, acc.grad_b_lo),
            loss_sum=dd_finalize(acc.loss_hi, acc.loss_lo),
            weight_sum=dd_finalize(acc.weight_hi, acc.weight_lo),
            active_count=acc.active_count,
            shift_summaries=shift_summaries,
            chamber_summaries=chamber_summaries,
            chamber_accumulators=chamber_accumulators or {},
        )

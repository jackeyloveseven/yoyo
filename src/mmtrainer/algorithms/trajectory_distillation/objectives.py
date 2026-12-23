"""Trajectory Distribution Matching losses."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from mmtrainer.algorithms.common import (
    EventDims,
    normalize_event_dims,
    prepare_leading_tensor,
    require_finite_scalar,
    require_matching_tensors,
    working_dtype,
)


@dataclass(frozen=True)
class TDMFakeScoreMetrics:
    """Fake-score denoising regression and diagnostics."""

    total_loss: Tensor
    per_sample_loss: Tensor
    raw_mse: Tensor
    fake_student_rms: Tensor


def tdm_fake_score_loss(
    fake_clean: Tensor,
    student_clean: Tensor,
    snr_weight: Tensor,
    importance_weight: Tensor,
    *,
    event_dims: EventDims = None,
) -> TDMFakeScoreMetrics:
    """Fit the fake score to the current student trajectory distribution."""

    require_matching_tensors(fake_clean=fake_clean, student_clean=student_clean)
    dims = normalize_event_dims(fake_clean.ndim, event_dims)
    dtype = working_dtype(fake_clean, student_clean)
    squared = (fake_clean.to(dtype) - student_clean.detach().to(dtype)).square()
    raw_mse = squared.mean(dim=dims) if dims else squared
    snr = prepare_leading_tensor(
        "snr_weight", snr_weight, reference=fake_clean, dims=dims, non_negative=True
    )
    importance = prepare_leading_tensor(
        "importance_weight",
        importance_weight,
        reference=fake_clean,
        dims=dims,
        non_negative=True,
    )
    per_sample = raw_mse * snr * importance
    total = per_sample.mean()
    if not torch.isfinite(total):
        raise ValueError("TDM fake-score loss must be finite")
    return TDMFakeScoreMetrics(
        total_loss=total,
        per_sample_loss=per_sample,
        raw_mse=raw_mse,
        fake_student_rms=squared.mean().sqrt(),
    )


@dataclass(frozen=True)
class TDMGeneratorMetrics:
    """Student cooperative target loss and diagnostics."""

    total_loss: Tensor
    per_sample_loss: Tensor
    cooperative_target: Tensor
    normalizer: Tensor
    teacher_fake_delta_rms: Tensor
    student_teacher_rms: Tensor


def tdm_generator_loss(
    student_clean: Tensor,
    teacher_clean: Tensor,
    fake_clean: Tensor,
    *,
    teacher_unconditional_clean: Tensor | None = None,
    cfg_scale: float = 1.0,
    huber_c: float | None = 1e-3,
    normalizer_floor: float = 1e-6,
    event_dims: EventDims = None,
) -> TDMGeneratorMetrics:
    """Move the student along the stopped ``teacher - fake`` score direction."""

    require_matching_tensors(
        student_clean=student_clean,
        teacher_clean=teacher_clean,
        fake_clean=fake_clean,
    )
    if teacher_unconditional_clean is not None:
        require_matching_tensors(
            student_clean=student_clean,
            teacher_unconditional_clean=teacher_unconditional_clean,
        )
    if require_finite_scalar("cfg_scale", cfg_scale) < 1:
        raise ValueError("cfg_scale must be finite and at least 1")
    if cfg_scale > 1 and teacher_unconditional_clean is None:
        raise ValueError("CFG requires teacher_unconditional_clean")
    if huber_c is not None:
        require_finite_scalar("huber_c", huber_c, strictly_positive=True)
    require_finite_scalar("normalizer_floor", normalizer_floor, strictly_positive=True)

    dims = normalize_event_dims(student_clean.ndim, event_dims)
    dtype = working_dtype(student_clean, teacher_clean, fake_clean)
    student = student_clean.to(dtype)
    teacher = teacher_clean.detach().to(dtype)
    fake = fake_clean.detach().to(dtype)
    if teacher_unconditional_clean is None:
        teacher_cfg = teacher
    else:
        unconditional = teacher_unconditional_clean.detach().to(dtype)
        teacher_cfg = unconditional + cfg_scale * (teacher - unconditional)
    cooperative = (student.detach() + teacher_cfg - fake).detach()
    normalizer_error = (student.detach() - teacher_cfg).abs()
    normalizer = (normalizer_error.mean(dim=dims) if dims else normalizer_error).clamp_min(
        normalizer_floor
    )
    expanded_normalizer = normalizer.reshape(*normalizer.shape, *([1] * len(dims)))
    delta = student - cooperative
    if huber_c is None:
        pointwise = delta.square()
    else:
        pointwise = torch.sqrt(delta.square() + huber_c**2) - huber_c
    pointwise = pointwise / expanded_normalizer
    per_sample = pointwise.mean(dim=dims) if dims else pointwise
    total = per_sample.mean()
    if not torch.isfinite(total):
        raise ValueError("TDM generator loss must be finite")
    return TDMGeneratorMetrics(
        total_loss=total,
        per_sample_loss=per_sample,
        cooperative_target=cooperative,
        normalizer=normalizer,
        teacher_fake_delta_rms=(teacher_cfg - fake).square().mean().sqrt(),
        student_teacher_rms=(student.detach() - teacher_cfg).square().mean().sqrt(),
    )


tdm_cooperative_distribution_matching_loss = tdm_generator_loss

__all__ = [
    "TDMFakeScoreMetrics",
    "TDMGeneratorMetrics",
    "tdm_cooperative_distribution_matching_loss",
    "tdm_fake_score_loss",
    "tdm_generator_loss",
]

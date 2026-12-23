"""Shared tensor validation and event-dimension conventions."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor

EventDims = int | Sequence[int] | None


def require_float_finite(name: str, value: Tensor) -> None:
    if not isinstance(value, Tensor) or not value.is_floating_point():
        raise TypeError(f"{name} must be a floating-point Tensor")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must contain only finite values")


def working_dtype(*values: Tensor) -> torch.dtype:
    if any(value.dtype in (torch.float16, torch.bfloat16) for value in values):
        return torch.float32
    return values[0].dtype


def require_finite_scalar(
    name: str,
    value: float,
    *,
    minimum: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite")
    if strictly_positive and numeric <= 0:
        raise ValueError(f"{name} must be finite and positive")
    if minimum is not None and numeric < minimum:
        raise ValueError(f"{name} must be finite and >= {minimum}")
    return numeric


def _resolve_explicit_dims(ndim: int, event_dims: Sequence[int]) -> tuple[int, ...]:
    normalized: list[int] = []
    for dim in event_dims:
        if isinstance(dim, bool) or not isinstance(dim, int):
            raise TypeError("event_dims must contain integers")
        resolved = dim + ndim if dim < 0 else dim
        if resolved < 0 or resolved >= ndim:
            raise ValueError(f"event dimension {dim} is out of range for rank {ndim}")
        normalized.append(resolved)
    if len(set(normalized)) != len(normalized):
        raise ValueError("event_dims must not contain duplicates")
    normalized.sort()
    if normalized and tuple(normalized) != tuple(range(normalized[0], ndim)):
        raise ValueError("event_dims must be a contiguous trailing block")
    return tuple(normalized)


def normalize_event_dims(
    ndim: int,
    event_dims: EventDims,
    *,
    default_leading: int = 1,
) -> tuple[int, ...]:
    if event_dims is None:
        if default_leading == 2:
            if ndim < 3:
                raise ValueError("default event dims require [batch, group, ...]")
            return tuple(range(2, ndim))
        return tuple(range(1, ndim)) if ndim > 1 else ()
    if isinstance(event_dims, int):
        if isinstance(event_dims, bool) or event_dims < 0 or event_dims > ndim:
            raise ValueError(f"event_dims count must be in [0, {ndim}]")
        return tuple(range(ndim - event_dims, ndim))
    return _resolve_explicit_dims(ndim, event_dims)


def leading_shape(value: Tensor, dims: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(size for index, size in enumerate(value.shape) if index not in dims)


def broadcast_leading_tensor(
    value: Tensor,
    reference: Tensor,
    dims: tuple[int, ...],
    *,
    name: str = "leading tensor",
) -> Tensor:
    expected = leading_shape(reference, dims)
    if tuple(value.shape) != expected:
        raise ValueError(f"{name} must have leading shape {expected}, got {tuple(value.shape)}")
    return value.reshape(*expected, *([1] * len(dims)))


def prepare_leading_tensor(
    name: str,
    value: Tensor,
    *,
    reference: Tensor,
    dims: tuple[int, ...],
    non_negative: bool = False,
    dtype: torch.dtype | None = None,
) -> Tensor:
    require_float_finite(name, value)
    expected = leading_shape(reference, dims)
    if tuple(value.shape) != expected:
        raise ValueError(f"{name} must have leading shape {expected}, got {tuple(value.shape)}")
    if value.device != reference.device:
        raise ValueError(f"{name} must be on the prediction device")
    if non_negative and bool((value < 0).any()):
        raise ValueError(f"{name} must be non-negative")
    return value.to(dtype=dtype or working_dtype(reference, value))


def optional_sample_weight(
    sample_weight: Tensor | None,
    *,
    reference: Tensor,
    dims: tuple[int, ...],
    dtype: torch.dtype | None = None,
) -> Tensor:
    target_dtype = dtype or working_dtype(reference)
    if sample_weight is None:
        return torch.ones(
            leading_shape(reference, dims),
            device=reference.device,
            dtype=target_dtype,
        )
    return prepare_leading_tensor(
        "sample_weight",
        sample_weight,
        reference=reference,
        dims=dims,
        non_negative=True,
        dtype=dtype,
    )


def broadcast_strict_fraction(name: str, value: Tensor, reference: Tensor) -> Tensor:
    require_float_finite(name, value)
    candidate = value
    while candidate.ndim < reference.ndim:
        candidate = candidate.unsqueeze(-1)
    try:
        candidate = torch.broadcast_to(candidate, reference.shape)
    except RuntimeError as error:
        raise ValueError(f"{name} must broadcast to the reference tensor") from error
    if bool(((candidate <= 0) | (candidate >= 1)).any()):
        raise ValueError(f"{name} must lie strictly inside (0, 1)")
    return candidate.to(device=reference.device, dtype=reference.dtype)


def require_matching_tensors(**values: Tensor) -> None:
    first_name, first = next(iter(values.items()))
    require_float_finite(first_name, first)
    for name, value in tuple(values.items())[1:]:
        require_float_finite(name, value)
        if value.shape != first.shape or value.device != first.device:
            raise ValueError(f"{name} must match {first_name} shape and device")


def rectified_flow_clean_output(
    query_state: Tensor,
    query_sigma: Tensor,
    velocity: Tensor,
) -> Tensor:
    require_matching_tensors(query_state=query_state, velocity=velocity)
    sigma = broadcast_strict_fraction("query_sigma", query_sigma, query_state)
    return query_state - sigma * velocity

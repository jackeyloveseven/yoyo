"""Regression tests for the batch-1 repairs, one negative case per repaired defect.

Every test pins the silent failure mode that was reachable before the fix, so a
revert of a single repair turns exactly one test red instead of degrading scores
quietly at training time.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

from mmtrainer.algorithms.flow_grpo.advantages import group_relative_advantages
from mmtrainer.algorithms.flow_grpo.config import FlowGRPOConfig
from mmtrainer.algorithms.latent_consistency.objectives import _pseudo_huber
from mmtrainer.algorithms.sft_dpo.objectives import flow_dpo_loss
from mmtrainer.config.spec import QualificationSpec
from mmtrainer.errors import CheckpointError
from mmtrainer.models.qwen_image import _require_matching_latent_shapes
from mmtrainer.nn.lora_moe import (
    LoRAExpertSpec,
    NativeLoRAMoEConfig,
    NativeLoRARouter,
    validate_lora_moe_config,
)
from mmtrainer.nn.schedules import lr_multiplier
from mmtrainer.rewards.identity import IdentityScorer
from mmtrainer.runtime.assets import LocalAssetStore
from mmtrainer.runtime.checkpoints import CompactParameterState, V2DirectoryCheckpointCodec

TRAINING_CODE_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = TRAINING_CODE_ROOT / "src"


# Fix 1: the engine core must stay importable without torch.


def _run_child(source: str) -> str:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(SOURCE_ROOT), env.get("PYTHONPATH", "")]).rstrip(
        os.pathsep
    )
    completed = subprocess.run(
        [sys.executable, "-c", source],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return completed.stdout.strip()


def test_engine_import_does_not_import_torch() -> None:
    # pytest already imported torch, so the assertion must run in a pristine
    # interpreter: a top-level "import torch" would only be visible there.
    child = (
        "import sys; import mmtrainer.engine; import mmtrainer.engine.runner;"
        " print('torch' in sys.modules)"
    )
    assert _run_child(child) == "False"


# Fix 2: the qualification receipt must be a full 64-char lowercase hex digest.


def test_qualification_receipt_rejects_non_sha256() -> None:
    with pytest.raises(ValidationError):
        QualificationSpec(runtime_receipt_sha256="NOT-A-HASH")
    # pattern= uses re.search, so a valid digest with junk around it used to pass.
    for invalid in ("0" * 63, "0" * 65, "z" + "0" * 64, "0" * 64 + "z"):
        with pytest.raises(ValidationError):
            QualificationSpec(runtime_receipt_sha256=invalid)
    digest = "0123456789abcdef" * 4
    assert QualificationSpec(runtime_receipt_sha256=digest).runtime_receipt_sha256 == digest
    assert QualificationSpec().runtime_receipt_sha256 is None


# Fix 3: warmup must not run past the start of the WSD decay window.


def test_wsd_warmup_must_end_before_decay_window() -> None:
    with pytest.raises(ValueError, match="wsd decay window"):
        lr_multiplier(
            900,
            total_steps=1000,
            warmup_steps=900,
            kind="wsd",
            wsd_decay_ratio=0.5,
        )
    # One step past the boundary is already discontinuous, so it must raise too.
    with pytest.raises(ValueError, match="wsd decay window"):
        lr_multiplier(
            501,
            total_steps=1000,
            warmup_steps=501,
            kind="wsd",
            wsd_decay_ratio=0.5,
        )


def test_wsd_warmup_at_decay_boundary_is_continuous() -> None:
    at_boundary = lr_multiplier(
        500, total_steps=1000, warmup_steps=500, kind="wsd", wsd_decay_ratio=0.5
    )
    just_before = lr_multiplier(
        499, total_steps=1000, warmup_steps=500, kind="wsd", wsd_decay_ratio=0.5
    )
    assert at_boundary == pytest.approx(1.0)
    assert just_before == pytest.approx(0.998)
    assert at_boundary - just_before < 0.01


# Fix 4: a zero noise level collapses the Flow-GRPO transition std.


def test_flow_grpo_config_rejects_non_positive_noise_level() -> None:
    with pytest.raises(ValueError, match="noise_level"):
        FlowGRPOConfig(noise_level=0.0)
    with pytest.raises(ValueError, match="noise_level"):
        FlowGRPOConfig(noise_level=-0.1)
    assert FlowGRPOConfig().noise_level == pytest.approx(0.7)


# Fix 5: route_prior must be a positive, correctly sized probability vector.


def _lora_moe_config(route_prior: tuple[float, ...] | None) -> NativeLoRAMoEConfig:
    return NativeLoRAMoEConfig(
        enabled=True,
        experts=(LoRAExpertSpec(name="alpha", path="weights/alpha.safetensors"),),
        context_dim=8,
        hidden_dim=4,
        num_blocks=4,
        block_group_size=2,
        route_prior=route_prior,
    )


def test_route_prior_rejects_zero_and_negative_entries() -> None:
    for prior in ((0.0, 1.0), (-0.5, 1.5), (float("nan"), 0.5)):
        with pytest.raises(ValueError, match="route_prior"):
            validate_lora_moe_config(_lora_moe_config(prior))
    # The router constructor goes through the same validation.
    with pytest.raises(ValueError, match="route_prior"):
        NativeLoRARouter(_lora_moe_config((0.0, 1.0)))


def test_route_prior_length_must_match_route_count() -> None:
    with pytest.raises(ValueError, match="route_prior length"):
        validate_lora_moe_config(_lora_moe_config((0.5,)))
    with pytest.raises(ValueError, match="route_prior length"):
        validate_lora_moe_config(_lora_moe_config((0.3, 0.3, 0.4)))


def test_route_prior_accepts_positive_vector_and_default() -> None:
    configured = validate_lora_moe_config(_lora_moe_config((0.25, 0.75)))
    assert configured.route_prior == (0.25, 0.75)
    assert NativeLoRARouter(configured).route_prior.tolist() == pytest.approx([0.25, 0.75])
    defaulted = validate_lora_moe_config(_lora_moe_config(None))
    assert defaulted.route_prior is None
    assert NativeLoRARouter(defaulted).route_prior.tolist() == pytest.approx([0.3, 0.7])


# Fix 6: pseudo-Huber with c == 0 must not divide by zero on backward.


def test_pseudo_huber_zero_threshold_gradient_at_zero_is_finite() -> None:
    delta = torch.zeros(2, 3, requires_grad=True)
    _pseudo_huber(delta, 0.0).sum().backward()
    assert delta.grad is not None
    assert torch.isfinite(delta.grad).all()
    # abs() takes the safe zero subgradient at delta == 0.
    assert not torch.any(delta.grad != 0)
    assert _pseudo_huber(torch.tensor([0.0, 2.0, -3.0]), 0.0).tolist() == [0.0, 2.0, 3.0]


# Fix 7: DPO reference errors must be detached from the policy graph.


def test_flow_dpo_reference_branch_carries_no_gradient() -> None:
    generator = torch.Generator().manual_seed(0)
    policy_chosen = torch.randn(2, 4, generator=generator, requires_grad=True)
    policy_rejected = torch.randn(2, 4, generator=generator, requires_grad=True)
    reference_chosen = torch.randn(2, 4, generator=generator, requires_grad=True)
    reference_rejected = torch.randn(2, 4, generator=generator, requires_grad=True)
    result = flow_dpo_loss(
        policy_chosen=policy_chosen,
        policy_rejected=policy_rejected,
        reference_chosen=reference_chosen,
        reference_rejected=reference_rejected,
        chosen_target=torch.randn(2, 4, generator=generator),
        rejected_target=torch.randn(2, 4, generator=generator),
        beta=0.1,
        sft_anchor_weight=0.1,
    )
    assert result.reference_chosen_error.requires_grad is False
    assert result.reference_rejected_error.requires_grad is False
    result.loss.backward()
    assert policy_chosen.grad is not None and torch.isfinite(policy_chosen.grad).all()
    assert policy_rejected.grad is not None and torch.isfinite(policy_rejected.grad).all()
    assert reference_chosen.grad is None
    assert reference_rejected.grad is None


# Fix 8: a single-sample group has zero variance and must be rejected.


def test_group_advantages_reject_single_sample_group() -> None:
    with pytest.raises(ValueError, match="at least two samples"):
        group_relative_advantages(torch.randn(4, 1))
    with pytest.raises(ValueError, match="must have shape"):
        group_relative_advantages(torch.randn(4, 1, 1))


def test_group_advantages_zero_variance_group_is_masked() -> None:
    result = group_relative_advantages(torch.tensor([[1.0, 1.0], [1.0, 2.0]]))
    assert result.zero_variance_mask.tolist() == [True, False]
    assert result.advantages[0].tolist() == [0.0, 0.0]
    assert result.advantages[1].tolist() == [-1.0, 1.0]
    assert group_relative_advantages(torch.randn(3, 4)).advantages.shape == (3, 4)


# Fix 9: every latent stream must share one spatial shape (MSRoPE indices).


def test_qwen_latent_streams_must_share_spatial_shape() -> None:
    target = torch.zeros(1, 4, 8, 16)
    with pytest.raises(ValueError, match="one spatial shape"):
        _require_matching_latent_shapes(target=target, control=torch.zeros(1, 4, 8, 8))
    with pytest.raises(ValueError, match="one spatial shape"):
        _require_matching_latent_shapes(
            win=torch.zeros(2, 4, 8, 16),
            lose=torch.zeros(2, 4, 16, 16),
        )
    assert _require_matching_latent_shapes(target=target, control=torch.zeros(1, 4, 8, 16)) is None
    assert (
        _require_matching_latent_shapes(
            target=target, control=target.clone(), win=target, lose=target
        )
        is None
    )


# Fix 10: tensors in a v2 manifest state must fail as CheckpointError.


def test_checkpoint_save_rejects_tensor_state(tmp_path: Path) -> None:
    codec = V2DirectoryCheckpointCodec()
    destination = tmp_path / "checkpoint"
    with pytest.raises(CheckpointError, match="JSON-serializable"):
        codec.save(destination, {"step": 1, "weights": torch.zeros(2)})
    assert not destination.exists()


def test_checkpoint_save_records_state_sha256(tmp_path: Path) -> None:
    codec = V2DirectoryCheckpointCodec()
    destination = tmp_path / "checkpoint"
    state = {"step": 3, "run_id": "unit-run"}
    manifest = codec.save(destination, state)
    digest = manifest["files"]["state.json"]
    assert re.fullmatch(r"[0-9a-f]{64}", digest) is not None
    state_bytes = (destination / "state.json").read_bytes()
    assert digest == hashlib.sha256(state_bytes).hexdigest()
    assert json.loads(state_bytes) == state
    assert codec.inspect(destination)["schema_version"] == "mmtrainer.checkpoint.v2"


# Fix 11: CompactParameterState must expose a dtype override (no silent bf16).


class _FakeAccelerator:
    """Minimal accelerate-compatible stand-in; the logic under test is the state holder."""

    def __init__(self, state: dict[str, torch.Tensor]) -> None:
        self._state = state

    def get_state_dict(self, model: object) -> dict[str, torch.Tensor]:
        return dict(self._state)

    def unwrap_model(self, model: object) -> object:
        return model


def test_compact_parameter_state_exposes_dtype_argument() -> None:
    signature = inspect.signature(CompactParameterState.__init__)
    assert "dtype" in signature.parameters
    assert signature.parameters["dtype"].default is None


def test_compact_parameter_state_preserves_requested_fp32() -> None:
    weight = torch.randn(2, 2, dtype=torch.float32)
    accelerator = _FakeAccelerator({"weight": weight})
    default_state = CompactParameterState(accelerator, object(), trainable_only=False).state_dict()
    assert default_state["weight"].dtype == torch.bfloat16
    fp32_state = CompactParameterState(
        accelerator, object(), trainable_only=False, dtype=torch.float32
    ).state_dict()
    assert fp32_state["weight"].dtype == torch.float32
    assert torch.equal(fp32_state["weight"], weight)


# Fix 12: content addressing is immutable, not an upsert.


def test_asset_registration_is_idempotent_for_identical_content(tmp_path: Path) -> None:
    store = LocalAssetStore(tmp_path / "store")
    source = tmp_path / "payload.bin"
    source.write_bytes(b"identical payload")
    first = store.register("dataset-asset", source)
    second = store.register("dataset-asset", source)
    assert first.sha256 == second.sha256
    assert store.resolve(second).read_bytes() == b"identical payload"


def test_asset_registration_refuses_different_content(tmp_path: Path) -> None:
    store = LocalAssetStore(tmp_path / "store")
    original = tmp_path / "original.bin"
    original.write_bytes(b"original bytes")
    conflicting = tmp_path / "conflicting.bin"
    conflicting.write_bytes(b"different bytes")
    ref = store.register("asset-id", original)
    with pytest.raises(ValueError, match="already exists"):
        store.register("asset-id", conflicting)
    assert store.resolve(ref).read_bytes() == b"original bytes"
    assert (tmp_path / "store" / "asset-id").read_bytes() == b"original bytes"
    # The rejected copy must not leave a staging file behind.
    assert [entry.name for entry in store.root_dir.iterdir()] == ["asset-id"]


# Fix 13: the zero default fallback must be loud, a non-zero default need not be.


def test_identity_zero_default_fallback_warns() -> None:
    scorer = IdentityScorer(default_score=0.0)
    with pytest.warns(RuntimeWarning, match="default_score=0.0"):
        scores = scorer([{"unknown_format": 1}, {"unknown_format": 2}])
    assert scores == [0.0, 0.0]


def test_identity_nonzero_default_does_not_warn() -> None:
    scorer = IdentityScorer(default_score=0.75)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        scores = scorer([{"unknown_format": 1}])
    assert scores == [0.75]
    assert [item for item in captured if issubclass(item.category, RuntimeWarning)] == []

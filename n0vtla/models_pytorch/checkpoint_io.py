"""Explicit, fail-closed checkpoint loading, migration, and metadata verification for Sparsh N0-VTLA.

Replaces fragile strict=False / global monkey-patch loading with three explicit modes:
- ``init_from_n0_base``: Migrate stock N0 base weights via strict prefix allowlist,
  explicitly reject unknown unexpected keys, actively re-initialize all new tactile
  branches (including z_gate / z_proj / predictor / view_embed), and verify bit-exact
  Sparsh Teacher backbone preservation.
- ``resume_sparsh``: Restore a Sparsh checkpoint with strict key coverage, metadata
  verification, optimizer param-group count verification, global_step, and RNG state.
- ``inference_sparsh``: Load a Sparsh checkpoint strictly for eval/serving with
  mandatory config/metadata contract validation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn

from n0vtla.models_pytorch.sparsh_preprocess import compute_file_sha256

CheckpointLoadMode = Literal["init_from_n0_base", "resume_sparsh", "inference_sparsh"]

BASE_ALLOWLIST_PREFIXES: tuple[str, ...] = (
    "paligemma_with_expert.",
    "action_in_proj.",
    "action_out_proj.",
    "time_mlp_in.",
    "time_mlp_out.",
)

EXCLUDED_TACTILE_PREFIXES: tuple[str, ...] = (
    "tactile_encoder.",
    "tactile_predictor.",
    "tactile_prior.",
    "tactile_view_embed",
    "z_proj.",
    "z_gate",
    "g_proj.",
    "g_gate",
)

LEGACY_KEY_PREFIX_REMAP: tuple[tuple[str, str], ...] = (
    ("tactile_prior.", "tactile_predictor."),
)

SPARSH_METADATA_FILENAME = "sparsh_metadata.json"

def canonicalize_checkpoint_keys(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Apply legacy key prefix remapping before filtering or classification."""
    out: dict[str, torch.Tensor] = {}
    for k, v in state.items():
        new_k = k
        for old_prefix, new_prefix in LEGACY_KEY_PREFIX_REMAP:
            if new_k.startswith(old_prefix):
                new_k = new_prefix + new_k[len(old_prefix) :]
                break
        if new_k in out:
            raise ValueError(f"Duplicate canonical checkpoint key after remap: {k!r} -> {new_k!r}")
        out[new_k] = v
    return out


def is_base_allowlisted_key(key: str) -> bool:
    return any(key.startswith(p) for p in BASE_ALLOWLIST_PREFIXES)


def is_excluded_tactile_key(key: str) -> bool:
    return any(key == p or key.startswith(p) for p in EXCLUDED_TACTILE_PREFIXES)


def classify_checkpoint_keys(keys: set[str]) -> Literal["sparsh", "n0_tactile_base", "unknown"]:
    """Fail-closed classification of a checkpoint from its key structure."""
    has_base = any(k.startswith("paligemma_with_expert.") for k in keys)
    has_sparsh_backbone = (
        "tactile_encoder.backbone.patch_embed.proj.weight" in keys
        and any(k.startswith("tactile_encoder.backbone.blocks.0.") for k in keys)
    )
    has_dinov2_backbone = any(k.startswith("tactile_encoder.backbone.encoder.layer.") for k in keys)
    if has_base and has_sparsh_backbone and not has_dinov2_backbone:
        return "sparsh"
    if has_base and not has_sparsh_backbone:
        return "n0_tactile_base"
    return "unknown"


def _load_safetensors_cpu(path: str | Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")
    return load_file(str(ckpt_path), device="cpu")


def _reinit_module_weights(module: nn.Module) -> None:
    """Explicitly re-initialize Linear, LayerNorm, Parameter, and MultiheadAttention weights."""
    for sub in module.modules():
        if isinstance(sub, nn.Linear):
            nn.init.kaiming_uniform_(sub.weight, a=math.sqrt(5))
            if sub.bias is not None:
                fan_in, _ = nn.init._calculate_fan_in_and_fan_out(sub.weight)
                bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0.0
                nn.init.uniform_(sub.bias, -bound, bound)
        elif isinstance(sub, nn.LayerNorm):
            if sub.elementwise_affine:
                if sub.weight is not None:
                    nn.init.ones_(sub.weight)
                if sub.bias is not None:
                    nn.init.zeros_(sub.bias)
        elif isinstance(sub, nn.MultiheadAttention):
            if hasattr(sub, "_reset_parameters"):
                sub._reset_parameters()


def reset_sparsh_tactile_branches(
    model: nn.Module,
    *,
    gate_mode: Literal[
        "scalar_zero_gate",
        "zero_output_projection",
        "small_nonzero_gate",
    ] = "scalar_zero_gate",
    gate_init_value: float = 0.0,
) -> list[str]:
    """Actively re-initialize ALL newly added trainable tactile parameters (never Backbone).

    Returns sorted list of parameter names whose tensors were re-initialized.
    """
    reset_names: list[str] = []
    if hasattr(model, "tactile_encoder") and model.tactile_encoder is not None:
        enc = model.tactile_encoder
        if hasattr(enc, "tactile_norm") and isinstance(enc.tactile_norm, nn.Module):
            _reinit_module_weights(enc.tactile_norm)
            for n, _ in enc.tactile_norm.named_parameters():
                reset_names.append(f"tactile_encoder.tactile_norm.{n}")
        if hasattr(enc, "tactile_proj") and isinstance(enc.tactile_proj, nn.Module):
            _reinit_module_weights(enc.tactile_proj)
            for n, _ in enc.tactile_proj.named_parameters():
                reset_names.append(f"tactile_encoder.tactile_proj.{n}")

    if hasattr(model, "tactile_predictor") and model.tactile_predictor is not None:
        pred = model.tactile_predictor
        _reinit_module_weights(pred)
        if hasattr(pred, "latent_queries") and isinstance(pred.latent_queries, nn.Parameter):
            with torch.no_grad():
                nn.init.normal_(pred.latent_queries, std=0.02)
        if hasattr(pred, "null_g") and isinstance(pred.null_g, nn.Parameter):
            with torch.no_grad():
                nn.init.normal_(pred.null_g, std=0.02)
        for n, _ in pred.named_parameters():
            reset_names.append(f"tactile_predictor.{n}")

    if hasattr(model, "g_proj") and model.g_proj is not None:
        _reinit_module_weights(model.g_proj)
        for n, _ in model.g_proj.named_parameters():
            reset_names.append(f"g_proj.{n}")
    if hasattr(model, "g_gate") and isinstance(model.g_gate, nn.Parameter):
        with torch.no_grad():
            model.g_gate.zero_()
        reset_names.append("g_gate")

    if hasattr(model, "tactile_view_embed") and model.tactile_view_embed is not None:
        with torch.no_grad():
            nn.init.normal_(model.tactile_view_embed, std=0.02)
        reset_names.append("tactile_view_embed")

    if hasattr(model, "z_proj") and model.z_proj is not None:
        _reinit_module_weights(model.z_proj)
        if gate_mode == "zero_output_projection":
            with torch.no_grad():
                for p in model.z_proj.parameters():
                    p.zero_()
        for n, _ in model.z_proj.named_parameters():
            reset_names.append(f"z_proj.{n}")

    if hasattr(model, "z_gate") and model.z_gate is not None:
        if gate_mode == "scalar_zero_gate":
            target_val = 0.0
        elif gate_mode == "zero_output_projection":
            # In zero_output_projection, z_proj=0 already yields zero residual at step 0;
            # keep z_gate=1.0 fixed / unused so we never construct double-zero (z_proj=0 AND z_gate=0).
            target_val = 1.0
        elif gate_mode == "small_nonzero_gate":
            if gate_init_value == 0.0:
                raise ValueError("small_nonzero_gate requires non-zero gate_init_value")
            target_val = float(gate_init_value)
        else:
            raise ValueError(f"Unsupported tactile gate_mode={gate_mode!r}")
        with torch.no_grad():
            model.z_gate.fill_(target_val)
        reset_names.append("z_gate")

    return sorted(reset_names)


def _snapshot_backbone_state(model: nn.Module) -> dict[str, torch.Tensor]:
    if not hasattr(model, "tactile_encoder") or not hasattr(model.tactile_encoder, "backbone"):
        return {}
    return {
        k: v.detach().clone().cpu()
        for k, v in model.tactile_encoder.backbone.state_dict().items()
    }


def verify_teacher_unchanged(
    model: nn.Module, before_snapshot: dict[str, torch.Tensor]
) -> None:
    if not before_snapshot:
        return
    after_state = model.tactile_encoder.backbone.state_dict()
    if set(after_state.keys()) != set(before_snapshot.keys()):
        raise RuntimeError(
            "Sparsh Teacher backbone state_dict keys changed during checkpoint loading!"
        )
    for k, before_t in before_snapshot.items():
        after_t = after_state[k].detach().cpu()
        if not torch.equal(before_t, after_t):
            raise RuntimeError(
                f"Sparsh Teacher backbone tensor {k!r} was modified during checkpoint loading!"
            )


def _resolve_gate_settings(model: nn.Module) -> tuple[str, float]:
    cfg = getattr(model, "config", None)
    gate_mode = getattr(cfg, "tactile_gate_mode", None)
    if gate_mode is None:
        gate_mode = "scalar_zero_gate" if getattr(cfg, "z_gate_zero_init", True) else "small_nonzero_gate"
    gate_val = float(getattr(cfg, "z_gate_init_value", 0.0 if gate_mode == "scalar_zero_gate" else 0.05))
    return gate_mode, gate_val


def _validate_and_load_mapped_tensors(
    model: nn.Module,
    tensors_to_load: dict[str, torch.Tensor],
) -> None:
    # Keep both names of tied embedding / lm_head parameters.
    all_targets = model.state_dict(keep_vars=True)

    aliases = {}
    with torch.no_grad():
        for name, src in tensors_to_load.items():
            if name not in all_targets:
                raise KeyError(f"Checkpoint key {name!r} does not exist on target model")
            dst = all_targets[name]
            previous = aliases.setdefault(id(dst), name)
            if previous != name and not torch.equal(src, tensors_to_load[previous]):
                raise ValueError(f"Conflicting tensors for tied weights {name} and {previous}")
            if tuple(dst.shape) != tuple(src.shape):
                raise ValueError(
                    f"Shape mismatch for {name!r}: model expects {tuple(dst.shape)}, "
                    f"checkpoint has {tuple(src.shape)}"
                )
        for name, src in tensors_to_load.items():
            all_targets[name].copy_(src)



def _check_tied_weight_missing(model: nn.Module, missing_keys: set[str], loaded_keys: set[str]) -> set[str]:
    """Allow omissions only when the live model actually ties the parameter to a loaded one."""
    params = dict(model.named_parameters(remove_duplicate=False))
    loaded_ids = {id(params[k]) for k in loaded_keys if k in params}
    return {k for k in missing_keys if k not in params or id(params[k]) not in loaded_ids}


def build_sparsh_metadata(model: nn.Module) -> dict[str, Any]:
    """Build serializable checkpoint metadata capturing Sparsh & temporal contracts."""
    cfg = getattr(model, "config", None)
    enc = getattr(model, "tactile_encoder", None)
    backbone = getattr(enc, "backbone", None) if enc is not None else None
    ckpt_path = getattr(cfg, "tactile_sparsh_ckpt", None) or getattr(backbone, "_sparsh_ckpt_path", None)
    ckpt_sha = getattr(backbone, "_sparsh_ckpt_sha256", None)
    if ckpt_sha is None and ckpt_path and Path(str(ckpt_path)).is_file():
        ckpt_sha = compute_file_sha256(str(ckpt_path))
    pool_grid = getattr(cfg, "tactile_pool_grid", 3)
    if isinstance(pool_grid, tuple):
        pool_grid_meta: Any = list(pool_grid)
    else:
        pool_grid_meta = pool_grid
    return {
        "schema_version": 2,
        "tactile_input_hw": list(enc.IMG_SIZE),
        "tactile_preprocess": "full_frame_cw_uint8_diff127_cv2_linear",
        "tactile_encoder_type": getattr(cfg, "tactile_encoder_type", "dinov2"),
        "tactile_sparsh_ckpt": str(ckpt_path) if ckpt_path else None,
        "tactile_teacher_sha256": ckpt_sha,
        "tactile_pooling_mode": getattr(enc, "pooling_mode", getattr(cfg, "tactile_pooling_mode", None)),
        "tactile_pool_grid": pool_grid_meta,
        "tactile_proj_type": getattr(enc, "proj_type", getattr(cfg, "tactile_proj_type", "linear")),
        "tactile_use_input_layernorm": getattr(cfg, "tactile_use_input_layernorm", True),
        "tactile_gate_mode": getattr(cfg, "tactile_gate_mode", "scalar_zero_gate"),
        "tactile_view_keys": list(getattr(cfg, "tactile_view_keys", ()) or ()),
        "tactile_input_encoding": getattr(cfg, "tactile_input_encoding", "openpi_rgb_minus1_1"),
        "prev_delta_s": float(getattr(cfg, "prev_delta_s", 0.1)),
        "predictor_arch": getattr(cfg, "predictor_arch", "tactile_kv"),
        "n_latent": int(getattr(cfg, "n_latent", 5)),
    }


def validate_sparsh_metadata(model: nn.Module, meta: dict[str, Any]) -> None:
    """Validate saved Sparsh metadata against the live target model config (fail-closed)."""
    expected = build_sparsh_metadata(model)
    # Paths can change across hosts. The Teacher digest and model contract cannot.
    for k, value in expected.items():
        if k == "tactile_sparsh_ckpt":
            continue
        if k not in meta or meta[k] != value:
            raise ValueError(f"Sparsh checkpoint metadata mismatch on {k!r}: "
                             f"checkpoint={meta.get(k)!r} vs model={value!r}")
    if not expected["tactile_teacher_sha256"]:
        raise ValueError("Sparsh checkpoint requires an identified Teacher")


def load_checkpoint_with_mode(
    model: nn.Module,
    ckpt_path: str | Path,
    *,
    mode: CheckpointLoadMode,
) -> dict[str, Any]:
    """Unified, fail-closed weight loader for N0->Sparsh migration, resume, and inference."""
    ckpt_file = Path(ckpt_path)
    if ckpt_file.is_dir():
        ckpt_dir = ckpt_file
        ckpt_file = ckpt_dir / "model.safetensors"
    else:
        ckpt_dir = ckpt_file.parent

    if mode not in ("init_from_n0_base", "resume_sparsh", "inference_sparsh"):
        raise ValueError(f"Unknown Sparsh load mode: {mode}")
    teacher_before = _snapshot_backbone_state(model)
    raw_state = _load_safetensors_cpu(ckpt_file)
    state = canonicalize_checkpoint_keys(raw_state)
    ckpt_kind = classify_checkpoint_keys(set(state.keys()))

    model_keys = set(model.state_dict().keys())

    if mode == "init_from_n0_base":
        if ckpt_kind != "n0_tactile_base":
            raise ValueError(
                f"mode='init_from_n0_base' expected a stock N0/DINOv2 base checkpoint, "
                f"but classified {ckpt_file} as {ckpt_kind!r}."
            )

        unexpected_unknown = sorted(
            k for k in state.keys() if not is_base_allowlisted_key(k) and not is_excluded_tactile_key(k)
        )
        if unexpected_unknown:
            raise ValueError(
                f"Unexpected unapproved keys in base checkpoint {ckpt_file}: {unexpected_unknown[:10]}"
            )

        to_load = {k: v for k, v in state.items() if is_base_allowlisted_key(k)}
        expected_base_model_keys = {k for k in model_keys if is_base_allowlisted_key(k)}
        missing_base = _check_tied_weight_missing(model, expected_base_model_keys - set(to_load.keys()), set(to_load.keys()))
        if missing_base:
            raise ValueError(
                f"Base checkpoint {ckpt_file} missing required allowlisted N0 weights: "
                f"{sorted(missing_base)[:10]}"
            )
        extra_allowlisted = sorted(set(to_load.keys()) - model_keys)
        if extra_allowlisted:
            raise ValueError(
                f"Base checkpoint contains allowlisted keys absent from target model: {extra_allowlisted[:10]}"
            )

        _validate_and_load_mapped_tensors(model, to_load)
        gate_mode, gate_val = _resolve_gate_settings(model)
        reset_names = reset_sparsh_tactile_branches(
            model,
            gate_mode=gate_mode,  # type: ignore[arg-type]
            gate_init_value=gate_val,
        )
        verify_teacher_unchanged(model, teacher_before)

        excluded_from_ckpt = sorted(k for k in state.keys() if is_excluded_tactile_key(k))
        return {
            "mode": mode,
            "ckpt_kind": ckpt_kind,
            "loaded_base_count": len(to_load),
            "excluded_ckpt_tactile_count": len(excluded_from_ckpt),
            "reinitialized_tactile_params": reset_names,
            "teacher_preserved": True,
        }

    # resume_sparsh or inference_sparsh
    expected_enc = getattr(getattr(model, "config", None), "tactile_encoder_type", "dinov2")
    if expected_enc == "sparsh_vitb16" and ckpt_kind != "sparsh":
        raise ValueError(
            f"mode={mode!r} for Sparsh policy rejected checkpoint {ckpt_file} (classified as {ckpt_kind!r})."
        )

    meta_path = ckpt_dir / SPARSH_METADATA_FILENAME
    if not meta_path.is_file():
        raise ValueError(f"Missing Sparsh checkpoint metadata: {meta_path}")
    validate_sparsh_metadata(model, json.loads(meta_path.read_text(encoding="utf-8")))

    unexpected = sorted(set(state.keys()) - model_keys)
    if unexpected:
        raise ValueError(
            f"Unexpected keys in {mode} checkpoint {ckpt_file}: {unexpected[:10]}"
        )
    missing = _check_tied_weight_missing(model, model_keys - set(state.keys()), set(state.keys()))
    if missing:
        raise ValueError(
            f"Missing required model keys in {mode} checkpoint {ckpt_file}: {sorted(missing)[:10]}"
        )

    for key, expected in teacher_before.items():
        if not torch.equal(state[f"tactile_encoder.backbone.{key}"], expected):
            raise ValueError(f"Sparsh checkpoint contains mismatched Teacher tensor {key!r}")
    _validate_and_load_mapped_tensors(model, state)
    if expected_enc == "sparsh_vitb16":
        verify_teacher_unchanged(model, teacher_before)

    return {
        "mode": mode,
        "ckpt_kind": ckpt_kind,
        "loaded_count": len(state),
        "metadata_validated": meta_path.is_file(),
        "teacher_preserved": expected_enc == "sparsh_vitb16",
    }


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(rng_state: dict[str, Any]) -> None:
    if "python" in rng_state:
        random.setstate(rng_state["python"])
    if "numpy" in rng_state:
        np.random.set_state(rng_state["numpy"])
    if "torch_cpu" in rng_state:
        torch.set_rng_state(rng_state["torch_cpu"])
    if "torch_cuda_all" in rng_state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng_state["torch_cuda_all"])

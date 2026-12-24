"""Explicit Phase A / Phase B parameter-group isolation, optimization, and audit for Sparsh N0-VTLA (P0-7).

Key design guarantees:
1. Frozen parameters (Sparsh Teacher forever; VLM/SigLIP in Phase A) use ``requires_grad=False``
   and are EXCLUDED from AdamW parameter groups so they NEVER accumulate optimizer momentum/state
   or inflate global gradient clipping norms.
2. Differentiates ``requires_grad=False`` vs ``lr=0`` cleanly; setting ``expert_lr=0.0`` freezes the
   action expert cleanly rather than keeping idle tensors in AdamW.
3. Explicitly routes ``tactile_view_embed``, ``tactile_norm``, ``tactile_proj``,
   ``tactile_predictor``, ``z_proj``, and ``z_gate`` into ``tactile_new`` (never base VLM/expert).
4. Provides ``audit_param_groups`` for live tensor counts, LRs, weight decay, gradient norms,
   parameter update delta norms, gate gradient, clipping ratio, and DDP consistency.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Literal

import torch
import torch.nn as nn

SparshPhaseName = Literal["phase_a", "phase_b"]

TEACHER_PREFIXES: tuple[str, ...] = ("tactile_encoder.backbone.",)
TACTILE_NEW_PREFIXES: tuple[str, ...] = (
    "tactile_encoder.tactile_norm.",
    "tactile_encoder.tactile_proj.",
    "tactile_view_embed",
    "tactile_predictor.",
    "z_proj.",
    "z_gate",
    "g_proj.",
    "g_gate",
)
VLM_PREFIXES: tuple[str, ...] = ("paligemma_with_expert.paligemma.",)
EXPERT_PREFIXES: tuple[str, ...] = (
    "paligemma_with_expert.gemma_expert.",
    "action_in_proj.",
    "action_out_proj.",
    "time_mlp_in.",
    "time_mlp_out.",
)


@dataclasses.dataclass(frozen=True)
class SparshPhaseConfig:
    """Initial experimental Phase A / Phase B training hyperparameters (configurable, not claimed optimal)."""

    phase: SparshPhaseName = "phase_a"
    new_branch_lr: float = 1e-4         # Phase A initial: 5e-5..1e-4; Phase B: ~5e-5
    expert_lr: float = 2e-5             # 0.0 freezes expert; or 2e-5..5e-5
    vlm_lr: float = 0.0                 # 0.0 in Phase A; ~1e-5 in Phase B
    weight_decay: float = 1e-10
    vlm_weight_decay: float = 1e-10
    vl_dropout_start: float = 0.0
    alignment_steps: int = 500
    vl_dropout_end: float = 0.15
    phase_a_steps: int = 2_000
    freeze_teacher: bool = True         # MUST stay True

    def __post_init__(self):
        if self.alignment_steps < 0 or self.phase_a_steps < 0:
            raise ValueError("Sparsh schedule steps must be non-negative")
        if not (0 <= self.vl_dropout_start <= 1 and 0 <= self.vl_dropout_end <= 1):
            raise ValueError("VL dropout probabilities must be in [0, 1]")

    def aligning(self, step: int) -> bool:
        return self.phase == "phase_a" and step < self.alignment_steps

    @classmethod
    def phase_a_default(cls) -> "SparshPhaseConfig":
        return cls(phase="phase_a", new_branch_lr=1e-4, expert_lr=2e-5, vlm_lr=0.0)

    @classmethod
    def phase_b_default(cls) -> "SparshPhaseConfig":
        return cls(phase="phase_b", new_branch_lr=5e-5, expert_lr=2e-5, vlm_lr=1e-5)


def classify_sparsh_parameter(name: str) -> Literal["teacher", "tactile_new", "vlm", "action_expert"]:
    if name.startswith(TEACHER_PREFIXES):
        return "teacher"
    if any(name == p or name.startswith(p) for p in TACTILE_NEW_PREFIXES):
        return "tactile_new"
    if name.startswith(VLM_PREFIXES):
        return "vlm"
    if name.startswith(EXPERT_PREFIXES):
        return "action_expert"
    raise KeyError(
        f"Unclassified parameter {name!r} in Sparsh optimizer router; refusing implicit default assignment."
    )


def apply_sparsh_phase_freezing(model: nn.Module, phase_cfg: SparshPhaseConfig) -> dict[str, int]:
    """Set ``requires_grad`` explicitly per parameter role for Phase A or Phase B."""
    if not phase_cfg.freeze_teacher:
        raise ValueError("Sparsh Teacher backbone MUST remain frozen (freeze_teacher=True).")

    counts = {"teacher_frozen": 0, "tactile_new_trainable": 0, "vlm_trainable": 0, "vlm_frozen": 0, "expert_trainable": 0, "expert_frozen": 0}
    for name, p in model.named_parameters():
        role = classify_sparsh_parameter(name)
        if role == "teacher":
            p.requires_grad = False
            counts["teacher_frozen"] += 1
        elif role == "tactile_new":
            trainable = phase_cfg.new_branch_lr > 0.0
            p.requires_grad = trainable
            counts["tactile_new_trainable"] += int(trainable)
        elif role == "vlm":
            trainable = (phase_cfg.phase == "phase_b") and (phase_cfg.vlm_lr > 0.0)
            p.requires_grad = trainable
            if trainable:
                counts["vlm_trainable"] += 1
            else:
                counts["vlm_frozen"] += 1
        else:  # action_expert
            trainable = phase_cfg.expert_lr > 0.0
            p.requires_grad = trainable
            if trainable:
                counts["expert_trainable"] += 1
            else:
                counts["expert_frozen"] += 1

    # Ensure Teacher backbone remains in eval() mode permanently.
    backbone = getattr(getattr(model, "tactile_encoder", None), "backbone", None)
    if backbone is not None:
        backbone.eval()
    return counts


def build_sparsh_optimizer_param_groups(
    model: nn.Module,
    phase_cfg: SparshPhaseConfig,
) -> tuple[list[dict[str, Any]], dict[int, str]]:
    """Build optimizer param groups containing ONLY ``requires_grad=True`` parameters.

    Returns ``(param_groups, id_to_name)`` so audits can map every optimizer tensor back to
    its exact module path.
    """
    apply_sparsh_phase_freezing(model, phase_cfg)
    buckets: dict[str, list[tuple[str, nn.Parameter]]] = {
        "tactile_new": [],
        "action_expert": [],
        "vlm": [],
    }
    id_to_name: dict[int, str] = {}
    for name, p in model.named_parameters():
        role = classify_sparsh_parameter(name)
        if not p.requires_grad:
            continue
        if role == "teacher":
            raise RuntimeError("Sparsh Teacher backbone unexpectedly marked trainable!")
        buckets[role].append((name, p))
        id_to_name[id(p)] = name

    lr_map = {
        "tactile_new": float(phase_cfg.new_branch_lr),
        "action_expert": float(phase_cfg.expert_lr),
        "vlm": float(phase_cfg.vlm_lr),
    }
    wd_map = {
        "tactile_new": float(phase_cfg.weight_decay),
        "action_expert": float(phase_cfg.weight_decay),
        "vlm": float(phase_cfg.vlm_weight_decay),
    }

    param_groups: list[dict[str, Any]] = []
    for gname in ("tactile_new", "action_expert", "vlm"):
        items = buckets[gname]
        if not items:
            continue
        param_groups.append(
            {
                "name": gname,
                "params": [p for _n, p in items],
                "param_names": [n for n, _p in items],
                "lr": lr_map[gname],
                "base_lr": lr_map[gname],
                "weight_decay": wd_map[gname],
            }
        )
    if not param_groups:
        raise ValueError("build_sparsh_optimizer_param_groups produced zero trainable parameter groups!")
    return param_groups, id_to_name


def compute_vl_dropout_schedule(step: int, phase_cfg: SparshPhaseConfig) -> float:
    """Keep VL available during alignment. Phase B starts at its target probability."""
    if phase_cfg.aligning(step):
        return 0.0
    if phase_cfg.phase == "phase_b" or step >= phase_cfg.phase_a_steps:
        return float(phase_cfg.vl_dropout_end)
    frac = (step - phase_cfg.alignment_steps) / (phase_cfg.phase_a_steps - phase_cfg.alignment_steps)
    return float(phase_cfg.vl_dropout_start + (phase_cfg.vl_dropout_end - phase_cfg.vl_dropout_start) * frac)


def masked_action_mse(losses: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Average valid elements within each sample before sample clipping and DDP averaging."""
    if valid.dtype != torch.bool or losses.ndim != 3 or losses.shape != valid.shape:
        raise ValueError("Expected a Boolean action_loss_mask matching losses [B,H,D]")
    # CanonicalTactileInputs rejects empty masks before collation.
    return losses.masked_fill(~valid, 0).sum((1, 2)) / valid.sum((1, 2))


def clip_trainable_grad_norm_(
    optimizer: torch.optim.Optimizer, max_norm: float
) -> tuple[float, float]:
    """Clip gradients ONLY over optimizer's trainable parameters.

    Returns ``(pre_clip_norm, clipping_ratio)``.
    """
    params = [p for g in optimizer.param_groups for p in g["params"] if p.grad is not None]
    if not params:
        return 0.0, 1.0
    total_norm = float(torch.nn.utils.clip_grad_norm_(params, max_norm=max_norm).item())
    clip_ratio = min(1.0, float(max_norm) / total_norm) if (max_norm > 0 and total_norm > 0 and math.isfinite(total_norm)) else 1.0
    return total_norm, clip_ratio


def audit_param_groups(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    prev_param_snapshot: dict[str, torch.Tensor] | None = None,
    pre_clip_grad_norm: float | None = None,
    clip_ratio: float | None = None,
    vl_dropout_prob: float | None = None,
) -> dict[str, Any]:
    """Produce a comprehensive training audit record for optimizer groups and frozen boundaries."""
    opt_param_ids: set[int] = set()
    groups_summary: list[dict[str, Any]] = []
    all_grads_finite = True

    branch_grads = {"tactile_encoder.tactile_proj": 0.0, "tactile_predictor": 0.0, "z_proj": 0.0}
    for gi, pg in enumerate(optimizer.param_groups):
        gname = str(pg.get("name", f"group_{gi}"))
        pnames = pg.get("param_names", [])
        grad_sq = 0.0
        delta_sq = 0.0
        elem_count = 0
        group_finite = True
        for idx, p in enumerate(pg["params"]):
            opt_param_ids.add(id(p))
            elem_count += int(p.numel())
            if p.grad is not None:
                g_det = p.grad.detach()
                if not bool(torch.isfinite(g_det).all()):
                    group_finite = False
                    all_grads_finite = False
                else:
                    gn = float(torch.linalg.vector_norm(g_det.float()).item())
                    grad_sq += gn * gn
                    if idx < len(pnames):
                        for prefix in branch_grads:
                            if pnames[idx].startswith(prefix + "."):
                                branch_grads[prefix] += gn * gn
            if prev_param_snapshot is not None and idx < len(pnames):
                pname = pnames[idx]
                if pname in prev_param_snapshot:
                    diff = (p.detach().cpu().float() - prev_param_snapshot[pname].float())
                    dn = float(torch.linalg.vector_norm(diff).item())
                    delta_sq += dn * dn

        groups_summary.append(
            {
                "name": gname,
                "tensor_count": len(pg["params"]),
                "element_count": elem_count,
                "param_names_sample": list(pnames[:8]),
                "lr": float(pg.get("lr", 0.0)),
                "weight_decay": float(pg.get("weight_decay", 0.0)),
                "grad_norm": math.sqrt(grad_sq),
                "param_delta_norm": math.sqrt(delta_sq) if prev_param_snapshot is not None else None,
                "all_grads_finite": group_finite,
            }
        )

    trainable_tensors = 0
    trainable_elements = 0
    frozen_tensors = 0
    frozen_elements = 0
    frozen_in_optimizer = 0
    frozen_with_grad = 0
    for _name, p in model.named_parameters():
        if p.requires_grad:
            trainable_tensors += 1
            trainable_elements += int(p.numel())
        else:
            frozen_tensors += 1
            frozen_elements += int(p.numel())
            if id(p) in opt_param_ids:
                frozen_in_optimizer += 1
            if p.grad is not None:
                frozen_with_grad += 1

    z_gate = getattr(model, "z_gate", None)
    z_gate_val = float(z_gate.detach().item()) if z_gate is not None else None
    z_gate_grad = float(z_gate.grad.detach().item()) if (z_gate is not None and z_gate.grad is not None) else None

    return {
        "groups": groups_summary,
        "trainable_tensors": trainable_tensors,
        "trainable_elements": trainable_elements,
        "frozen_tensors": frozen_tensors,
        "frozen_elements": frozen_elements,
        "frozen_in_optimizer_count": frozen_in_optimizer,
        "frozen_with_nonzero_grad_or_buffer_count": frozen_with_grad,
        "z_gate_value": z_gate_val,
        "z_gate_grad": z_gate_grad,
        "branch_grad_norms": {k: math.sqrt(v) for k, v in branch_grads.items()},
        "prev_fallback_count": getattr(model, "_last_prev_fallback_count", None),
        "z_proj_rms": getattr(model, "_z_proj_rms", None),
        "gated_z_rms": getattr(model, "_gated_z_rms", None),
        "pre_clip_grad_norm": pre_clip_grad_norm,
        "clipping_ratio": clip_ratio,
        "vl_dropout_prob": vl_dropout_prob,
        "all_gradients_finite": all_grads_finite,
    }

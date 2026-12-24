"""Frozen DINOv2 tactile encoder + trainable projection.

This encoder does NOT compute the tactile difference: it encodes whatever image it is
given. In the VTLA pipeline the caller (n0vtla_policy.py::_build_g) forms the
tac_t - tac_0 difference and passes it in, so g = DINOv2(tac_t - tac_0) per view.

Output: 10 tokens per image (1 CLS + 3x3 avg-pooled spatial), each of
`llm_dim` dimensionality (matching the Gemma VLM hidden size).

The DINOv2 backbone is frozen for three reasons (see spec §2.8.3):
  1. Preserves general-purpose self-supervised features.
  2. Enables external-user migration: their adapter only trains `tactile_proj`.
  3. Saves ~350MB/GPU of activation+optimizer memory.

External users can subclass this or provide their own class satisfying
the `TactileEncoder` Protocol.

Phase 2 upgrade (NOT this plan): swap to `facebook/dinov3-vitb16-pretrain-lvd1689m`
once n0vtla's `transformers==4.53.2` pin is lifted to >=4.56.0. The Protocol +
3x3 pool layout work for both backbones (DINOv3 ViT-B/16 produces 14x14=196 spatial
tokens at 224 input vs DINOv2's 16x16=256; `adaptive_avg_pool2d(grid, 3)` handles both).
"""
from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

import torch
import torch.nn as nn
import torch.nn.functional as F

from n0vtla_client.image_tools import SPARSH_TARGET_HW


@runtime_checkable
class TactileEncoder(Protocol):
    """Public interface. out_dim must match the VLM hidden dimension."""
    out_dim: int

    def __call__(self, imgs: torch.Tensor) -> torch.Tensor:
        """Accept either uint8 ``(B, 3, H, W)`` or pre-normalized float tensor.

        Concrete implementations handle both dtypes internally:
        - ``torch.uint8``: apply full preprocessing (e.g. ImageNet normalize)
        - ``torch.float32`` / ``torch.bfloat16``: passed through untouched. The default
          impl applies NO normalization to float input. In the VTLA pipeline the float
          input is a pre-computed tac_t - tac_0 diff, which is intentionally NOT
          ImageNet-normalized (see FrozenDINOv2TactileEncoder._dinov2_preprocess).

        Returns: (B, N, out_dim) where N == 10 for the default impl.
        """
        ...


class FrozenDINOv2TactileEncoder(nn.Module):
    """Default tactile encoder: frozen DINOv2-base + CLS+3x3 pool + linear proj.

    Backbone: facebook/dinov2-base (ViT-B/14, 768-dim, ~86M params, frozen).
    Projection: trainable nn.Linear(768, llm_dim).
    Tokens out: 10 per image = 1 CLS + 3x3 avg-pooled spatial grid.

    Phase 2 upgrade note: to switch to DINOv3 (`facebook/dinov3-vitb16-pretrain-lvd1689m`),
    update BACKBONE_NAME and rename the class. Blocked until n0vtla's transformers pin
    is lifted from ==4.53.2 to >=4.56.0. Architecture and token layout are identical.
    """

    BACKBONE_NAME = "facebook/dinov2-base"
    BACKBONE_DIM = 768
    N_TOKENS = 10  # == 1 + pool_grid**2 at the default pool_grid=3; use the n_tokens property for the runtime count

    def __init__(self, llm_dim: int, pool_grid: int = 3):
        super().__init__()
        from transformers import AutoModel

        self.pool_grid = pool_grid
        self.backbone = AutoModel.from_pretrained(self.BACKBONE_NAME)
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()
        self.tactile_proj = nn.Linear(self.BACKBONE_DIM, llm_dim)
        self.out_dim = llm_dim
        # ImageNet normalization constants — registered as buffers so they
        # move to GPU automatically with .to(device) / .cuda().
        self.register_buffer(
            "imagenet_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
        )

    @property
    def n_tokens(self) -> int:
        return 1 + self.pool_grid * self.pool_grid

    def train(self, mode: bool = True) -> "FrozenDINOv2TactileEncoder":
        """Keep backbone in eval mode even when module is set to train.
        Prevents DINOv2 dropout layers from activating during training.
        """
        super().train(mode)
        self.backbone.eval()
        return self

    def _pool_spatial(self, spatial_tokens: torch.Tensor) -> torch.Tensor:
        """Reshape (B, S, D) patch tokens back to a (B, D, side, side) grid and
        adaptive-avg-pool to pool_grid x pool_grid, returning (B, pool_grid**2, D).

        Assumes S is a perfect square (DINOv2 emits a square patch grid, e.g. 16x16=256).
        """
        B, S, D = spatial_tokens.shape
        side = int(S ** 0.5)
        assert side * side == S, f"non-square spatial: {S}"
        grid = spatial_tokens.transpose(1, 2).reshape(B, D, side, side)
        pooled = F.adaptive_avg_pool2d(grid, self.pool_grid)
        return pooled.flatten(2).transpose(1, 2)

    def _dinov2_preprocess(self, imgs: torch.Tensor) -> torch.Tensor:
        """Apply ImageNet normalization to uint8 input; pass float input through unchanged.

        uint8 (B, 3, H, W) -> float32 / 255, then (x - imagenet_mean) / imagenet_std.
        float32 / bfloat16 -> returned AS-IS (this method applies NO normalization).

        NOTE: the production path (n0vtla_policy.py::_build_g) feeds a FLOAT
        tac_t - tac_0 DIFFERENCE image, so it takes the pass-through branch and the
        frozen DINOv2 sees the raw diff WITHOUT ImageNet normalization. This is
        intentional for v0 (the diff, not a natural image, is the conditioning signal)
        and the resulting model is robot-validated. The uint8 branch exists for
        standalone / test callers that pass a single natural image.
        """
        if imgs.dtype == torch.uint8:
            imgs = imgs.float() / 255.0
            imgs = (imgs - self.imagenet_mean) / self.imagenet_std
        return imgs

    def encode_backbone(self, imgs: torch.Tensor) -> torch.Tensor:
        """Frozen backbone -> n_tokens x 768 features (CLS + pool_grid^2 pooled), BEFORE proj.

        Split from ``project`` so the frozen-backbone features can be precomputed and
        cached offline (the OPTIONAL latent-cache training speedup, OFF by default). The
        online path never calls this directly: it calls ``forward``, which chains
        encode_backbone -> project. The backbone is frozen so its output is constant
        across training, while ``tactile_proj`` keeps training end-to-end and is applied
        by ``project`` at train time.

        Returns (B, n_tokens, BACKBONE_DIM=768); n_tokens == 1 + pool_grid^2 (10 default).
        """
        imgs = self._dinov2_preprocess(imgs)
        with torch.no_grad():
            hs = self.backbone(pixel_values=imgs).last_hidden_state
        cls = hs[:, :1]
        pooled = self._pool_spatial(hs[:, 1:])
        return torch.cat([cls, pooled], dim=1)

    def project(self, backbone_tokens: torch.Tensor) -> torch.Tensor:
        """Apply the trainable projection to backbone tokens (online or cached).

        (B, N_TOKENS, 768) → (B, N_TOKENS, llm_dim). Lets the latent path consume
        cached 768-dim features without re-running DINOv2.
        """
        return self.tactile_proj(backbone_tokens)

    def forward(self, imgs: torch.Tensor) -> torch.Tensor:
        return self.tactile_proj(self.encode_backbone(imgs))

    def __call__(self, imgs: torch.Tensor) -> torch.Tensor:
        return self.forward(imgs)


SparshPoolingMode = Literal[
    "register_only",
    "register_plus_3x3",
    "register_plus_4x3",
    "full_patch",
]
SparshProjType = Literal["linear", "mlp"]


_SPARSH_PATCH_SIZE = 16
_SPARSH_GRID = (SPARSH_TARGET_HW[0] // _SPARSH_PATCH_SIZE, SPARSH_TARGET_HW[1] // _SPARSH_PATCH_SIZE)


def resolve_sparsh_pool_grid(
    pool_grid: int | tuple[int, int] = 3,
    pooling_mode: SparshPoolingMode | None = None,
) -> tuple[SparshPoolingMode, tuple[int, int]]:
    """Normalize pooling mode and 2D pool_grid specification."""
    if pooling_mode is not None:
        if pooling_mode == "register_only":
            return "register_only", (0, 0)
        if pooling_mode == "register_plus_3x3":
            return "register_plus_3x3", (3, 3)
        if pooling_mode == "register_plus_4x3":
            return "register_plus_4x3", (4, 3)
        if pooling_mode == "full_patch":
            return "full_patch", _SPARSH_GRID
        raise ValueError(f"Unsupported pooling_mode={pooling_mode!r}")

    if isinstance(pool_grid, int):
        if pool_grid <= 0:
            return "register_only", (0, 0)
        if pool_grid == 3:
            return "register_plus_3x3", (3, 3)
        if pool_grid == 15 or pool_grid == 20:
            return "register_plus_4x3", (pool_grid, pool_grid)
        return "register_plus_3x3", (pool_grid, pool_grid)
    if isinstance(pool_grid, (tuple, list)) and len(pool_grid) == 2:
        ph, pw = int(pool_grid[0]), int(pool_grid[1])
        if ph <= 0 or pw <= 0:
            return "register_only", (0, 0)
        if (ph, pw) == (3, 3):
            return "register_plus_3x3", (3, 3)
        if (ph, pw) == (4, 3):
            return "register_plus_4x3", (4, 3)
        if (ph, pw) == _SPARSH_GRID:
            return "full_patch", _SPARSH_GRID
        return "register_plus_4x3", (ph, pw)
    raise ValueError(f"Unsupported pool_grid={pool_grid!r}")


class FrozenSparshViTTactileEncoder(nn.Module):
    """Sparsh-Xense ViT-B/16 tactile encoder with configurable pooling & projection.

    Backbone: 6-channel Sparsh ViT-B/16 (448x256, patch 16 -> 28x16 spatial grid,
    1 register token, sinusoidal pos_embed, frozen).
    Inputs to ``encode_backbone`` / ``forward`` MUST be strict 6-channel background-diff
    pairs ``[curr_bgdiff, prev_bgdiff]`` in float32 ``[0, 1]`` with shape ``(B, 6, 448, 256)``.
    Use ``sparsh_preprocess.build_sparsh_pair(..., encoding=...)`` for raw camera frames.
    """

    BACKBONE_DIM = 768
    IMG_SIZE = SPARSH_TARGET_HW
    PATCH_SIZE = _SPARSH_PATCH_SIZE
    GRID_H, GRID_W = _SPARSH_GRID
    IN_CHANS = 6
    N_TOKENS = 10

    def __init__(
        self,
        llm_dim: int,
        ckpt_path: str | None = None,
        pool_grid: int | tuple[int, int] = 3,
        pooling_mode: SparshPoolingMode | None = None,
        proj_type: SparshProjType = "linear",
        use_input_layernorm: bool = True,
        proj_hidden_dim: int = 1024,
        backbone_layer_index: int | None = None,
        allow_random_backbone: bool = False,
        expected_sha256: str | None = None,
    ) -> None:
        super().__init__()
        from n0vtla.models_pytorch.sparsh_vit import build_sparsh_vit_base

        resolved_mode, grid_hw = resolve_sparsh_pool_grid(pool_grid=pool_grid, pooling_mode=pooling_mode)
        self.pooling_mode: SparshPoolingMode = resolved_mode
        self.pool_grid_hw: tuple[int, int] = grid_hw
        self.pool_grid = grid_hw[0] if grid_hw[0] == grid_hw[1] else grid_hw
        self.proj_type: SparshProjType = proj_type
        self.use_input_layernorm = bool(use_input_layernorm)
        self.backbone_layer_index = backbone_layer_index

        if proj_type not in ("linear", "mlp"):
            raise ValueError(f"Unsupported proj_type={proj_type!r}; expected 'linear' or 'mlp'")

        self.backbone = build_sparsh_vit_base(
            ckpt_path=ckpt_path,
            strict=True,
            allow_random_backbone=allow_random_backbone,
            expected_sha256=expected_sha256,
        )
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

        self.tactile_norm: nn.Module = (
            nn.LayerNorm(self.BACKBONE_DIM) if self.use_input_layernorm else nn.Identity()
        )
        if proj_type == "linear":
            self.tactile_proj: nn.Module = nn.Linear(self.BACKBONE_DIM, llm_dim)
        else:
            self.tactile_proj = nn.Sequential(
                nn.Linear(self.BACKBONE_DIM, int(proj_hidden_dim)),
                nn.GELU(),
                nn.Linear(int(proj_hidden_dim), llm_dim),
            )
        self.out_dim = llm_dim

    @property
    def n_tokens(self) -> int:
        if self.pooling_mode == "register_only":
            return 1
        if self.pooling_mode == "full_patch":
            return 1 + self.GRID_H * self.GRID_W
        return 1 + self.pool_grid_hw[0] * self.pool_grid_hw[1]

    def train(self, mode: bool = True) -> "FrozenSparshViTTactileEncoder":
        super().train(mode)
        self.backbone.eval()
        return self

    @classmethod
    def build_sparsh_pair(
        cls,
        tac_t: torch.Tensor,
        tac_0: torch.Tensor,
        tac_prev: torch.Tensor | None = None,
        *,
        encoding: Literal["uint8_rgb_0_255", "float_rgb_0_1", "openpi_rgb_minus1_1"],
        curr_valid: torch.Tensor | None = None,
        prev_valid: torch.Tensor | None = None,
        bg_valid: torch.Tensor | None = None,
        allow_missing_prev_fallback: bool = True,
        strict_validation: bool | None = None,
    ) -> torch.Tensor:
        """Build 6-channel ``[curr_bgdiff, prev_bgdiff]`` tensor using explicit input encoding."""
        from n0vtla.models_pytorch.sparsh_preprocess import build_sparsh_pair as _build_pair

        pair_6ch, _mask, _stats = _build_pair(
            tac_t,
            tac_prev,
            tac_0,
            encoding=encoding,
            layout="bchw",
            curr_valid=curr_valid,
            prev_valid=prev_valid,
            bg_valid=bg_valid,
            allow_missing_prev_fallback=allow_missing_prev_fallback,
            target_hw=cls.IMG_SIZE,
            strict_validation=strict_validation,
        )
        return pair_6ch

    def _pool_spatial(self, spatial_tokens: torch.Tensor) -> torch.Tensor:
        """Restore the full-frame patch grid before spatial pooling."""
        if self.pooling_mode == "register_only":
            return spatial_tokens[:, :0, :]
        if self.pooling_mode == "full_patch":
            return spatial_tokens
        B, S, D = spatial_tokens.shape
        expected = self.GRID_H * self.GRID_W
        if S != expected:
            raise ValueError(
                f"Unexpected spatial token count S={S} (expected {expected} for {self.GRID_H}x{self.GRID_W} grid)"
            )
        grid = spatial_tokens.transpose(1, 2).reshape(B, D, self.GRID_H, self.GRID_W)
        pooled = F.adaptive_avg_pool2d(grid, self.pool_grid_hw)
        return pooled.flatten(2).transpose(1, 2)

    def encode_backbone(self, imgs: torch.Tensor) -> torch.Tensor:
        """Frozen Sparsh ViT-B/16 -> (B, n_tokens, 768) BEFORE norm/proj.

        Refuses silent 3ch->6ch duplication and silent geometry resizing.
        """
        if imgs.ndim != 4:
            raise ValueError(f"Expected 4D BCHW tensor, got shape {tuple(imgs.shape)}")
        if imgs.shape[1] != self.IN_CHANS:
            raise ValueError(
                f"FrozenSparshViTTactileEncoder requires pre-built {self.IN_CHANS}-channel bgdiff "
                f"tensor [curr_bgdiff, prev_bgdiff], got {imgs.shape[1]} channels. "
                "Silent 3ch->6ch duplication is forbidden."
            )
        if tuple(imgs.shape[-2:]) != self.IMG_SIZE:
            raise ValueError(
                f"FrozenSparshViTTactileEncoder requires exact {self.IMG_SIZE} spatial size, "
                f"got {tuple(imgs.shape[-2:])}. Silent interpolation/stretching is forbidden."
            )
        if not torch.is_floating_point(imgs):
            raise ValueError(
                f"encode_backbone requires floating-point [0, 1] 6ch pairs, got dtype={imgs.dtype}."
            )
        imgs_f = imgs.float()
        if imgs_f.device.type == "cpu" and imgs_f.numel() > 0:
            if not bool(torch.isfinite(imgs_f).all()):
                raise ValueError("Non-finite values (NaN/Inf) passed to encode_backbone.")
            vmin, vmax = float(imgs_f.min()), float(imgs_f.max())
            if vmin < -1e-3 or vmax > 1.0 + 1e-3:
                raise ValueError(
                    f"encode_backbone 6ch input out of [0, 1] range: min={vmin:.6g}, max={vmax:.6g}"
                )

        with torch.no_grad():
            if self.backbone_layer_index is not None:
                feats = self.backbone.forward_intermediate_layers(
                    imgs_f, (int(self.backbone_layer_index),)
                )[int(self.backbone_layer_index)]
            else:
                feats = self.backbone.forward_features(imgs_f)
        reg = feats["x_norm_regtokens"]
        if self.pooling_mode == "register_only":
            return reg
        pooled = self._pool_spatial(feats["x_norm_patchtokens"])
        return torch.cat([reg, pooled], dim=1)

    def project(self, backbone_tokens: torch.Tensor) -> torch.Tensor:
        normed = self.tactile_norm(backbone_tokens)
        return self.tactile_proj(normed.to(self._proj_dtype()))

    def _proj_dtype(self) -> torch.dtype:
        for p in self.tactile_proj.parameters():
            return p.dtype
        return torch.float32

    def forward(self, imgs: torch.Tensor) -> torch.Tensor:
        return self.project(self.encode_backbone(imgs))

    def __call__(self, imgs: torch.Tensor) -> torch.Tensor:
        return self.forward(imgs)


class TactileCrossAttnLayer(nn.Module):
    """Pre-norm cross-attention + FFN block: queries q attend over key/value kv.

    Per call: q = q + MHA(LN(q), LN(kv), LN(kv)); q = q + FFN(LN(q)). q and kv are
    layer-normed separately because they come from different sources (action/latent
    queries vs. tactile/context tokens).

    Args:
        hidden_dim: token width (shared by q and kv).
        n_heads:    number of attention heads.

    kv_mask (in forward): optional (B, N_kv) bool, True = valid kv token. It is inverted
    to MultiheadAttention's key_padding_mask (True = ignore). A row whose kv are ALL
    masked makes softmax over all -inf produce NaN; such rows are sanitized to 0.
    """
    def __init__(self, hidden_dim: int, n_heads: int):
        super().__init__()
        self.norm_q = nn.LayerNorm(hidden_dim)
        self.norm_kv = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(hidden_dim, n_heads, batch_first=True)
        self.norm_ff = nn.LayerNorm(hidden_dim)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

    def forward(
        self, q: torch.Tensor, kv: torch.Tensor, kv_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        # MultiheadAttention: key_padding_mask True means "ignore"
        kp_mask = ~kv_mask if kv_mask is not None else None
        attn_out, _ = self.attn(
            self.norm_q(q), self.norm_kv(kv), self.norm_kv(kv),
            key_padding_mask=kp_mask,
            need_weights=False,
        )
        if kv_mask is not None:
            # A sample with no valid kv has an all-True key_padding_mask, so softmax over
            # all -inf yields NaN. Zero those NaNs and hard-zero the attn output for such
            # rows (has_kv=False) so a fully-masked sample contributes nothing.
            has_kv = kv_mask.any(dim=1, keepdim=True).unsqueeze(-1)  # (B, 1, 1)
            attn_out = torch.nan_to_num(attn_out) * has_kv.to(attn_out.dtype)
        x = q + attn_out
        x = x + self.ff(self.norm_ff(x))
        return x

    def forward_query_cond(
        self,
        residual_q: torch.Tensor,
        attn_q: torch.Tensor,
        kv: torch.Tensor,
        kv_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Arch-C variant of ``forward`` (tactile-KV predictor): the conditioned query ``attn_q``
        drives the attention logits, but the residual stream walks the PLAIN ``residual_q``:

            x = residual_q + MHA(LN(attn_q), LN(kv), LN(kv));  x = x + FFN(LN(x))

        so whatever conditioned ``attn_q`` (e.g. the pooled-VL adapter) shapes WHERE the
        queries look in kv but never adds content to the output. Reuses this layer's existing
        parameters — no new state_dict keys. ``kv_mask`` semantics match ``forward``.
        """
        kp_mask = ~kv_mask if kv_mask is not None else None
        attn_out, _ = self.attn(
            self.norm_q(attn_q), self.norm_kv(kv), self.norm_kv(kv),
            key_padding_mask=kp_mask,
            need_weights=False,
        )
        if kv_mask is not None:
            # Same fully-masked-row NaN sanitization as ``forward``.
            has_kv = kv_mask.any(dim=1, keepdim=True).unsqueeze(-1)  # (B, 1, 1)
            attn_out = torch.nan_to_num(attn_out) * has_kv.to(attn_out.dtype)
        x = residual_q + attn_out
        x = x + self.ff(self.norm_ff(x))
        return x



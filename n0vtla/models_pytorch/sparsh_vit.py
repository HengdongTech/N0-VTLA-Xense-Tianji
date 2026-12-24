"""Standalone PyTorch ViT-B/16 implementation matching Sparsh-Xense checkpoints.

Zero external dependencies beyond ``torch`` and ``safetensors`` (no ``xformers``,
``einops``, or ``tactile_ssl`` required at runtime). Parameter names and buffer shapes
match ``best_teacher_backbone.safetensors`` / ``best_student_backbone.safetensors``
exported from ``tactile_ssl.model.vit_base`` (174 tensors for ViT-B/16, in_chans=6,
img_size=(320, 240), num_register_tokens=1, sinusoidal pos_embed).
"""
from __future__ import annotations

import math
from functools import partial
from typing import Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def create_ndgrid(
    resolution: Sequence[int],
    device: torch.device | None = None,
    normalized_coords: bool = False,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Create flattened n-D coordinate grid matching ``tactile_ssl.utils.create_ndgrid``."""
    axes = []
    if normalized_coords:
        for res in resolution:
            axes.append(torch.linspace(-1, 1, res + 1, dtype=dtype, device=device)[:-1])
    else:
        for res in resolution:
            axes.append(torch.arange(0, res, dtype=dtype, device=device))
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    if len(resolution) in (2, 3):
        grid = grid.reshape(-1, grid.shape[-1])
    return grid


class PatchEmbed(nn.Module):
    """2D image to patch embedding: ``(B, C, H, W) -> (B, N, D)``."""

    def __init__(
        self,
        img_size: tuple[int, int] = (320, 240),
        patch_size: int = 16,
        in_chans: int = 6,
        embed_dim: int = 768,
    ) -> None:
        super().__init__()
        self.img_size = tuple(img_size)
        self.patch_size = (patch_size, patch_size)
        self.patches_resolution = (
            self.img_size[0] // self.patch_size[0],
            self.img_size[1] // self.patch_size[1],
        )
        self.num_patches = int(self.patches_resolution[0] * self.patches_resolution[1])
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.norm = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2], x.shape[-1]
        ph, pw = self.patch_size
        if h % ph != 0 or w % pw != 0:
            raise ValueError(f"Input shape {(h, w)} must be divisible by patch_size {self.patch_size}")
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return self.norm(x)


class SinusoidalEmbed(nn.Module):
    """2D sinusoidal positional embedding matching ``tactile_ssl`` buffer layout."""

    def __init__(
        self,
        size: Sequence[int] = (320, 240),
        stride: Sequence[int] = (16, 16),
        embed_dim: int = 768,
    ) -> None:
        super().__init__()
        size_t = tuple(size)
        stride_t = tuple(stride)
        if len(size_t) != len(stride_t):
            raise ValueError(f"size {size_t} and stride {stride_t} length mismatch")
        self.patches_resolution = [s // st for s, st in zip(size_t, stride_t)]
        self.embed_dim = embed_dim
        self.num_bands = math.ceil(embed_dim / (2 * len(size_t)))
        resolution = 10000
        frequency_bands = torch.stack(
            [
                torch.linspace(0, 1.0, steps=self.num_bands + 1)[:-1]
                for _ in range(len(size_t))
            ],
            dim=0,
        )
        frequency_bands = resolution ** (-frequency_bands)
        self.register_buffer("frequency_bands", frequency_bands)
        self.register_buffer("cached_encoding", None, persistent=False)

    def forward(self, device: torch.device, normalized_coords: bool = False) -> torch.Tensor:
        if self.cached_encoding is not None:
            if self.cached_encoding.device == device:
                return self.cached_encoding
            return self.cached_encoding.to(device, non_blocking=True)
        grid = create_ndgrid(
            self.patches_resolution, device=device, normalized_coords=normalized_coords
        )
        if grid.dim() < 2:
            grid = grid[..., None]
        freq_bands_buf = self.get_buffer("frequency_bands").to(device=device, dtype=grid.dtype)
        features = grid[..., None] * freq_bands_buf
        encoded_pos = torch.cat([torch.sin(features), torch.cos(features)], dim=-1)
        encoded_pos = encoded_pos.flatten(-2, -1)
        self.cached_encoding = encoded_pos[..., : self.embed_dim]
        return self.cached_encoding


class LayerScale(nn.Module):
    def __init__(self, dim: int, init_values: float = 1e-5) -> None:
        super().__init__()
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        act_layer: type[nn.Module] = nn.GELU,
        drop: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.act(self.fc1(x)))
        return self.drop(self.fc2(x))


class Attention(nn.Module):
    """Multi-head self-attention backed by PyTorch SDPA (matches upstream scaled attn)."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 12,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop_p = attn_drop
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        drop_p = self.attn_drop_p if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p)
        out = out.transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(out))


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        init_values: float | None = 1e-5,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim=dim, num_heads=num_heads, qkv_bias=qkv_bias, proj_bias=proj_bias)
        self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), bias=ffn_bias)
        self.ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class SparshVisionTransformer(nn.Module):
    """Sparsh-Xense ViT-B/16 backbone compatible with ``best_teacher_backbone.safetensors``."""

    def __init__(
        self,
        img_size: tuple[int, int] = (320, 240),
        patch_size: int = 16,
        in_chans: int = 6,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        init_values: float = 1e-5,
        pos_embed_fn: Literal["sinusoidal", "learned"] = "sinusoidal",
        num_register_tokens: int = 1,
    ) -> None:
        super().__init__()
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.img_size = tuple(img_size)
        self.in_chans = in_chans
        self.patch_size = patch_size
        self.embed_dim = self.num_features = embed_dim
        self.num_heads = num_heads
        self.n_blocks = depth
        self.num_register_tokens = num_register_tokens
        self.pos_embed_fn = pos_embed_fn

        self.patch_embed = PatchEmbed(
            img_size=self.img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim
        )
        self.register_tokens = (
            nn.Parameter(torch.zeros(1, num_register_tokens, embed_dim))
            if num_register_tokens > 0
            else None
        )
        if pos_embed_fn == "sinusoidal":
            self.pos_embed = SinusoidalEmbed(
                list(self.img_size), [patch_size, patch_size], embed_dim=embed_dim
            )
        elif pos_embed_fn == "learned":
            self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches, embed_dim))
        else:
            raise ValueError(f"Unsupported pos_embed_fn={pos_embed_fn!r}")

        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    proj_bias=proj_bias,
                    ffn_bias=ffn_bias,
                    init_values=init_values,
                    norm_layer=norm_layer,
                )
                for _ in range(depth)
            ]
        )
        self.norm = norm_layer(embed_dim)
        self.head = nn.Identity()

    def _get_pos_embed(self, x: torch.Tensor) -> torch.Tensor:
        if self.pos_embed_fn == "sinusoidal":
            pos = self.pos_embed(x.device).to(dtype=x.dtype).unsqueeze(0)
        else:
            pos = self.pos_embed.to(dtype=x.dtype)
        h, w = x.shape[-2], x.shape[-1]
        if (h, w) == self.img_size:
            return pos
        gh, gw = self.img_size[0] // self.patch_size, self.img_size[1] // self.patch_size
        nh, nw = h // self.patch_size, w // self.patch_size
        pos_2d = pos.reshape(1, gh, gw, self.embed_dim).permute(0, 3, 1, 2).float()
        pos_2d = F.interpolate(pos_2d, size=(nh, nw), mode="bicubic", align_corners=False)
        return pos_2d.permute(0, 2, 3, 1).reshape(1, nh * nw, self.embed_dim).to(x.dtype)

    def prepare_tokens(self, x: torch.Tensor) -> torch.Tensor:
        pos = self._get_pos_embed(x)
        tokens = self.patch_embed(x) + pos
        if self.register_tokens is not None:
            reg = self.register_tokens.to(dtype=tokens.dtype).expand(tokens.shape[0], -1, -1)
            tokens = torch.cat((reg, tokens), dim=1)
        return tokens

    def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        tokens = self.prepare_tokens(x)
        for blk in self.blocks:
            tokens = blk(tokens)
        x_norm = self.norm(tokens)
        n_reg = self.num_register_tokens
        return {
            "x_norm_regtokens": x_norm[:, :n_reg],
            "x_norm_patchtokens": x_norm[:, n_reg:],
            "x_prenorm": tokens,
        }

    def forward_intermediate_layers(
        self,
        x: torch.Tensor,
        layers_1based: tuple[int, ...] = (8, 10, 12),
    ) -> dict[int, dict[str, torch.Tensor]]:
        """Extract normalized register and patch tokens from requested 1-based block indices (1..depth)."""
        wanted = set(int(i) for i in layers_1based)
        invalid = [i for i in wanted if i < 1 or i > self.n_blocks]
        if invalid:
            raise ValueError(f"Invalid 1-based layer indices {invalid} for depth={self.n_blocks}")
        tokens = self.prepare_tokens(x)
        n_reg = self.num_register_tokens
        outputs: dict[int, dict[str, torch.Tensor]] = {}
        for idx, blk in enumerate(self.blocks, start=1):
            tokens = blk(tokens)
            if idx in wanted:
                x_norm = self.norm(tokens)
                outputs[idx] = {
                    "x_norm_regtokens": x_norm[:, :n_reg],
                    "x_norm_patchtokens": x_norm[:, n_reg:],
                }
        return outputs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)
        if self.num_register_tokens > 0:
            return feats["x_norm_regtokens"][:, 0]
        return feats["x_norm_patchtokens"].mean(dim=1)


def build_sparsh_vit_base(
    ckpt_path: str | None = None,
    strict: bool = True,
    *,
    allow_random_backbone: bool = False,
    expected_sha256: str | None = None,
) -> SparshVisionTransformer:
    """Construct ViT-B/16 Sparsh backbone and load ``.safetensors`` weights.

    Fails closed when ``ckpt_path`` is missing unless ``allow_random_backbone=True``
    is explicitly passed for synthetic unit tests.
    """
    from pathlib import Path

    from n0vtla.models_pytorch.sparsh_preprocess import compute_file_sha256

    if not ckpt_path:
        if not allow_random_backbone:
            raise ValueError(
                "build_sparsh_vit_base requires a valid ckpt_path (Teacher/Official Sparsh .safetensors); "
                "refusing to silently instantiate a frozen random backbone."
            )
    else:
        ckpt_file = Path(ckpt_path)
        if not ckpt_file.is_file():
            raise FileNotFoundError(f"Sparsh backbone checkpoint not found: {ckpt_file}")

    model = SparshVisionTransformer(
        img_size=(320, 240),
        patch_size=16,
        in_chans=6,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=True,
        proj_bias=True,
        ffn_bias=True,
        init_values=1e-5,
        pos_embed_fn="sinusoidal",
        num_register_tokens=1,
    )
    if ckpt_path:
        from safetensors.torch import load_file

        actual_sha = compute_file_sha256(ckpt_path)
        if expected_sha256 is not None and actual_sha != expected_sha256:
            raise ValueError(
                f"Sparsh backbone SHA256 mismatch for {ckpt_path}: "
                f"expected {expected_sha256}, got {actual_sha}"
            )
        state = load_file(ckpt_path, device="cpu")
        if not strict:
            model.load_state_dict(state, strict=False)
        else:
            model.load_state_dict(state, strict=True)
        model._sparsh_ckpt_path = str(ckpt_path)  # type: ignore[attr-defined]
        model._sparsh_ckpt_sha256 = actual_sha  # type: ignore[attr-defined]
    else:
        model._sparsh_ckpt_path = None  # type: ignore[attr-defined]
        model._sparsh_ckpt_sha256 = None  # type: ignore[attr-defined]
    return model

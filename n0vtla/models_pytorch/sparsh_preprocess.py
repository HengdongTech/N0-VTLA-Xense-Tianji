"""Explicit Sparsh-DINO tactile preprocessing contract (pure PyTorch + NumPy/PIL).

Enforces the Sparsh-DINO v1 Teacher preprocessing pipeline without heuristics:
1. Explicit input encoding validation (no min/max batch guessing).
2. Explicit finite, dtype, channel-order, and shape checks (avoiding CUDA host sync by default).
3. Placeholder masking before validation/normalization so invalid views cannot affect valid ones.
4. Exact order: raw frames -> explicit unit float [0, 1] -> signed background diff (+0.5, clip [0, 1])
   -> rotate 90 deg CW if landscape (H < W) -> center crop to 4:3 -> bilinear resize to (320, 240)
   -> 6-channel concat([curr_bgdiff, prev_bgdiff]).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F

TactileInputEncoding = Literal[
    "uint8_rgb_0_255",
    "float_rgb_0_1",
    "openpi_rgb_minus1_1",
]
VALID_TACTILE_ENCODINGS: tuple[str, ...] = (
    "uint8_rgb_0_255",
    "float_rgb_0_1",
    "openpi_rgb_minus1_1",
)

TACTILE_TARGET_HW: tuple[int, int] = (320, 240)
NEUTRAL_BGDIFF_VALUE: float = 0.5


def compute_file_sha256(path: str | Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute hex SHA256 digest of a file without loading it all into memory."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def validate_encoding_name(encoding: str) -> TactileInputEncoding:
    if encoding not in VALID_TACTILE_ENCODINGS:
        raise ValueError(
            f"Unsupported tactile input encoding {encoding!r}; "
            f"expected one of {VALID_TACTILE_ENCODINGS}."
        )
    return encoding  # type: ignore[return-value]


def _normalize_valid_mask(
    valid_mask: torch.Tensor | None,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor | None:
    if valid_mask is None:
        return None
    mask = valid_mask.to(device=device, dtype=torch.bool)
    if mask.ndim != 1 or mask.shape[0] != batch_size:
        raise ValueError(f"valid_mask must have shape ({batch_size},), got {tuple(mask.shape)}")
    return mask


def _ensure_bchw_3ch(tensor: torch.Tensor, *, layout: Literal["bchw", "bhwc"] = "bchw") -> torch.Tensor:
    if tensor.ndim != 4:
        raise ValueError(f"Expected 4D tactile image tensor, got shape {tuple(tensor.shape)}")
    if layout == "bhwc":
        if tensor.shape[-1] != 3:
            raise ValueError(f"Expected 3 channels in BHWC tensor, got shape {tuple(tensor.shape)}")
        return tensor.permute(0, 3, 1, 2).contiguous()
    if tensor.shape[1] != 3:
        raise ValueError(f"Expected 3 channels in BCHW tensor, got shape {tuple(tensor.shape)}")
    return tensor


def convert_tactile_to_unit_float(
    tensor: torch.Tensor,
    *,
    encoding: TactileInputEncoding,
    layout: Literal["bchw", "bhwc"] = "bchw",
    valid_mask: torch.Tensor | None = None,
    strict_validation: bool | None = None,
    clamp_eps: float = 1e-3,
) -> torch.Tensor:
    """Convert raw tactile tensor to float32 [0, 1] BCHW according to an explicit encoding.

    Notes on host sync:
    When ``strict_validation`` is ``None``, full range and finiteness reductions run on CPU
    and are skipped on CUDA to avoid blocking GPU execution every step. Callers can pass
    ``strict_validation=True`` in tests or fail-fast diagnostics.
    """
    validate_encoding_name(encoding)
    x = _ensure_bchw_3ch(tensor, layout=layout)
    mask = _normalize_valid_mask(valid_mask, x.shape[0], x.device)

    run_sync_checks = (x.device.type == "cpu") if strict_validation is None else bool(strict_validation)

    if encoding == "uint8_rgb_0_255":
        if x.dtype != torch.uint8:
            raise ValueError(
                f"encoding='uint8_rgb_0_255' requires torch.uint8 tensor, got dtype={x.dtype}."
            )
        out = x.to(dtype=torch.float32) / 255.0
    elif encoding == "float_rgb_0_1":
        if not torch.is_floating_point(x):
            raise ValueError(
                f"encoding='float_rgb_0_1' requires a floating-point tensor, got dtype={x.dtype}."
            )
        out = x.to(dtype=torch.float32)
        if run_sync_checks:
            vals = out if mask is None else out[mask]
            if vals.numel() > 0:
                if not bool(torch.isfinite(vals).all()):
                    raise ValueError("Non-finite values (NaN/Inf) found in float_rgb_0_1 tactile input.")
                vmin = float(vals.min())
                vmax = float(vals.max())
                if vmin < -clamp_eps or vmax > 1.0 + clamp_eps:
                    raise ValueError(
                        f"float_rgb_0_1 input out of [0, 1] range: min={vmin:.6g}, max={vmax:.6g}."
                    )
        out = out.clamp(0.0, 1.0)
    else:  # openpi_rgb_minus1_1
        if not torch.is_floating_point(x):
            raise ValueError(
                f"encoding='openpi_rgb_minus1_1' requires a floating-point tensor, got dtype={x.dtype}."
            )
        x_f = x.to(dtype=torch.float32)
        if run_sync_checks:
            vals = x_f if mask is None else x_f[mask]
            if vals.numel() > 0:
                if not bool(torch.isfinite(vals).all()):
                    raise ValueError("Non-finite values (NaN/Inf) found in openpi_rgb_minus1_1 tactile input.")
                vmin = float(vals.min())
                vmax = float(vals.max())
                if vmin < -1.0 - clamp_eps or vmax > 1.0 + clamp_eps:
                    raise ValueError(
                        f"openpi_rgb_minus1_1 input out of [-1, 1] range: min={vmin:.6g}, max={vmax:.6g}."
                    )
        out = (x_f * 0.5 + 0.5).clamp(0.0, 1.0)

    if mask is not None:
        # Zero out invalid samples cleanly so placeholder content cannot propagate.
        out = torch.where(mask[:, None, None, None], out, torch.zeros((), dtype=out.dtype, device=out.device))
    return out


def compute_bgdiff(curr_01: torch.Tensor, bg_01: torch.Tensor) -> torch.Tensor:
    """Compute signed background difference in Sparsh Teacher convention: clip((curr - bg) + 0.5, 0, 1)."""
    if curr_01.shape != bg_01.shape:
        raise ValueError(
            f"curr and bg shape mismatch in compute_bgdiff: {tuple(curr_01.shape)} vs {tuple(bg_01.shape)}"
        )
    return torch.clamp((curr_01.float() - bg_01.float()) + 0.5, 0.0, 1.0)


def check_sparsh_input_geometry(
    height: int,
    width: int,
    *,
    allow_square_letterbox: bool = False,
) -> None:
    """Reject likely letterboxed 224x224 inputs unless explicitly opted in for legacy tests."""
    if not allow_square_letterbox and height == 224 and width == 224:
        raise ValueError(
            "Received 224x224 tactile image for Sparsh preprocessing. "
            "224x224 letterboxed square tensors lose aspect/resolution and are disallowed in production; "
            "pass raw tactile resolution (e.g. 480x640 / 400x700) or 320x240 directly."
        )


def preprocess_official_43_torch(
    img_bchw: torch.Tensor,
    *,
    target_hw: tuple[int, int] = TACTILE_TARGET_HW,
    antialias: bool = False,
    allow_square_letterbox: bool = False,
) -> torch.Tensor:
    """Rotate 90 deg CW if landscape (H < W), center-crop to target aspect ratio, bilinear resize to (H, W).

    Args:
        img_bchw: Float tensor of shape ``(B, C, H, W)``.
        target_hw: Target ``(height, width)``, defaults to ``(320, 240)``.
        antialias: Passed to ``F.interpolate(..., mode='bilinear', align_corners=False)``.
    """
    if img_bchw.ndim != 4:
        raise ValueError(f"Expected 4D BCHW tensor, got shape {tuple(img_bchw.shape)}")
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    h, w = int(img_bchw.shape[-2]), int(img_bchw.shape[-1])
    check_sparsh_input_geometry(h, w, allow_square_letterbox=allow_square_letterbox)

    x = img_bchw.to(dtype=torch.float32)
    if h < w:
        # Rotate 90 degrees clockwise in (H, W) plane: equivalent to np.rot90(..., k=-1).
        x = torch.rot90(x, k=-1, dims=(-2, -1)).contiguous()
        h, w = int(x.shape[-2]), int(x.shape[-1])

    target_ratio = float(target_h) / float(target_w)
    cur_ratio = float(h) / float(w)
    if abs(cur_ratio - target_ratio) > 1e-3:
        if cur_ratio > target_ratio:
            h2 = max(1, int(round(w * target_ratio)))
            y0 = max(0, (h - h2) // 2)
            x = x[..., y0 : y0 + h2, :]
        else:
            w2 = max(1, int(round(h / target_ratio)))
            x0 = max(0, (w - w2) // 2)
            x = x[..., :, x0 : x0 + w2]

    if int(x.shape[-2]) != target_h or int(x.shape[-1]) != target_w:
        x = F.interpolate(
            x,
            size=(target_h, target_w),
            mode="bilinear",
            align_corners=False,
            antialias=antialias,
        )
    return x


def build_sparsh_pair(
    curr: torch.Tensor,
    prev: torch.Tensor | None,
    bg: torch.Tensor,
    *,
    encoding: TactileInputEncoding,
    prev_encoding: TactileInputEncoding | None = None,
    bg_encoding: TactileInputEncoding | None = None,
    layout: Literal["bchw", "bhwc"] = "bchw",
    curr_valid: torch.Tensor | None = None,
    prev_valid: torch.Tensor | None = None,
    bg_valid: torch.Tensor | None = None,
    allow_missing_prev_fallback: bool = True,
    target_hw: tuple[int, int] = TACTILE_TARGET_HW,
    antialias: bool = False,
    strict_validation: bool | None = None,
    allow_square_letterbox: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """Build Sparsh Teacher 6-channel input ``[curr_bgdiff, prev_bgdiff]`` with explicit encoding & masks.

    Exact processing order:
    1. Validate explicit input encodings and convert valid rows to float32 ``[0, 1]``.
    2. Compute signed background difference ``clip((curr - bg) + 0.5, 0, 1)`` BEFORE geometric crop/resize.
    3. Rotate 90 deg CW (if landscape), center-crop 4:3, bilinear resize to ``target_hw=(320, 240)``.
    4. Resolve ``prev`` per-sample using ``prev_valid``; if ``prev`` is missing or invalid on a valid view:
       - when ``allow_missing_prev_fallback=True``, copy ``curr_bgdiff`` and record fallback count;
       - when ``allow_missing_prev_fallback=False``, raise ``ValueError``.
    5. For rows where ``view_valid = curr_valid & bg_valid`` is False, fill output with neutral ``0.5``.

    Returns:
        ``(pair_6ch, view_valid_mask, stats)`` where ``pair_6ch`` has shape ``(B, 6, target_h, target_w)``.
    """
    curr_bchw = _ensure_bchw_3ch(curr, layout=layout)
    bg_bchw = _ensure_bchw_3ch(bg, layout=layout)
    if curr_bchw.shape != bg_bchw.shape:
        raise ValueError(
            f"curr and bg shape mismatch: {tuple(curr_bchw.shape)} vs {tuple(bg_bchw.shape)}"
        )

    batch_size = curr_bchw.shape[0]
    device = curr_bchw.device
    c_mask = (
        torch.ones((batch_size,), dtype=torch.bool, device=device)
        if curr_valid is None
        else _normalize_valid_mask(curr_valid, batch_size, device)
    )
    b_mask = (
        torch.ones((batch_size,), dtype=torch.bool, device=device)
        if bg_valid is None
        else _normalize_valid_mask(bg_valid, batch_size, device)
    )
    assert c_mask is not None and b_mask is not None
    view_valid = c_mask & b_mask

    curr_01 = convert_tactile_to_unit_float(
        curr_bchw,
        encoding=encoding,
        layout="bchw",
        valid_mask=view_valid,
        strict_validation=strict_validation,
    )
    bg_01 = convert_tactile_to_unit_float(
        bg_bchw,
        encoding=bg_encoding or encoding,
        layout="bchw",
        valid_mask=view_valid,
        strict_validation=strict_validation,
    )

    curr_diff_raw = compute_bgdiff(curr_01, bg_01)
    curr_diff = preprocess_official_43_torch(
        curr_diff_raw,
        target_hw=target_hw,
        antialias=antialias,
        allow_square_letterbox=allow_square_letterbox,
    )

    stats = {
        "batch_size": batch_size,
        "valid_views": 0,
        "prev_fallback_count": 0,
    }
    stats["valid_views"] = int(view_valid.sum().item())

    if prev is None:
        if not allow_missing_prev_fallback and stats["valid_views"]:
            raise ValueError(
                "Missing prev tactile frame while allow_missing_prev_fallback=False."
            )
        prev_diff = curr_diff.clone()
        stats["prev_fallback_count"] = stats["valid_views"]
    else:
        prev_bchw = _ensure_bchw_3ch(prev, layout=layout)
        if prev_bchw.shape != curr_bchw.shape:
            raise ValueError(
                f"prev and curr shape mismatch: {tuple(prev_bchw.shape)} vs {tuple(curr_bchw.shape)}"
            )
        p_mask = (
            view_valid
            if prev_valid is None
            else (_normalize_valid_mask(prev_valid, batch_size, device) & view_valid)
        )
        assert p_mask is not None
        prev_01 = convert_tactile_to_unit_float(
            prev_bchw,
            encoding=prev_encoding or encoding,
            layout="bchw",
            valid_mask=p_mask,
            strict_validation=strict_validation,
        )
        prev_diff_raw = compute_bgdiff(prev_01, bg_01)
        prev_diff = preprocess_official_43_torch(
            prev_diff_raw,
            target_hw=target_hw,
            antialias=antialias,
            allow_square_letterbox=allow_square_letterbox,
        )
        need_fallback = view_valid & (~p_mask)
        if not allow_missing_prev_fallback:
            if need_fallback.any():
                raise ValueError(
                    "Invalid prev tactile frame on a valid view while allow_missing_prev_fallback=False."
                )
        else:
            prev_diff = torch.where(need_fallback[:, None, None, None], curr_diff, prev_diff)
            stats["prev_fallback_count"] = int(need_fallback.sum().item())

    pair_6ch = torch.cat([curr_diff, prev_diff], dim=1)
    # Neutral fill (0.5) on invalid samples prevents uninitialized / poisoned placeholders.
    neutral = torch.full((), NEUTRAL_BGDIFF_VALUE, dtype=pair_6ch.dtype, device=device)
    pair_6ch = torch.where(view_valid[:, None, None, None], pair_6ch, neutral)
    return pair_6ch, view_valid, stats


def build_sparsh_pair_numpy(
    curr: np.ndarray,
    prev: np.ndarray | None,
    bg: np.ndarray,
    *,
    encoding: TactileInputEncoding = "uint8_rgb_0_255",
    target_hw: tuple[int, int] = TACTILE_TARGET_HW,
    allow_missing_prev_fallback: bool = True,
) -> np.ndarray:
    """Data-transform helper: raw HWC (or BHWC) numpy arrays -> [..., H, W, 6] float32 [0, 1].

    Computes bgdiff BEFORE geometric rotate/crop/resize, matching ``build_sparsh_pair``.
    """
    curr_arr = np.asarray(curr)
    bg_arr = np.asarray(bg)
    squeezed = False
    if curr_arr.ndim == 3:
        curr_arr = curr_arr[None, ...]
        bg_arr = bg_arr[None, ...]
        squeezed = True
    prev_t: torch.Tensor | None = None
    if prev is not None:
        prev_arr = np.asarray(prev)
        if prev_arr.ndim == 3:
            prev_arr = prev_arr[None, ...]
        prev_t = torch.from_numpy(np.ascontiguousarray(prev_arr))

    pair_t, _mask, _stats = build_sparsh_pair(
        torch.from_numpy(np.ascontiguousarray(curr_arr)),
        prev_t,
        torch.from_numpy(np.ascontiguousarray(bg_arr)),
        encoding=encoding,
        layout="bhwc",
        allow_missing_prev_fallback=allow_missing_prev_fallback,
        target_hw=target_hw,
        strict_validation=True,
    )
    out = pair_t.permute(0, 2, 3, 1).cpu().numpy()
    return out[0] if squeezed else out

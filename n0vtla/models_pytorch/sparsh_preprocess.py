"""UMI Sparsh input: Teacher uint8 difference and OpenCV interpolation, full 7:4 field of view."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from n0vtla_client import image_tools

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

TACTILE_TARGET_HW = image_tools.SPARSH_TARGET_HW
NEUTRAL_BGDIFF_VALUE = image_tools.SPARSH_NEUTRAL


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


def _rgb_bytes(
    frames: torch.Tensor,
    encoding: TactileInputEncoding,
    valid: torch.Tensor,
    strict_validation: bool | None,
) -> np.ndarray:
    """Undo explicit pixel encoding, preserving exact camera bytes on the common uint8 path."""
    if encoding != "uint8_rgb_0_255" or frames.dtype != torch.uint8:
        unit = convert_tactile_to_unit_float(
            frames, encoding=encoding, valid_mask=valid, strict_validation=strict_validation
        )
        frames = (unit * 255).round().to(torch.uint8)
    return frames.permute(0, 2, 3, 1).cpu().numpy()


def _full_frame_diff(frames: np.ndarray, baseline: np.ndarray, valid: torch.Tensor) -> torch.Tensor:
    """Return BCHW float32 on the caller's device. OpenCV must see uint8 before resizing."""
    neutral = image_tools.SPARSH_NEUTRAL_BYTE
    out = np.full((len(frames), *TACTILE_TARGET_HW, 3), neutral, dtype=np.uint8)
    for i in np.flatnonzero(valid.cpu().numpy()):
        # Exact for integer RGB: uint8(clip((frame - bg) / 255 + 0.5, 0, 1) * 255).
        diff = frames[i].astype(np.int32) - baseline[i]
        diff = np.clip(diff + neutral, 0, 255).astype(np.uint8)
        out[i] = image_tools.resize_tactile_full_frame(diff)
    result = torch.from_numpy(out).permute(0, 3, 1, 2)
    return result.to(device=valid.device, dtype=torch.float32).div_(255.0)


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
    strict_validation: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """Build Sparsh Teacher 6-channel input ``[curr_bgdiff, prev_bgdiff]`` with explicit encoding & masks.

    Restore camera bytes, subtract the baseline and quantize at native resolution.
    Rotate landscape images clockwise and resize the entire field with OpenCV INTER_LINEAR.
    Invalid views are neutral (127/255) and masked. Missing history is copied only if enabled.
    """
    if target_hw != TACTILE_TARGET_HW:
        raise ValueError(f"Expected Sparsh target_hw={TACTILE_TARGET_HW}, got {target_hw}")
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

    curr_u8 = _rgb_bytes(curr_bchw, encoding, view_valid, strict_validation)
    bg_u8 = _rgb_bytes(bg_bchw, bg_encoding or encoding, view_valid, strict_validation)
    curr_diff = _full_frame_diff(curr_u8, bg_u8, view_valid)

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
        prev_u8 = _rgb_bytes(prev_bchw, prev_encoding or encoding, p_mask, strict_validation)
        prev_diff = _full_frame_diff(prev_u8, bg_u8, p_mask)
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

    Computes bgdiff BEFORE full-frame rotation and resize, matching ``build_sparsh_pair``.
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

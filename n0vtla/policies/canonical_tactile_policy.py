"""CanonicalTactileInputs: map a canonical LeRobot sample -> N0VTLAPolicy model input.

Adapted from ``CanonicalVTLAInputs`` for canonical tactile-predictor pretraining. The differences
below preserve the expected tactile input semantics without affecting the tactile-disabled path:

  1. SHORT tactile keys (``cs.short_name``): the model's ``tactile_image_keys`` are SHORT, and
     ``N0VTLAPolicy._tactile_keys`` returns only configured keys present in the image dict. Emitting
     FULL canonical names would make ``_tactile_keys`` return [] → g=None (no tactile in z) AND the
     unpopped full-name tactile would leak into SigLIP as bogus RGB. So we emit SHORT keys.
  2. No center crop or de-letterboxing. Tactile frames retain their source geometry. We do not
     strip constant borders here,
     because (a) the tactile signal is a *diff* and a constant border cancels
     (both frames share it) → a retained border does NOT poison the predictor, and (b) train/serve stay
     consistent only if both skip de-bordering. So tactile frames pass through ``_parse_image``
     untouched and ``model_transforms``' ``resize_with_pad`` does the final 224 sizing. (An earlier
     draft center-cropped to a square — WRONG for 480x640: it cropped left/right CONTENT and kept
     the top/bottom border. Removed.)
  3. uniform placeholder emission: EVERY one of the 4 canonical tactile views gets
     ``<short>`` / ``<short>.baseline`` / ``<short>.future`` (placeholder + mask False when a
     platform lacks the sensor), so mixed-embodiment batches collate (jax.tree.map needs identical
     keys). NB: a placeholder tactile carries ``image_mask=False``; the model side must treat
     tactile validity by MASK, not key-presence (see N0VTLAPolicy _build_g mask handling) so a
     no-tactile sample is not mistaken for a real one.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from n0vtla import transforms
from n0vtla.policies import canonical_schema as cs
from n0vtla.policies.flexiv_policy import _parse_image

_BASE_RGB = "base_0_rgb"
_LEFT_RGB = "left_wrist_0_rgb"
_RIGHT_RGB = "right_wrist_0_rgb"


@dataclasses.dataclass(frozen=True)
class CanonicalTactileInputs(transforms.DataTransformFn):
    """Canonical → model input for the tactile action-predictor path.

    ``latent_tactile``: each tactile column arrives as a delta_timestamps
    stack ``(T, H, W, C)`` = ``[baseline, current, prev?, future?]`` with prev selected by has_prev.
    ``flip_wrist_180`` rotates the (real) wrist RGB 180° for UMI entries to match the arm-cam
    convention; tactile is orientation-invariant (a contact diff) so it is NOT flipped.
    Tactile frames are passed through untouched (no de-letterbox) — see module docstring diff #2.
    """

    latent_tactile: bool = True
    flip_wrist_180: bool = False
    # Per-sample variant of flip_wrist_180 for the mixed canonical corpus: flip wrist RGB only
    # for UMI entries (task_key ends with "_UMI"), leaving arm-platform samples untouched.
    # 1.0 applied this per-group (flip_wrist=group_id.startswith("umi")); the all-or-nothing
    # flip_wrist_180 cannot express that in a ConcatDataset, which is why 2.0 shipped with the
    # flip silently off — UMI wrist views trained upside-down relative to the arm convention.
    flip_wrist_umi: bool = False
    has_prev: bool = False
    BASELINE_SUFFIX: str = ".baseline"
    PREV_SUFFIX: str = ".prev"
    FUTURE_SUFFIX: str = ".future"

    def __call__(self, data: dict) -> dict:
        # placeholder shape source = first present canonical image. Native shape is fine: every
        # image (real or placeholder) is resize_with_pad'd to 224 by model_transforms before collate,
        # so a placeholder's shape need not match the real tactile's — only the mask matters.
        first = None
        for k in cs.IMAGE_KEYS:
            if k in data:
                # A tactile-only sample may start with a [T,C,H,W] or [T,H,W,C] stack.
                source = np.asarray(data[k])
                first = _parse_image(source[0] if k in cs.TACTILE_KEYS and source.ndim == 4 else source)
                break
        if first is None:
            raise ValueError("CanonicalTactileInputs: no canonical image key present in sample")
        rgb_placeholder = np.zeros_like(first)
        tac_placeholder = rgb_placeholder  # no center-crop (diff #2)

        images: dict[str, np.ndarray] = {}
        image_masks: dict[str, np.bool_] = {}

        # --- 3 RGB slots (fill from canonical views; missing -> placeholder + mask False) ---
        def _put_rgb(out_key: str, src_keys: tuple[str, ...]) -> None:
            for sk in src_keys:
                if sk in data:
                    images[out_key] = _parse_image(data[sk])
                    image_masks[out_key] = np.True_
                    return
            images[out_key] = rgb_placeholder
            image_masks[out_key] = np.False_

        _put_rgb(_BASE_RGB, ("observation.image.third_view",))
        _put_rgb(_LEFT_RGB, ("observation.image.left_wrist_view",))
        _put_rgb(_RIGHT_RGB, ("observation.image.right_wrist_view", "observation.image.second_third_view"))

        flip = self.flip_wrist_180
        if not flip and self.flip_wrist_umi:
            flip = str(data.get("task_key", "")).lower().endswith("_umi")
        if flip:
            for k in (_LEFT_RGB, _RIGHT_RGB):
                if bool(image_masks.get(k, np.False_)):
                    images[k] = np.ascontiguousarray(images[k][::-1, ::-1])

        # --- 4 tactile views: SHORT keys, strict baseline/prev/future validity masks ---
        for full_key in sorted(cs.TACTILE_KEYS):
            short = cs.short_name(full_key)
            bk, pk, fk = short + self.BASELINE_SUFFIX, short + self.PREV_SUFFIX, short + self.FUTURE_SUFFIX
            arr = np.asarray(data[full_key]) if full_key in data else None
            if self.has_prev and arr is not None and np.issubdtype(arr.dtype, np.floating):
                if not np.isfinite(arr).all() or arr.min() < 0 or arr.max() > 1:
                    raise ValueError(f"{full_key} expects raw float pixels in [0, 1] or uint8")
            pad_raw = data.get(full_key + "_is_pad")
            pad = np.asarray(pad_raw, dtype=bool).reshape(-1) if pad_raw is not None else None
            explicit_valid = bool(data.get(full_key + "_valid", True))
            explicit_bg_valid = bool(data.get(full_key + "_baseline_valid", True))

            if arr is not None and arr.ndim == 4 and arr.shape[0] >= 2 and explicit_valid:
                curr_pad = bool(pad[1]) if (pad is not None and pad.size > 1) else False
                curr_valid = not curr_pad
                # Note: pad[0] is expected True when baseline is fetched via -BIG clamp to frame 0;
                # baseline invalidation uses explicit_bg_valid (or single-frame missing baseline below).
                bg_valid = explicit_bg_valid

                images[short] = _parse_image(arr[1]) if curr_valid else tac_placeholder
                image_masks[short] = np.bool_(curr_valid)
                images[bk] = _parse_image(arr[0]) if bg_valid else tac_placeholder
                image_masks[bk] = np.bool_(bg_valid)

                if self.has_prev:
                    if arr.shape[0] >= 3 and curr_valid:
                        # prev clamp at episode start (clamped to frame 0) is expected Teacher behavior
                        # when pad[2] is True at episode start; any explicit drop flag invalidates prev_mask.
                        prev_drop = bool(data.get(full_key + "_prev_dropped", False))
                        images[pk] = _parse_image(arr[2]) if not prev_drop else tac_placeholder
                        image_masks[pk] = np.bool_(not prev_drop)
                    else:
                        images[pk] = tac_placeholder
                        image_masks[pk] = np.False_
                    if arr.shape[0] >= 4:
                        fut_clamped = bool(pad[3]) if (pad is not None and pad.size > 3) else False
                        images[fk] = _parse_image(arr[3])
                        image_masks[fk] = np.bool_(not fut_clamped)
                    else:
                        images[fk] = tac_placeholder
                        image_masks[fk] = np.False_
                elif arr.shape[0] >= 3:
                    fut_clamped = bool(pad[2]) if (pad is not None and pad.size > 2) else False
                    images[fk] = _parse_image(arr[2])
                    image_masks[fk] = np.bool_(not fut_clamped)
                else:  # no-future mode: placeholder keeps batch keys uniform
                    images[fk] = tac_placeholder
                    image_masks[fk] = np.False_
            elif arr is not None and arr.ndim == 3 and explicit_valid:  # single frame, NO baseline
                images[short] = _parse_image(arr)
                image_masks[short] = np.True_
                images[bk] = tac_placeholder
                image_masks[bk] = np.False_
                if self.has_prev:
                    images[pk] = tac_placeholder
                    image_masks[pk] = np.False_
                images[fk] = tac_placeholder
                image_masks[fk] = np.False_
            else:  # platform lacks this sensor or explicitly invalid -> placeholder (mask False)
                images[short] = tac_placeholder
                image_masks[short] = np.False_
                images[bk] = tac_placeholder
                image_masks[bk] = np.False_
                if self.has_prev:
                    images[pk] = tac_placeholder
                    image_masks[pk] = np.False_
                images[fk] = tac_placeholder
                image_masks[fk] = np.False_

        if "observation.state" not in data:
            raise ValueError(
                "CanonicalTactileInputs requires 'observation.state'; got keys " f"{sorted(data)}"
            )
        out = {
            "state": np.asarray(data["observation.state"], dtype=np.float32),
            "image": images,
            "image_mask": image_masks,
        }
        # Actions are the training target and are absent at inference time, where the
        # server is handed an observation only. Mirrors FlexivEEFInputs, which has always
        # treated them as optional.
        action = data.get("actions", data.get("action"))
        if action is not None:
            out["actions"] = np.asarray(action, dtype=np.float32)
        if "action_mask" in data:
            out["action_mask"] = np.asarray(data["action_mask"], dtype=bool)
        if self.has_prev and action is not None:
            if "action_mask" not in data or "action_is_pad" not in data:
                raise ValueError("Sparsh training requires action_mask and action_is_pad")
            actions = out["actions"]
            dims = out["action_mask"]
            pad = np.asarray(data["action_is_pad"], dtype=bool)
            if actions.ndim != 2 or dims.shape != actions.shape[1:] or pad.shape != actions.shape[:1]:
                raise ValueError(f"Incompatible actions {actions.shape}, action_mask {dims.shape}, action_is_pad {pad.shape}")
            valid = ~pad[:, None] & dims[None, :]
            if not valid.any():
                raise ValueError("Sparsh sample has no valid action targets")
            out["action_loss_mask"] = valid
        if "norm_group_id" in data:
            # Per-repo routing key injected by the data loader (repo_group_ids); consumed and
            # popped by GroupedNormalize after ChunkDeltaToCurrentState.
            out["norm_group_id"] = data["norm_group_id"]
        if "observation.state_mask" in data:
            out["state_mask"] = np.asarray(data["observation.state_mask"], dtype=bool)
        for field in (("prompt", "task") if self.has_prev else ("prompt",)):
            p = data.get(field)
            if p is None:
                continue
            if isinstance(p, np.ndarray) and p.ndim == 0:
                p = p.item()
            if isinstance(p, (bytes, bytearray)):
                p = p.decode("utf-8")
            if not isinstance(p, str):
                raise TypeError(f"{field} must contain task text")
            if p.strip() or not self.has_prev:
                out["prompt"] = p
                break
        return out


@dataclasses.dataclass(frozen=True)
class OptionalRepack(transforms.RepackTransform):
    """RepackTransform that DROPS keys absent from the sample.

    Mixed-embodiment canonical repos vary in which views exist (single-arm repos lack
    second_third_view / right_wrist_* tactile), and the loader already skips missing videos
    (_extract_referenced_video_keys filters referenced keys by availability). So the repack must
    tolerate the gap instead of KeyError'ing on ``flat_item[missing]``. Subclasses RepackTransform
    so ``_extract_referenced_video_keys`` (isinstance check) still discovers the referenced video
    keys. Assumes a FLAT ``{new: old}`` structure — canonical uses exactly that.
    """

    def __call__(self, data: dict) -> dict:
        flat_item = transforms.flatten_dict(data)
        return {new: flat_item[old] for new, old in self.structure.items() if old in flat_item}

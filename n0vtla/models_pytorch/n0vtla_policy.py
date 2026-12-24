"""N0VTLAPolicy: tactile action-predictor on the clean upstream PI0Pytorch base.

The predictor is trained end-to-end: z is shaped purely by the action-MSE gradient, with no
separate supervised objective. (The paper's supervised predictor-grounding stage, which
regresses z against a future-touch target, is not part of this post-training repository.)

This is a SEPARATE predictor path, NOT the upstream direct-injection tactile hooks that
already live on ``PI0Pytorch`` (``_encode_tactile`` / ``embed_prefix(tactile_vlm_tokens=)``
/ ``embed_suffix(tactile_expert_tokens=)``). Those stay untouched; the predictor config runs
with ``use_tactile=False`` so none of the direct-injection modules are even constructed.

Gating (HARD REQUIREMENT):
  ``N0VTLAConfig.tactile_predictor_enabled`` defaults to ``False``. When False:
    * ``__init__`` constructs NO extra submodules  -> state_dict identical to the base.
    * ``forward`` / ``sample_actions`` / ``_preprocess_observation`` delegate straight to
      ``super()`` -> byte-identical to the clean base (this is the CI gate).
  Only when True does the predictor path activate.

Predictor path (v0 — the unsupervised variant: no z* target and no separate predictor loss):

  Phase 1  clean prefix (RGB + language, NO tactile) forward through PaliGemma -> vl_ctx.
  Phase 2  g = concat_over_views DINOv2(tac_t - tac_0);   z = Predictor(vl_ctx, g)   [n_latent].
  Phase 3  action expert over [z ; state ; noisy_actions] -> action flow-matching MSE. By
           default a single joint forward re-encodes the prefix together with the suffix (the
           safe path; the prefix is forwarded TWICE per step). With ``use_prefix_cache=True``
           Phase 1 also emits the prefix K/V (use_cache=True) and Phase 3 forwards ONLY the
           suffix against it (mirrors base ``PI0Pytorch.sample_actions``/``denoise_step``),
           skipping the 2nd prefix encode. Flag is OFF by default; verify cache-on == cache-off
           with scripts/verify_prefix_cache.py before enabling.
  loss = action_mse ONLY. The Predictor is trained purely by the action gradient flowing back
  through z (unsupervised).

"""
from __future__ import annotations

import dataclasses

import torch
from torch import nn
import torch.nn.functional as F  # noqa: N812

from n0vtla.models.pi0_config import Pi0Config
from n0vtla.models_pytorch.pi0_pytorch import PI0Pytorch
from n0vtla.models_pytorch.pi0_pytorch import make_att_2d_masks


# ---------------------------------------------------------------------------
# Config  (subclass keeps the base Pi0Config byte-identical)
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class N0VTLAConfig(Pi0Config):
    """Pi0Config + the v0 tactile-predictor knobs.

    All base Pi0Config fields are inherited. New fields are additive with defaults that
    reproduce the base model exactly when ``tactile_predictor_enabled=False``.

    Training is unsupervised: there is no z* target and no predictor loss, so ``n_latent`` is
    independent of the tactile encoder's token count (``tactile_pool_grid`` only sizes g,
    the Predictor's key/value). ``predictor_loss_weight`` is reserved for the later supervised phase
    and is inert here.
    """

    tactile_predictor_enabled: bool = False
    # How tactile evidence reaches the policy. One of:
    #   "latent"        — the predictor distils the DINOv2 difference tokens into n_latent latent
    #                     tokens z, injected into the action expert (the N0-VTLA path),
    #   "vlm_concat"    — DINOv2 difference tokens appended to the VLM prefix, full prefix-LM
    #                     attention,
    #   "expert_concat" — DINOv2 difference tokens through a ZERO-INIT g_proj straight into the
    #                     expert suffix, with no gate.
    # The two concat modes require tactile_predictor_enabled=False.
    tactile_mode: str = "latent"
    tactile_encoder_type: str = "dinov2"      # "dinov2" (default) | "sparsh_vitb16"
    tactile_sparsh_ckpt: str | None = None    # path to Sparsh .safetensors when tactile_encoder_type="sparsh_vitb16"
    tactile_sparsh_sha256: str | None = None  # optional strict SHA256 digest pin for Sparsh ckpt
    tactile_prev_offset: int | None = None    # legacy frame-offset fallback (only when timestamps unavailable)
    prev_delta_s: float = 0.1                 # physical history window (seconds) for [curr, prev]
    allow_missing_prev_fallback: bool = True  # when prev invalid/absent, fallback to curr & log telemetry
    tactile_input_encoding: str = "openpi_rgb_minus1_1"  # "uint8_rgb_0_255" | "float_rgb_0_1" | "openpi_rgb_minus1_1"
    tactile_view_embed: bool = False          # optional per-view embedding added to g (by fixed sensor ID)
    tactile_view_keys: tuple[str, ...] = (
        "left_wrist_left_tactile",
        "left_wrist_right_tactile",
        "right_wrist_left_tactile",
        "right_wrist_right_tactile",
    )
    n_latent: int = 5
    tactile_pool_grid: int | tuple[int, int] = 3  # 1 + ph*pw tokens for g
    tactile_pooling_mode: str | None = None   # "register_only" | "register_plus_3x3" | "register_plus_4x3" | "full_patch"
    tactile_proj_type: str = "linear"         # "linear" | "mlp"
    tactile_use_input_layernorm: bool = True
    predictor_n_layers: int = 2
    predictor_n_heads: int = 8
    predictor_loss_weight: float = 0.5      # reserved (anchored-unfreeze λ); inert
    # Predictor architecture (see tactile_predictor.py module docstring):
    #   "joint_kv"   (A, DEFAULT) — cross-attn over kv=[vl_ctx ; g]. The running baseline;
    #                behavior and state_dict are byte-identical to before this field existed.
    #   "tactile_kv" (C) — g is the ONLY K/V source; vl_ctx only conditions the attention
    #                query (masked-pooled adapter), so VL content cannot leak into z. The C
    #                path also fixes the A-path S5 padding defect (masked VL pool) and adds
    #                per-sample null_g for no-tactile rows. Adds ONE new submodule
    #                (tactile_predictor.vl_query_adapter) — only present in C-mode checkpoints.
    predictor_arch: str = "joint_kv"

    # Mutually exclusive gate configurations:
    #   "scalar_zero_gate"       : random z_proj + scalar Parameter z_gate=0 (legacy z_gate_zero_init=True)
    #   "zero_output_projection" : zero-init z_proj (weight=0, bias=0), no zero scalar gate
    #   "small_nonzero_gate"     : random z_proj + non-zero scalar Parameter z_gate=z_gate_init_value
    tactile_gate_mode: str = "scalar_zero_gate"
    z_gate_init_value: float = 0.0
    z_gate_zero_init: bool = False
    # Vision-language dropout. During training each sample in the batch, chosen
    # independently with probability p, has its suffix→prefix attention block fully masked (action
    # AND z tokens see NO prefix KV), so the action expert must lean on z. z's OWN computation is
    # unaffected: the predictor still consumes the full vl_ctx. Position
    # ids are NOT changed (only attention is masked). Consumes the model RNG (torch.rand on device),
    # so disable for bitwise reproducibility. eval/serve (self.training=False) NEVER triggers it.
    vl_dropout_prob: float = 0.0
    # Also feed the RAW tactile tokens g into the action expert alongside z
    # (``g_w = self.g_proj(g); cond = torch.cat([z_w, g_w], dim=1)``). This gives the expert a
    # tactile channel that does NOT route through the trainable predictor, so a predictor that
    # drifts during training cannot take the expert's only tactile signal down with it — a
    # structural stabiliser worth having if end-to-end training proves unstable.
    # When True, __init__ creates ``g_proj``
    # (llm_dim -> action-expert width, mirroring z_proj) plus a zero-init scalar ``g_gate``
    # _embed_suffix_with_z injects suffix = [z ; g_proj(g)*g_gate ; action tokens]. The g tokens
    # join the z condition block; a g_mask=False token (placeholder view) gets pad_masks=False so
    # the expert never attends it. Default False -> NEITHER Parameter exists (state_dict key set
    # byte-unchanged) and the g kwarg stays unused, leaving the suffix bitwise unchanged.
    g_to_expert: bool = False

    # Perf (Phase-3 KV cache): skip the prefix re-encode by caching the Phase-1 prefix K/V and
    # forwarding ONLY the suffix against it (mirrors base PI0Pytorch.sample_actions). OFF by
    # default so the running-training path is byte-unchanged; enable only AFTER
    # scripts/verify_prefix_cache.py confirms cache-on == cache-off (bf16-noise level).
    use_prefix_cache: bool = False

    def load_pytorch(self, train_config, weight_path: str):
        """Serve/eval load path: build N0VTLAPolicy and load the trained weights.

        For Sparsh policies, enforces fail-closed ``inference_sparsh`` loading with
        metadata and Teacher verification (never silently falling back to strict=False).
        """
        from n0vtla.models_pytorch.checkpoint_io import load_checkpoint_with_mode
        import safetensors.torch as _st

        model = N0VTLAPolicy(config=train_config.model)
        if str(getattr(train_config.model, "tactile_encoder_type", "dinov2")) == "sparsh_vitb16":
            load_checkpoint_with_mode(model, weight_path, mode="inference_sparsh")
            return model

        missing, unexpected = _st.load_model(model, weight_path, strict=False)
        if missing or unexpected:
            import logging

            logging.info(f"Loaded N0VTLAPolicy ckpt with missing={missing}, unexpected={unexpected}")
        return model


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
# The tactile predictor submodule used to be called ``tactile_prior``, so its parameters were
# stored under "tactile_prior.*". Checkpoints written back then are still valid weights, and the
# loaders run with strict=False, which would silently leave the renamed submodule randomly
# initialized. Rewriting the keys as they come in keeps those checkpoints loadable.
_LEGACY_KEY_PREFIXES = (("tactile_prior.", "tactile_predictor."),)


def _build_tactile_encoder(config, llm_dim: int, pool_grid: int | tuple[int, int]):
    """Instantiate the configured tactile encoder (DINOv2 default or Sparsh ViT-B/16)."""
    enc_type = str(getattr(config, "tactile_encoder_type", "dinov2"))
    if enc_type == "dinov2":
        from n0vtla.models_pytorch.tactile_encoder import FrozenDINOv2TactileEncoder

        if not isinstance(pool_grid, int):
            raise ValueError(f"FrozenDINOv2TactileEncoder requires int pool_grid, got {pool_grid!r}")
        return FrozenDINOv2TactileEncoder(llm_dim=llm_dim, pool_grid=pool_grid)
    if enc_type == "sparsh_vitb16":
        from n0vtla.models_pytorch.tactile_encoder import FrozenSparshViTTactileEncoder

        return FrozenSparshViTTactileEncoder(
            llm_dim=llm_dim,
            ckpt_path=getattr(config, "tactile_sparsh_ckpt", None),
            pool_grid=pool_grid,
            pooling_mode=getattr(config, "tactile_pooling_mode", None),
            proj_type=getattr(config, "tactile_proj_type", "linear"),
            use_input_layernorm=bool(getattr(config, "tactile_use_input_layernorm", True)),
            allow_random_backbone=bool(getattr(config, "_allow_random_sparsh_backbone", False)),
            expected_sha256=getattr(config, "tactile_sparsh_sha256", None),
        )
    raise ValueError(f"Unknown tactile_encoder_type={enc_type!r} (expected 'dinov2' or 'sparsh_vitb16')")


def load_n0_base_weights_into_sparsh_policy(
    model: "N0VTLAPolicy",
    n0_base_safetensors: str,
    reset_predictor: bool = True,
) -> tuple[list[str], list[str]]:
    """Load stock N0-VTLA base weights via explicit allowlist without corrupting Sparsh branches.

    Routes through ``checkpoint_io.load_checkpoint_with_mode(..., mode='init_from_n0_base')``:
    - Enforces prefix allowlist (paligemma_with_expert / action_* / time_mlp_*).
    - Canonicalizes legacy keys (tactile_prior.* -> tactile_predictor.*) before filtering.
    - Explicitly rejects unexpected unknown keys or wrong checkpoint formats.
    - Actively re-initializes all newly added branches (including z_gate and z_proj).
    - Verifies bit-exact Sparsh Teacher backbone preservation.
    """
    if not reset_predictor:
        raise ValueError(
            "load_n0_base_weights_into_sparsh_policy with reset_predictor=False is forbidden for "
            "N0->Sparsh migration because DINOv2 predictor/projection weights cannot align with Sparsh."
        )
    from n0vtla.models_pytorch.checkpoint_io import load_checkpoint_with_mode

    report = load_checkpoint_with_mode(model, n0_base_safetensors, mode="init_from_n0_base")
    return list(report["reinitialized_tactile_params"]), []


def _remap_legacy_predictor_keys(
    module, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
) -> None:
    """``load_state_dict`` pre-hook: rename legacy tactile-predictor keys in place."""
    del module, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    for old, new in _LEGACY_KEY_PREFIXES:
        for key in [k for k in state_dict if k.startswith(prefix + old)]:
            state_dict[prefix + new + key[len(prefix + old) :]] = state_dict.pop(key)


class N0VTLAPolicy(PI0Pytorch):
    """PI0Pytorch + a config-gated tactile action-predictor path.

    When ``config.tactile_predictor_enabled`` is False every override falls through to the base,
    so the model is a drop-in, byte-identical replacement for ``PI0Pytorch``.
    """

    def __init__(self, config) -> None:
        super().__init__(config)
        self.tactile_predictor_enabled = bool(getattr(config, "tactile_predictor_enabled", False))
        if getattr(config, "tactile_encoder_type", None) == "sparsh_vitb16":
            if not self.tactile_predictor_enabled or getattr(config, "tactile_mode", "latent") != "latent":
                raise ValueError("Sparsh requires the latent tactile predictor")
            views = tuple(config.tactile_view_keys)
            if not views or len(set(views)) != len(views) or views != tuple(config.tactile_image_keys):
                raise ValueError("Sparsh requires unique, matching tactile_view_keys and tactile_image_keys")
        # Phase-3 prefix-KV-cache optimization (see N0VTLAConfig.use_prefix_cache). Read as
        # an INSTANCE flag so a verify/bench harness can flip it at runtime on a fixed model.
        # Harmless when the predictor is gated off (only the predictor forward/sample paths read it).
        import os as _os
        self.use_prefix_cache = bool(getattr(config, "use_prefix_cache", False)) or _os.environ.get("VTLA_PREFIX_CACHE") == "1"
        # Training stage — read BEFORE the gate-off early return so ``forward`` can route on it

        # Baseline-frame key suffix (data contract): the input pipeline
        # (policies/flexiv_policy.py:87, same ".baseline") emits "<view>_tactile.baseline" for
        # frame 0 alongside the current "<view>_tactile". v0 loads only [baseline(frame0),
        # current]; there is NO future frame.
        self.BASELINE_SUFFIX = ".baseline"
        self.PREV_SUFFIX = ".prev"
        self.FUTURE_SUFFIX = ".future"
        self.SPARSH6_SUFFIX = ".sparsh6"
        self.SPARSH6_PREV_SUFFIX = ".sparsh6_prev"
        # Note on concurrency: these per-forward tactile stashes assume one forward/sample
        # invocation at a time per policy instance (not thread-shared concurrent inference).
        self._last_tac_t: dict[str, torch.Tensor] | None = None
        self._last_tac_0: dict[str, torch.Tensor] | None = None
        self._last_tac_prev: dict[str, torch.Tensor] | None = None
        self._last_tac_f: dict[str, torch.Tensor] | None = None
        self._last_tac_sparsh6: dict[str, torch.Tensor] | None = None
        self._last_tac_mask: dict[str, torch.Tensor] | None = None
        self._last_tac_mask_0: dict[str, torch.Tensor] | None = None
        self._last_tac_mask_prev: dict[str, torch.Tensor] | None = None
        self._last_tac_mask_f: dict[str, torch.Tensor] | None = None
        self._last_tac_mask_sparsh6: dict[str, torch.Tensor] | None = None
        self._last_tac_mask_sparsh6_prev: dict[str, torch.Tensor] | None = None
        self._last_g_mask: torch.Tensor | None = None
        self._last_prev_fallback_count: int = 0
        self._last_loss_parts: dict[str, float] = {}

        # --- baseline tactile-injection modes (ablation; see N0VTLAConfig.tactile_mode) ---
        self.tactile_mode = str(getattr(config, "tactile_mode", "latent"))
        if self.tactile_mode != "latent":
            assert not self.tactile_predictor_enabled, "concat modes exclude the z/predictor path"
            llm_dim = self.paligemma_with_expert.paligemma.config.hidden_size
            pool_grid = getattr(config, "tactile_pool_grid", 3)
            self.tactile_encoder = _build_tactile_encoder(config, llm_dim=llm_dim, pool_grid=pool_grid)
            assert self.tactile_encoder.out_dim == llm_dim
            if bool(getattr(config, "tactile_view_embed", False)):
                view_keys = tuple(getattr(config, "tactile_view_keys", ()) or ())
                n_views = max(len(view_keys), len(getattr(config, "tactile_image_keys", ()) or ()), 4)
                self.tactile_view_embed = nn.Parameter(torch.zeros(n_views, 1, llm_dim))
                nn.init.normal_(self.tactile_view_embed, std=0.02)
            if self.tactile_mode == "expert_concat":
                self.g_proj = nn.Linear(llm_dim, self.action_in_proj.out_features)
                nn.init.zeros_(self.g_proj.weight)
                nn.init.zeros_(self.g_proj.bias)
            return

        if not self.tactile_predictor_enabled:
            # Gate OFF: construct nothing extra -> identical parameters to the base.
            return

        # --- predictor submodules (only when enabled) ---
        from n0vtla.models_pytorch.tactile_predictor import TactileActionPredictor

        llm_dim = self.paligemma_with_expert.paligemma.config.hidden_size
        n_latent = int(getattr(config, "n_latent", 5))
        pool_grid = getattr(config, "tactile_pool_grid", 3)

        self.tactile_encoder = _build_tactile_encoder(config, llm_dim=llm_dim, pool_grid=pool_grid)
        assert self.tactile_encoder.out_dim == llm_dim
        if bool(getattr(config, "tactile_view_embed", False)):
            view_keys = tuple(getattr(config, "tactile_view_keys", ()) or ())
            n_views = max(len(view_keys), len(getattr(config, "tactile_image_keys", ()) or ()), 4)
            self.tactile_view_embed = nn.Parameter(torch.zeros(n_views, 1, llm_dim))
            if str(getattr(config, "tactile_encoder_type", "dinov2")) == "sparsh_vitb16":
                nn.init.normal_(self.tactile_view_embed, std=0.02)

        self.tactile_predictor = TactileActionPredictor(
            hidden_dim=llm_dim,
            n_latent=n_latent,
            n_layers=int(getattr(config, "predictor_n_layers", 2)),
            n_heads=int(getattr(config, "predictor_n_heads", 8)),
            predictor_arch=str(getattr(config, "predictor_arch", "joint_kv")),
        )
        # Only register the legacy tactile_prior.* pre-hook for legacy DINOv2 loading;
        # Sparsh uses strict checkpoint_io key canonicalization before filtering.
        if str(getattr(config, "tactile_encoder_type", "dinov2")) != "sparsh_vitb16":
            self.register_load_state_dict_pre_hook(_remap_legacy_predictor_keys)
        self.z_proj = nn.Linear(llm_dim, self.action_in_proj.out_features)

        enc_type = str(getattr(config, "tactile_encoder_type", "dinov2"))
        self.z_gate_zero_init = bool(getattr(config, "z_gate_zero_init", False))
        self.tactile_gate_mode = str(getattr(config, "tactile_gate_mode", "scalar_zero_gate"))
        if enc_type == "dinov2":
            if self.z_gate_zero_init:
                self.z_gate = nn.Parameter(torch.zeros(1))
        else:
            if self.tactile_gate_mode == "scalar_zero_gate":
                self.z_gate = nn.Parameter(torch.zeros(1))
            elif self.tactile_gate_mode == "zero_output_projection":
                if self.z_gate_zero_init:
                    raise ValueError(
                        "Invalid double-zero gate configuration: zero_output_projection cannot "
                        "be combined with z_gate_zero_init=True."
                    )
                nn.init.zeros_(self.z_proj.weight)
                nn.init.zeros_(self.z_proj.bias)
            elif self.tactile_gate_mode == "small_nonzero_gate":
                gate_val = float(getattr(config, "z_gate_init_value", 0.05))
                if gate_val == 0.0:
                    raise ValueError("tactile_gate_mode='small_nonzero_gate' requires non-zero z_gate_init_value")
                self.z_gate = nn.Parameter(torch.full((1,), gate_val))
            else:
                raise ValueError(f"Unsupported tactile_gate_mode={self.tactile_gate_mode!r}")

        # g→expert raw-tactile anchor: project the
        # encoder tokens g DIRECTLY into the action expert, bypassing the trainable predictor, so the
        # expert keeps a tactile signal that cannot drift with the predictor. Both Parameters are
        # created ONLY when enabled (off -> state_dict key set byte-unchanged); g_gate zero-init
        # suffix injection: see _build_g/_last_g_mask.
        self.g_to_expert = bool(getattr(config, "g_to_expert", False))
        if self.g_to_expert:
            self.g_proj = nn.Linear(llm_dim, self.action_in_proj.out_features)
            self.g_gate = nn.Parameter(torch.zeros(1))


    # ------------------------------------------------------------------
    # Tactile key discovery (generalize to N views; never hardcode 2)
    # ------------------------------------------------------------------
    def _tactile_keys(self, images: dict) -> list[str]:
        """Return tactile view base keys present in ``images`` in canonical fixed order.

        Prefers ``tactile_view_keys`` / ``tactile_image_keys`` so dict insertion order never
        perturbs view order or positional embeddings. Unconfigured custom keys are sorted.
        """
        enc_type = str(getattr(self.config, "tactile_encoder_type", "dinov2"))
        configured = tuple(getattr(self.config, "tactile_image_keys", ()) or ())
        if enc_type == "sparsh_vitb16":
            configured = tuple(getattr(self.config, "tactile_view_keys", ()) or configured)
        sparsh6_suffix = getattr(self, "SPARSH6_SUFFIX", ".sparsh6")
        if configured:
            return [
                k for k in configured
                if k in images or (enc_type == "sparsh_vitb16" and k + sparsh6_suffix in images)
            ]
        return sorted({
            k.removesuffix(sparsh6_suffix) for k in images
            if isinstance(k, str) and k.removesuffix(sparsh6_suffix).endswith("_tactile")
        })

    # ------------------------------------------------------------------
    # Override: pop tactile (current/baseline/prev/future/sparsh6) BEFORE base preprocessing
    # ------------------------------------------------------------------
    def _preprocess_observation(self, observation, *, train: bool = True):
        """Pop tactile keys from ``observation.images`` BEFORE ``super()._preprocess_observation``
        so they never reach SigLIP, while retaining ALL current, baseline, prev, future, and
        precomputed ``.sparsh6`` masks cleanly.

        Gate OFF -> straight delegation (byte-identical to base).
        """
        if not self.tactile_predictor_enabled and getattr(self, "tactile_mode", "latent") == "latent":
            return super()._preprocess_observation(observation, train=train)

        if hasattr(observation, "images"):
            observation = observation.replace(
                images=dict(observation.images),
                image_masks=dict(observation.image_masks)
                if getattr(observation, "image_masks", None) is not None
                else observation.image_masks,
            )
            # NHWC -> NCHW guard for 3ch and 6ch tactile / image inputs.
            for k, img in list(observation.images.items()):
                if img.ndim == 4 and img.shape[-1] in (3, 6) and img.shape[1] not in (3, 6):
                    observation.images[k] = img.permute(0, 3, 1, 2).contiguous()

            tac_t: dict[str, torch.Tensor] = {}
            tac_0: dict[str, torch.Tensor] = {}
            tac_prev: dict[str, torch.Tensor] = {}
            tac_f: dict[str, torch.Tensor] = {}
            tac_sparsh6: dict[str, torch.Tensor] = {}
            tac_mask: dict[str, torch.Tensor] = {}
            tac_mask_0: dict[str, torch.Tensor] = {}
            tac_mask_prev: dict[str, torch.Tensor] = {}
            tac_mask_f: dict[str, torch.Tensor] = {}
            tac_mask_sparsh6: dict[str, torch.Tensor] = {}
            tac_mask_sparsh6_prev: dict[str, torch.Tensor] = {}
            has_masks = hasattr(observation, "image_masks") and observation.image_masks is not None

            for k in self._tactile_keys(observation.images):
                s6k = k + self.SPARSH6_SUFFIX
                if s6k in observation.images:
                    tac_sparsh6[k] = observation.images.pop(s6k)
                    if has_masks:
                        ms6 = observation.image_masks.pop(s6k, None)
                        if ms6 is not None:
                            tac_mask_sparsh6[k] = ms6
                        ms6_p = observation.image_masks.pop(k + self.SPARSH6_PREV_SUFFIX, None)
                        if ms6_p is not None:
                            tac_mask_sparsh6_prev[k] = ms6_p
                if k in observation.images:
                    tac_t[k] = observation.images.pop(k)
                    mk = observation.image_masks.pop(k, None) if has_masks else None
                    if mk is not None:
                        tac_mask[k] = mk
                bk = k + self.BASELINE_SUFFIX
                if bk in observation.images:
                    tac_0[k] = observation.images.pop(bk)
                    mbk = observation.image_masks.pop(bk, None) if has_masks else None
                    if mbk is not None:
                        tac_mask_0[k] = mbk
                pk = k + self.PREV_SUFFIX
                if pk in observation.images:
                    tac_prev[k] = observation.images.pop(pk)
                    mpk = observation.image_masks.pop(pk, None) if has_masks else None
                    if mpk is not None:
                        tac_mask_prev[k] = mpk
                fk = k + self.FUTURE_SUFFIX
                if fk in observation.images:
                    tac_f[k] = observation.images.pop(fk)
                    mfk = observation.image_masks.pop(fk, None) if has_masks else None
                    if mfk is not None:
                        tac_mask_f[k] = mfk

            self._last_tac_t = tac_t or None
            self._last_tac_0 = tac_0 or None
            self._last_tac_prev = tac_prev or None
            self._last_tac_f = tac_f or None
            self._last_tac_sparsh6 = tac_sparsh6 or None
            self._last_tac_mask = tac_mask or None
            self._last_tac_mask_0 = tac_mask_0 or None
            self._last_tac_mask_prev = tac_mask_prev or None
            self._last_tac_mask_f = tac_mask_f or None
            self._last_tac_mask_sparsh6 = tac_mask_sparsh6 or None
            self._last_tac_mask_sparsh6_prev = tac_mask_sparsh6_prev or None
        else:
            self._last_tac_t = self._last_tac_0 = self._last_tac_prev = self._last_tac_f = None
            self._last_tac_sparsh6 = None
            self._last_tac_mask = self._last_tac_mask_0 = self._last_tac_mask_prev = self._last_tac_mask_f = None
            self._last_tac_mask_sparsh6 = self._last_tac_mask_sparsh6_prev = None

        return super()._preprocess_observation(observation, train=train)

    def _build_g(self, tac_t: dict, tac_0: dict):
        """Encode tactile inputs into concatenated view tokens ``g`` and per-token mask ``g_mask``.

        Enforces:
        - ``valid_view = current_valid & baseline_valid`` per sample and per view.
        - Fixed sensor ID lookup in ``tactile_view_embed`` (never positional index).
        - Explicit encoding & strict preprocessing contract for Sparsh inputs.
        - Neutral zeroed tokens for invalid views so corrupted placeholders never leak.
        """
        tac_sparsh6 = getattr(self, "_last_tac_sparsh6", None) or {}
        raw_keys = [k for k in tac_t if k in tac_0]
        if tac_sparsh6:
            ordered_keys = list(dict.fromkeys([*tac_sparsh6.keys(), *raw_keys]))
        else:
            ordered_keys = raw_keys

        if not ordered_keys:
            self._last_g_mask = None
            self._last_prev_fallback_count = 0
            any_img = next(iter(tac_t.values()), None)
            B = int(any_img.shape[0]) if any_img is not None else 0
            if any_img is not None:
                device = any_img.device
            else:
                try:
                    device = next(self.parameters()).device
                except StopIteration:
                    device = torch.device("cpu")
            return None, None, torch.zeros(B, dtype=torch.bool, device=device)

        enc_type = str(getattr(self.config, "tactile_encoder_type", "dinov2"))
        view_masks = getattr(self, "_last_tac_mask", None) or {}
        bg_masks = getattr(self, "_last_tac_mask_0", None) or {}
        prev_masks = getattr(self, "_last_tac_mask_prev", None) or {}
        tac_prev = getattr(self, "_last_tac_prev", None) or {}
        s6_masks = getattr(self, "_last_tac_mask_sparsh6", None) or {}
        s6_prev_masks = getattr(self, "_last_tac_mask_sparsh6_prev", None) or {}

        configured_views = tuple(
            getattr(self.config, "tactile_view_keys", ())
            or getattr(self.config, "tactile_image_keys", ())
            or ()
        )
        view_id_map = {name: i for i, name in enumerate(configured_views)}
        view_embed = getattr(self, "tactile_view_embed", None)

        input_encoding = str(getattr(self.config, "tactile_input_encoding", "openpi_rgb_minus1_1"))
        allow_prev_fallback = bool(getattr(self.config, "allow_missing_prev_fallback", True))

        toks, tmask = [], []
        prev_fallback_total = 0
        for idx, k in enumerate(ordered_keys):
            if k in tac_sparsh6:
                pair_6ch = tac_sparsh6[k]
                if k not in s6_masks or k not in s6_prev_masks:
                    raise ValueError(f"Missing Sparsh validity masks for {k}")
                rk = s6_masks[k].to(device=pair_6ch.device, dtype=torch.bool).reshape(pair_6ch.shape[0])
                prev_ok = s6_prev_masks[k].to(device=rk.device, dtype=torch.bool).reshape_as(rk)
                fallback = rk & ~prev_ok
                # Avoid ViT forwards for whole missing camera slots (common for single-arm data).
                n_missing, active = torch.stack((fallback.sum(), rk.sum())).tolist()
                if n_missing:
                    if not allow_prev_fallback:
                        raise ValueError(f"Missing Sparsh history for {k} ({n_missing} rows)")
                    prev_fallback_total += n_missing
                    pair_6ch = pair_6ch.clone()
                    pair_6ch[fallback, 3:] = pair_6ch[fallback, :3]
                if active:
                    tok = self.tactile_encoder(pair_6ch)
                else:
                    enc = self.tactile_encoder
                    tok = pair_6ch.new_zeros((rk.shape[0], enc.n_tokens, enc.out_dim))
            elif enc_type == "sparsh_vitb16":
                from n0vtla.models_pytorch.sparsh_preprocess import build_sparsh_pair

                c_m = view_masks.get(k)
                b_m = bg_masks.get(k)
                p_m = prev_masks.get(k)
                prev_img = tac_prev.get(k)
                pair_6ch, rk, pair_stats = build_sparsh_pair(
                    tac_t[k],
                    prev_img,
                    tac_0[k],
                    encoding=input_encoding,  # type: ignore[arg-type]
                    layout="bchw",
                    curr_valid=c_m,
                    bg_valid=b_m,
                    prev_valid=p_m,
                    allow_missing_prev_fallback=allow_prev_fallback,
                )
                prev_fallback_total += int(pair_stats.get("prev_fallback_count", 0))
                tok = self.tactile_encoder(pair_6ch)
            else:
                diff = tac_t[k].float() - tac_0[k].float()
                tok = self.tactile_encoder(diff)
                c_m = view_masks.get(k)
                b_m = bg_masks.get(k)
                if c_m is None and b_m is None:
                    rk = torch.ones(tok.shape[0], dtype=torch.bool, device=tok.device)
                elif c_m is None:
                    rk = b_m.to(device=tok.device, dtype=torch.bool).reshape(-1)
                elif b_m is None:
                    rk = c_m.to(device=tok.device, dtype=torch.bool).reshape(-1)
                else:
                    rk = (c_m.to(device=tok.device, dtype=torch.bool).reshape(-1)) & (
                        b_m.to(device=tok.device, dtype=torch.bool).reshape(-1)
                    )

            # Isolate invalid views cleanly before adding view embeddings.
            tok = tok * rk.to(dtype=tok.dtype)[:, None, None]
            if view_embed is not None:
                if enc_type == "sparsh_vitb16":
                    if k not in view_id_map:
                        raise KeyError(
                            f"Tactile key {k!r} missing from fixed tactile_view_keys={configured_views}"
                        )
                    v_idx = view_id_map[k]
                else:
                    v_idx = view_id_map.get(k, idx)
                if v_idx >= view_embed.shape[0]:
                    raise ValueError(
                        f"tactile_view_embed rows ({view_embed.shape[0]}) smaller than view index {v_idx} for {k!r}"
                    )
                ve = view_embed[v_idx].to(dtype=tok.dtype, device=tok.device).unsqueeze(0)
                tok = tok + ve * rk.to(dtype=tok.dtype)[:, None, None]

            toks.append(tok)
            tmask.append(rk[:, None].expand(-1, tok.shape[1]))

        g = torch.cat(toks, dim=1)
        g_mask = torch.cat(tmask, dim=1)
        has_tac = g_mask.any(dim=1)
        self._last_g_mask = g_mask
        self._last_prev_fallback_count = prev_fallback_total
        return g, g_mask, has_tac

    # ------------------------------------------------------------------
    # Both ride the BASE forward/sample paths untouched: embed_prefix/embed_suffix are the
    # hooks those paths already call, so training AND sampling inherit the injection for free.
    # Mode-gated -> "latent" (default) is byte-identical to before.
    # ------------------------------------------------------------------
    def embed_prefix(self, images, img_masks, lang_tokens, lang_masks, tactile_vlm_tokens=None):
        """vlm_concat: append DINOv2 tactile
        DIFF tokens after the RGB+language prefix with full prefix-LM attention (att 0, same as
        image tokens). Improvements over 1.0-b1: diff (tac_t - tac_0) instead of the raw current
        frame (the gel signal lives in the diff), and per-view validity masks as pad_masks so
        placeholder views are never attended."""
        embs, pad_masks, att_masks = super().embed_prefix(
            images, img_masks, lang_tokens, lang_masks, tactile_vlm_tokens=tactile_vlm_tokens
        )
        if getattr(self, "tactile_mode", "latent") != "vlm_concat" or not self._last_tac_t:
            return embs, pad_masks, att_masks
        g, g_mask, _ = self._build_g(self._last_tac_t, self._last_tac_0 or {})
        if g is None:
            return embs, pad_masks, att_masks
        tac = g.to(dtype=embs.dtype)
        B, n_t = tac.shape[0], tac.shape[1]
        pad = (
            g_mask.to(device=embs.device, dtype=pad_masks.dtype)
            if g_mask is not None
            else torch.ones(B, n_t, dtype=pad_masks.dtype, device=embs.device)
        )
        att = torch.zeros(B, n_t, dtype=att_masks.dtype, device=embs.device)
        return (
            torch.cat([embs, tac], dim=1),
            torch.cat([pad_masks, pad], dim=1),
            torch.cat([att_masks, att], dim=1),
        )

    def embed_suffix(self, state, noisy_actions, timestep, tactile_expert_tokens=None):
        """expert_concat: suffix = [g_proj(g)(zero-init, NO gate) ; base suffix]. The g block is
        a new attention block (first token att 1, rest 0 — same layout as the z block); action
        outputs are sliced from the tail (-H:) by the caller so lead tokens never reach
        action_out_proj. latent/vlm_concat -> straight delegation."""
        a_embs, a_pad, a_att, adarms_cond = super().embed_suffix(
            state, noisy_actions, timestep, tactile_expert_tokens=tactile_expert_tokens
        )
        if getattr(self, "tactile_mode", "latent") != "expert_concat" or not self._last_tac_t:
            return a_embs, a_pad, a_att, adarms_cond
        g, g_mask, _ = self._build_g(self._last_tac_t, self._last_tac_0 or {})
        if g is None:
            return a_embs, a_pad, a_att, adarms_cond
        g_w = self.g_proj(g.to(self.g_proj.weight.dtype)).to(a_embs.dtype)
        B, n_g = g_w.shape[0], g_w.shape[1]
        device = a_embs.device
        g_pad = (
            g_mask.to(device=device, dtype=a_pad.dtype)
            if g_mask is not None
            else torch.ones(B, n_g, dtype=a_pad.dtype, device=device)
        )
        g_att = torch.zeros(B, n_g, dtype=a_att.dtype, device=device)
        g_att[:, 0] = 1  # new attention block after the prefix
        return (
            torch.cat([g_w, a_embs], dim=1),
            torch.cat([g_pad, a_pad], dim=1),
            torch.cat([g_att, a_att], dim=1),
            adarms_cond,
        )

    def _embed_suffix_with_z(self, state, noisy_actions, timestep, z, g=None, g_mask=None):
        """suffix = [z(n_latent) ; g(optional 1.0-parity anchor) ; base action suffix]. Ported
        for z and, when enabled, g_to_expert.

        z: (B, n_latent, W) where W == action-expert width. The z block is prepended; action_out
        is later sliced as suffix_out[:, -H:] so the z/g tokens never reach action_out_proj.
        g: (B, N_g, llm_dim) RAW tactile encoder tokens (from _build_g) or None. Injected ONLY
        when config.g_to_expert (else the kwarg is ignored — default None keeps the signature
        change behavior-neutral): projected by g_proj and muted by the zero-init g_gate, appended
        to the z condition block (att all-0 -> same attention block; z's first token stays the
        block start). g_mask (B, N_g) bool: False tokens (placeholder views) get pad_masks=False
        so the expert never attends them; None -> all attended.
        """
        a_embs, a_pad, a_att, adarms_cond = self.embed_suffix(state, noisy_actions, timestep)
        B, M = z.shape[0], z.shape[1]
        device = a_embs.device
        z = z.to(a_embs.dtype)
        # (_forward_predictor training + _denoise_step_with_z sampling), so gating here covers both.
        # Zero gate mutes token content, but the extra attention positions remain.
        audit = self.training and getattr(self, "_audit_sparsh", False)
        if audit:
            self._z_proj_rms = z.detach().float().square().mean().sqrt().item()
        gate = getattr(self, "z_gate", None)
        if gate is not None:
            z = z * gate.to(z.dtype)
        if audit:
            self._gated_z_rms = z.detach().float().square().mean().sqrt().item()
        z_pad = torch.ones(B, M, dtype=a_pad.dtype, device=device)
        # z is a new attention block after the prefix: first token 1 (block start), rest 0.
        z_att = torch.zeros(B, M, dtype=a_att.dtype, device=device)
        z_att[:, 0] = 1
        cond_embs, cond_pad, cond_att = [z], [z_pad], [z_att]
        # extra condition tokens the trainable predictor cannot drift. Same single choke point as the
        # z gate, so training (_forward_predictor) and sampling (_denoise_step_with_z) can't diverge.
        if g is not None and getattr(self, "g_to_expert", False):
            g_w = self.g_proj(g.to(self.g_proj.weight.dtype)).to(a_embs.dtype)  # llm_dim -> W
            g_w = g_w * self.g_gate.to(g_w.dtype)
            n_g = g_w.shape[1]
            if g_mask is not None:
                g_pad = g_mask.to(device=device, dtype=a_pad.dtype)   # placeholder views -> False
            else:
                g_pad = torch.ones(B, n_g, dtype=a_pad.dtype, device=device)
            g_att = torch.zeros(B, n_g, dtype=a_att.dtype, device=device)  # joins the z block
            cond_embs.append(g_w)
            cond_pad.append(g_pad)
            cond_att.append(g_att)
        embs = torch.cat([*cond_embs, a_embs], dim=1)
        pad_masks = torch.cat([*cond_pad, a_pad], dim=1)
        att_masks = torch.cat([*cond_att, a_att], dim=1)
        return embs, pad_masks, att_masks, adarms_cond

    def _prefix_forward(self, images, img_masks, lang_tokens, lang_masks, *, use_cache: bool):
        """Clean RGB+lang prefix forward -> (vl_ctx, prefix_pad_masks, past_key_values).

        v0: an explicit, correct second prefix forward (no forward_prefix_cache). Phase-2
        perf optimization: cache the prefix K/V so Phase 3 skips the re-encode.
        """
        # tactile_vlm_tokens omitted -> clean prefix, NO tactile in the VLM (base embed_prefix).
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks
        )
        if (
            self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
            == torch.bfloat16
        ):
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)
        prefix_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_pos = torch.cumsum(prefix_pad_masks, dim=1) - 1
        prefix_4d = self._prepare_attention_masks_4d(prefix_att_2d)
        # sdpa requires the attention bias dtype to match the query dtype. The prefix-only
        # forward ([prefix_embs, None]) drives query dtype from prefix_embs (bf16 when the
        # model is bf16); cast the 4D mask to match, else "invalid dtype for bias".
        prefix_4d = prefix_4d.to(dtype=prefix_embs.dtype)
        if use_cache:
            self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001
        (vl_ctx, _), past_key_values = self.paligemma_with_expert.forward(
            attention_mask=prefix_4d,
            position_ids=prefix_pos,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=use_cache,
        )
        return vl_ctx, prefix_embs, prefix_pad_masks, prefix_att_masks, past_key_values

    def _compute_z(self, vl_ctx, prefix_pad_masks=None):
        """z (B, n_latent, llm_dim) from the current observation's tactile + vl_ctx.

        NB: z is returned in llm_dim (to match z* for the Phase-2 cosine loss). Callers apply
        ``self.z_proj`` to project it to the action-expert width before injecting it as suffix
        tokens; do NOT drop that projection.

        ``prefix_pad_masks`` (B, N_ctx) bool marks valid (non-padding) prefix tokens. It is
        ALWAYS passed through to the predictor, but only arch C ("tactile_kv") consumes it (masked
        VL pool, the S5 fix); arch A ("joint_kv") deliberately ignores it — A is the running
        baseline and its ctx_mask=ones behavior is frozen (see TactileActionPredictor.forward).

        Returns (z, g, has_tac); g and has_tac come straight from _build_g.
        """
        tac_t = self._last_tac_t or {}
        tac_0 = self._last_tac_0 or {}
        g, g_mask, has_tac = self._build_g(tac_t, tac_0)
        if g is None:
            has_tac = torch.zeros(vl_ctx.shape[0], dtype=torch.bool, device=vl_ctx.device)
        g_f = g.to(torch.float32) if g is not None else None
        z = self.tactile_predictor(
            vl_ctx.to(torch.float32), g_f, g_mask=g_mask, vl_ctx_mask=prefix_pad_masks
        )   # (B, n_latent, llm_dim)
        return z, g, has_tac

    def _vl_dropout_keep(
        self, batch_size: int, device, has_tac: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        """Per-sample keep mask for VL-dropout. True => sample KEEPS suffix->prefix attention.

        Rows with ``has_tac == False`` NEVER undergo VL dropout, preventing the trainer from
        starving a no-tactile sample of both VLM and tactile conditioning.
        """
        ovr = getattr(self, "_vl_dropout_override", None)
        p = float(ovr) if ovr is not None else float(getattr(self.config, "vl_dropout_prob", 0.0))
        if not self.training or p <= 0.0:
            return None
        keep = torch.rand(batch_size, device=device) >= p
        if has_tac is not None:
            keep = keep | (~has_tac.to(device=device, dtype=torch.bool))
        return keep

    # ------------------------------------------------------------------
    # forward (gated)
    # ------------------------------------------------------------------
    def forward(self, observation, actions, noise=None, time=None):
        """Training forward. Gate OFF -> base PI0Pytorch.forward (byte-identical, the iron-rule
        path). Gate ON -> the tactile-predictor forward: ``predictor_pretrain`` runs the stage-1
        supervised predictor objective (no action loss); ``e2e`` runs the v0 action forward."""
        if not self.tactile_predictor_enabled:
            return super().forward(observation, actions, noise=noise, time=time)
        return self._forward_predictor(observation, actions, noise=noise, time=time)

    def _forward_predictor(self, observation, actions, noise=None, time=None):
        """Three-phase predictor forward (v0 unsupervised). Returns unreduced action MSE (B,H,D);
        the trainer applies the canonical action mask when using Sparsh. The Predictor is trained PURELY by the action gradient
        flowing back through z (no z*, no predictor loss). Mirrors the reference implementation
        minus the predictor-loss / future-target machinery.
        """
        images, img_masks, lang_tokens, lang_masks, state, _expert_images = self._preprocess_observation(
            observation, train=True
        )

        cached_k = cached_v = None
        if self.use_prefix_cache:
            prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
                images, img_masks, lang_tokens, lang_masks
            )
            if (
                self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
                == torch.bfloat16
            ):
                prefix_embs = prefix_embs.to(dtype=torch.bfloat16)
            prefix_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
            prefix_pos = torch.cumsum(prefix_pad_masks, dim=1) - 1
            prefix_4d = self._prepare_attention_masks_4d(prefix_att_2d).to(prefix_embs.dtype)
            vl_ctx, cached_k, cached_v = self.paligemma_with_expert.forward_prefix_cache(
                prefix_embs, prefix_4d, prefix_pos
            )
        else:
            vl_ctx, prefix_embs, prefix_pad_masks, prefix_att_masks, _prefix_kv = self._prefix_forward(
                images, img_masks, lang_tokens, lang_masks, use_cache=False
            )

        # Phase 2: g, z  (no z*, no predictor loss in v0). prefix_pad_masks feeds arch C's masked
        # VL pool only; arch A ignores it (frozen baseline).
        # vl_ctx DETACHED into the predictor: the predictor has
        # no anchor loss in e2e, so letting its action-grad flow back into the whole VLM adds a
        # predictor<->VLM feedback loop the stable 1.0 run never had (e2e56 grad spiral at peak lr,
        # gradient via the expert's prefix-KV attention. Side benefit: no predictor->VLM backward.
        # g is kept for the g→expert anchor (its pad mask was stashed by _build_g inside
        # _compute_z); both are ignored downstream unless config.g_to_expert.
        z, g, _has_tac = self._compute_z(vl_ctx.detach(), prefix_pad_masks)

        # Phase 3: action expert over [z ; state ; noisy_actions].
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)
        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)
        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        z_w = self.z_proj(z).to(self.action_in_proj.weight.dtype)     # llm_dim -> action-expert width
        suffix_embs, suffix_pad, suffix_att, adarms_cond = self._embed_suffix_with_z(
            state, x_t, time, z_w, g=g, g_mask=getattr(self, "_last_g_mask", None)
        )
        if (
            self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
            == torch.bfloat16
        ):
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)

        if self.use_prefix_cache:
            suffix_len = suffix_pad.shape[1]
            bsz = prefix_pad_masks.shape[0]
            prefix_len = prefix_pad_masks.shape[1]
            prefix_pad_2d = prefix_pad_masks[:, None, :].expand(bsz, suffix_len, prefix_len)
            # VL-dropout: zero the whole prefix column-block for dropped rows so their suffix
            # (z + action tokens) attends NO prefix KV. `& keep` yields a fresh contiguous mask
            # (prefix_pad_2d is an expand view). suffix_att_2d (suffix→suffix) is untouched.
            vl_keep = self._vl_dropout_keep(bsz, prefix_pad_masks.device, has_tac=_has_tac)
            if vl_keep is not None:
                prefix_pad_2d = prefix_pad_2d & vl_keep[:, None, None]
            suffix_att_2d = make_att_2d_masks(suffix_pad, suffix_att)
            full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)
            position_ids = torch.sum(prefix_pad_masks, dim=-1)[:, None] + torch.cumsum(suffix_pad, dim=1) - 1
            full_att_4d = self._prepare_attention_masks_4d(full_att_2d).to(suffix_embs.dtype)
            suffix_out_full = self.paligemma_with_expert.forward_suffix_cached(
                suffix_embs, full_att_4d, position_ids, cached_k, cached_v, adarms_cond
            )
            suffix_out = suffix_out_full[:, -self.config.action_horizon :].to(torch.float32)
        else:
            # Phase 3 (DEFAULT, UNCACHED): single joint forward over [prefix ; suffix]
            # (recompute-prefix; the 2x prefix forward is the v0 cost the cache removes). This is
            # the EXACT current path / safe fallback -- byte-unchanged.
            pad_masks = torch.cat([prefix_pad_masks, suffix_pad], dim=1)
            att_masks = torch.cat([prefix_att_masks, suffix_att], dim=1)
            full_att_2d = make_att_2d_masks(pad_masks, att_masks)
            # VL-dropout: for dropped rows, cut the suffix→prefix block (suffix ROWS = last
            # suffix_len; prefix COLS = first prefix_len). prefix↔prefix and suffix↔suffix stay
            # intact; position_ids below are DELIBERATELY unchanged (positions kept, only attn
            # masked). full_att_2d is fresh from make_att_2d_masks so the in-place edit is safe.
            bsz = pad_masks.shape[0]
            prefix_len = prefix_pad_masks.shape[1]
            vl_keep = self._vl_dropout_keep(bsz, pad_masks.device, has_tac=_has_tac)
            if vl_keep is not None:
                full_att_2d[~vl_keep, prefix_len:, :prefix_len] = False
            position_ids = torch.cumsum(pad_masks, dim=1) - 1
            full_att_4d = self._prepare_attention_masks_4d(full_att_2d)
            outputs_embeds, _ = self.paligemma_with_expert.forward(
                attention_mask=full_att_4d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, suffix_embs],
                use_cache=False,
                adarms_cond=[None, adarms_cond],
            )
            suffix_out = outputs_embeds[1][:, -self.config.action_horizon :].to(torch.float32)

        v_t = self.action_out_proj(suffix_out)

        action_mse = F.mse_loss(u_t, v_t, reduction="none")          # (B, H, D)  — base convention
        if getattr(observation, "action_loss_mask", None) is None:
            self._last_loss_parts = {"act": float(action_mse.mean().detach())}
        return action_mse


    # ------------------------------------------------------------------
    # sample_actions (gated)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def sample_actions(self, device, observation, noise=None, num_steps=10):
        """Inference sampler. Gate OFF -> base PI0Pytorch.sample_actions (byte-identical, the
        iron-rule path). Gate ON -> the predictor sampler (_sample_actions_predictor)."""
        if not self.tactile_predictor_enabled:
            return super().sample_actions(device, observation, noise=noise, num_steps=num_steps)
        return self._sample_actions_predictor(device, observation, noise=noise, num_steps=num_steps)

    @torch.no_grad()
    def _sample_actions_predictor(self, device, observation, noise=None, num_steps=10):
        """Predictor-mode sampling. z is predicted from the CURRENT observation (no future tactile
        at inference; no z* / loss).

        NB: inference is ALREADY prefix-KV-cached and is INDEPENDENT of ``use_prefix_cache``: the
        single ``_prefix_forward(use_cache=True)`` below yields BOTH vl_ctx (-> z) AND the prefix
        K/V that every denoise step reuses (mirrors base sample_actions), so there is no redundant
        prefix encode to remove. The flag only gates the TRAINING forward (_forward_predictor). This
        method is byte-unchanged; verify_prefix_cache runs it off-vs-on to confirm the flag never
        perturbs inference.
        """
        bsize = observation.state.shape[0]
        if noise is None:
            noise = self.sample_noise((bsize, self.config.action_horizon, self.config.action_dim), device)

        images, img_masks, lang_tokens, lang_masks, state, _expert_images = self._preprocess_observation(
            observation, train=False
        )
        vl_ctx, _prefix_embs, prefix_pad_masks, _prefix_att_masks, past_key_values = self._prefix_forward(
            images, img_masks, lang_tokens, lang_masks, use_cache=True
        )
        z, g, _has_tac = self._compute_z(vl_ctx, prefix_pad_masks)
        # g→expert anchor: the SAME g/g_mask injection as the training forward (train/infer
        # consistency); inert unless config.g_to_expert (see _embed_suffix_with_z).
        g_mask = getattr(self, "_last_g_mask", None)
        z = self.z_proj(z).to(self.action_in_proj.weight.dtype)

        dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32, device=device)
        x_t = noise
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        while time >= -dt / 2:
            v_t = self._denoise_step_with_z(
                state, prefix_pad_masks, past_key_values, x_t, time.expand(bsize), z, g=g, g_mask=g_mask
            )
            x_t = x_t + dt * v_t
            time += dt
        return x_t

    def _suffix_forward_cached(
        self, prefix_pad_masks, past_key_values, suffix_embs, suffix_pad, suffix_att, adarms_cond
    ):
        """Forward ONLY the suffix against a cached prefix K/V. Returns the raw suffix hidden
        states (B, action_horizon, W) in float32, BEFORE action_out_proj.

        The mask / position setup is copied VERBATIM from base ``PI0Pytorch.denoise_step``
        (pi0_pytorch.py:514-538) -- the proven-correct cached suffix step:
          * ``prefix_pad_2d`` (pi0_pytorch.py:518): every suffix row attends to ALL valid prefix
            columns -> full attention over the cached prefix.
          * ``suffix_att_2d`` (pi0_pytorch.py:520): block/causal attention WITHIN the suffix.
          * ``position_ids`` (pi0_pytorch.py:524-525): suffix positions are OFFSET BY THE PREFIX
            LENGTH (sum(prefix_pad) + cumsum(suffix_pad) - 1) so the suffix rotary positions match
            the joint [prefix ; suffix] layout.
          * expert attn forced to eager (pi0_pytorch.py:529), matching the joint path's eager expert.
        Shared by the training cached forward (_forward_predictor, use_prefix_cache=True) and by
        _denoise_step_with_z so the two cached paths can never diverge.
        """
        suffix_len = suffix_pad.shape[1]
        B = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]
        prefix_pad_2d = prefix_pad_masks[:, None, :].expand(B, suffix_len, prefix_len)
        suffix_att_2d = make_att_2d_masks(suffix_pad, suffix_att)
        full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)
        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad, dim=1) - 1
        full_att_4d = self._prepare_attention_masks_4d(full_att_2d)
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"  # noqa: SLF001
        outputs_embeds, _ = self.paligemma_with_expert.forward(
            attention_mask=full_att_4d,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
        )
        return outputs_embeds[1][:, -self.config.action_horizon :].to(torch.float32)

    def _denoise_step_with_z(self, state, prefix_pad_masks, past_key_values, x_t, timestep, z, g=None, g_mask=None):
        """One denoising step with the z block (and, when config.g_to_expert, the g anchor block)
        prepended. The cached suffix forward is
        shared with the training cached path via _suffix_forward_cached (identical mask/position
        math -> the two never diverge).
        """
        suffix_embs, suffix_pad, suffix_att, adarms_cond = self._embed_suffix_with_z(
            state, x_t, timestep, z, g=g, g_mask=g_mask
        )
        suffix_out = self._suffix_forward_cached(
            prefix_pad_masks, past_key_values, suffix_embs, suffix_pad, suffix_att, adarms_cond
        )
        return self.action_out_proj(suffix_out)

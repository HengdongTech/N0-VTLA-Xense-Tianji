"""CPU verification for Sparsh EMA Teacher integration into N0-VTLA."""
from __future__ import annotations

import importlib.util
import os
import py_compile
import sys
import types
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SPARSH_REPO = Path(os.environ.get("SPARSH_REPO", Path.home() / "repos" / "sparsh"))
DEFAULT_CKPT = REPO_ROOT / "models/sparsh/best_teacher_backbone.safetensors"


def _ensure_stub_pkg(name: str, path: Path) -> None:
    if name not in sys.modules:
        mod = types.ModuleType(name)
        mod.__path__ = [str(path)]
        sys.modules[name] = mod


def main() -> None:
    ckpt_path = Path(os.environ.get("SPARSH_TEACHER_CKPT", str(DEFAULT_CKPT)))
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # 1. Bytecode compile check across all modified/added Python files.
    files_to_compile = [
        REPO_ROOT / "n0vtla_client/image_tools.py",
        REPO_ROOT / "n0vtla_client/tactile_ring_buffer.py",
        REPO_ROOT / "n0vtla/transforms.py",
        REPO_ROOT / "n0vtla/models_pytorch/sparsh_preprocess.py",
        REPO_ROOT / "n0vtla/models_pytorch/sparsh_vit.py",
        REPO_ROOT / "n0vtla/models_pytorch/tactile_encoder.py",
        REPO_ROOT / "n0vtla/models_pytorch/tactile_predictor.py",
        REPO_ROOT / "n0vtla/models_pytorch/checkpoint_io.py",
        REPO_ROOT / "n0vtla/models_pytorch/n0vtla_policy.py",
        REPO_ROOT / "n0vtla/policies/flexiv_policy.py",
        REPO_ROOT / "n0vtla/policies/canonical_tactile_policy.py",
        REPO_ROOT / "scripts/train_pytorch.py",
        REPO_ROOT / "scripts/serve_zmq.py",
        REPO_ROOT / "n0vtla/training/sparsh_phases.py",
        REPO_ROOT / "n0vtla/training/config.py",
        REPO_ROOT / "scripts/train_n0vtla.py",
    ]
    for fp in files_to_compile:
        py_compile.compile(str(fp), doraise=True)
    print(f"[1/7] py_compile PASS ({len(files_to_compile)} files)")

    # Import standalone PyTorch submodules cleanly without requiring JAX/Flax on Mac.
    sys.path.insert(0, str(REPO_ROOT))
    _ensure_stub_pkg("n0vtla", REPO_ROOT / "n0vtla")
    _ensure_stub_pkg("n0vtla.models_pytorch", REPO_ROOT / "n0vtla/models_pytorch")

    import cv2
    import numpy as np
    from safetensors.torch import save_file, load_file
    from n0vtla_client import image_tools
    from n0vtla.models_pytorch.tactile_encoder import FrozenSparshViTTactileEncoder, TactileEncoder
    from n0vtla.models_pytorch.tactile_predictor import TactileActionPredictor

    # 2. Strict load of best_teacher_backbone.safetensors + freeze/eval invariant (4x3 & 3x3 pooling).
    encoder = FrozenSparshViTTactileEncoder(
        llm_dim=2048, ckpt_path=str(ckpt_path), pool_grid=(4, 3), pooling_mode="register_plus_4x3"
    )
    assert encoder.n_tokens == 13
    assert isinstance(encoder, TactileEncoder)
    bb_tensors = list(encoder.backbone.state_dict().values())
    assert len(bb_tensors) == 174, f"Expected 174 tensors, got {len(bb_tensors)}"
    assert all(torch.isfinite(t).all() for t in bb_tensors), "Non-finite tensor in Sparsh backbone"
    assert all(not p.requires_grad for p in encoder.backbone.parameters())
    encoder.train(True)
    assert not encoder.backbone.training, "Backbone must stay in eval() after encoder.train(True)"
    print("[2/7] strict=True load PASS (174 tensors, all finite, frozen+eval invariant OK)")

    # 3. Numerical parity check against upstream tactile_ssl if einops is installed, else math formula check.
    torch.manual_seed(42)
    x_test = torch.rand(2, 6, 320, 240, dtype=torch.float32)
    with torch.inference_mode():
        feats_ours = encoder.backbone.forward_features(x_test)
    reg_ours = feats_ours["x_norm_regtokens"]
    patch_ours = feats_ours["x_norm_patchtokens"]
    assert reg_ours.shape == (2, 1, 768) and patch_ours.shape == (2, 300, 768)
    assert torch.isfinite(reg_ours).all() and torch.isfinite(patch_ours).all()

    einops_available = importlib.util.find_spec("einops") is not None
    if einops_available and SPARSH_REPO.is_dir():
        class _StubMod(types.ModuleType):
            def __init__(self, name: str) -> None:
                super().__init__(name)
                self.__file__ = None  # type: ignore[assignment]
                self.__path__ = []  # type: ignore[attr-defined]
            def __getattr__(self, item: str):
                if item.startswith("__") and item.endswith("__"):
                    raise AttributeError(item)
                if item == "rank_zero_only":
                    return lambda fn: fn
                return _StubMod(f"{self.__name__}.{item}")

            def __call__(self, *args, **kwargs):
                return None
        for dep in ("omegaconf", "rich", "rich.tree", "rich.syntax", "cv2", "lightning", "lightning.fabric", "lightning.fabric.utilities"):
            base = dep.split(".")[0]
            if base not in sys.modules and importlib.util.find_spec(base) is not None:
                continue
            if dep not in sys.modules:
                sys.modules[dep] = _StubMod(dep)
        if "lightning.fabric.utilities" in sys.modules and not hasattr(sys.modules["lightning.fabric.utilities"], "rank_zero_only"):
            sys.modules["lightning.fabric.utilities"].rank_zero_only = lambda fn: fn  # type: ignore[attr-defined]
        sys.path.insert(0, str(SPARSH_REPO))
        from safetensors.torch import load_file
        from tactile_ssl.model import vit_base

        ref_bb = vit_base(
            img_size=[320, 240], patch_size=16, in_chans=6,
            num_register_tokens=1, pos_embed_fn="sinusoidal",
        ).eval()
        ref_bb.load_state_dict(load_file(str(ckpt_path), device="cpu"), strict=True)
        with torch.inference_mode():
            feats_ref = ref_bb.forward_features(x_test)
        max_diff_reg = float((reg_ours - feats_ref["x_norm_regtokens"]).abs().max())
        max_diff_patch = float((patch_ours - feats_ref["x_norm_patchtokens"]).abs().max())
        max_diff = max(max_diff_reg, max_diff_patch)
        assert max_diff < 1e-4, f"Parity diff too large: {max_diff}"
        print(f"[3/7] Upstream parity PASS (max_abs_diff={max_diff:.3e}, reg={max_diff_reg:.3e}, patch={max_diff_patch:.3e})")
    else:
        fb = encoder.backbone.pos_embed.get_buffer("frequency_bands")
        assert fb.shape == (2, 192) and torch.isfinite(fb).all()
        pe = encoder.backbone.pos_embed(torch.device("cpu"))
        assert pe.shape == (300, 768) and torch.isfinite(pe).all()
        print("[3/7] Positional grid & forward_features PASS (upstream parity skipped, set SPARSH_REPO and install einops)")

    # 4. End-to-end forward + backward with TactileActionPredictor + tactile_view_embed.
    torch.manual_seed(7)
    predictor = TactileActionPredictor(
        hidden_dim=2048, n_latent=5, n_layers=2, n_heads=8, predictor_arch="tactile_kv"
    ).train()
    view_embed = torch.nn.Parameter(torch.zeros(4, 1, 2048))

    # Case A: raw (2, 3, 400, 700) uint8 frames (native camera resolution)
    tac_0_u8 = torch.randint(40, 200, (2, 3, 400, 700), dtype=torch.uint8)
    tac_prev_u8 = torch.clamp(tac_0_u8.int() + torch.randint(-15, 16, (2, 3, 400, 700)), 0, 255).to(torch.uint8)
    tac_t_u8 = torch.clamp(tac_0_u8.int() + torch.randint(-30, 31, (2, 3, 400, 700)), 0, 255).to(torch.uint8)
    pair_u8 = encoder.build_sparsh_pair(tac_t_u8, tac_0_u8, tac_prev_u8, encoding="uint8_rgb_0_255")
    assert pair_u8.shape == (2, 6, 448, 256) and pair_u8.dtype == torch.float32
    assert float(pair_u8.min()) >= 0.0 and float(pair_u8.max()) <= 1.0

    # The openpi path must recover exactly the same camera bytes as the data transform.
    tac_t_f, tac_0_f, tac_prev_f = [x.float() / 127.5 - 1 for x in (tac_t_u8, tac_0_u8, tac_prev_u8)]
    pair_f = encoder.build_sparsh_pair(tac_t_f, tac_0_f, tac_prev_f, encoding="openpi_rgb_minus1_1")
    torch.testing.assert_close(pair_f, pair_u8, rtol=0, atol=0)
    assert (encoder.GRID_H, encoder.GRID_W) == (28, 16)
    with torch.inference_mode():
        assert encoder.backbone.forward_features(pair_u8[:1])["x_norm_patchtokens"].shape == (1, 448, 768)

    # Two tactile views -> (2, 26, 2048) -> Predictor -> z (2, 5, 2048)
    g0 = encoder(pair_u8) + view_embed[0].unsqueeze(0)
    g1 = encoder(pair_f) + view_embed[1].unsqueeze(0)
    g = torch.cat([g0, g1], dim=1)
    assert g.shape == (2, 26, 2048) and torch.isfinite(g).all()
    vl_ctx = torch.randn(2, 16, 2048)
    vl_ctx_mask = torch.ones(2, 16, dtype=torch.bool)
    z = predictor(vl_ctx, g, vl_ctx_mask=vl_ctx_mask)
    assert z.shape == (2, 5, 2048) and torch.isfinite(z).all()

    loss = z.pow(2).mean()
    loss.backward()
    assert encoder.tactile_norm.weight.grad is not None and encoder.tactile_norm.weight.grad.abs().sum() > 0
    assert encoder.tactile_proj.weight.grad is not None and encoder.tactile_proj.weight.grad.abs().sum() > 0
    assert view_embed.grad is not None and view_embed.grad[:2].abs().sum() > 0 and view_embed.grad[2:].abs().sum() == 0
    assert predictor.vl_query_adapter.weight.grad is not None and predictor.vl_query_adapter.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in encoder.backbone.parameters()), "Frozen Sparsh backbone received gradients!"
    print(f"[4/7] Forward+Backward PASS: g={tuple(g.shape)} z={tuple(z.shape)}, view_embed+proj+norm+predictor grads nonzero & None on 174 backbone tensors")

    # 5. Causal sensitivity check: contact vs null (tac_t == tac_0 == tac_prev).
    encoder.eval()
    predictor.eval()
    with torch.inference_mode():
        pair_null = encoder.build_sparsh_pair(tac_0_u8, tac_0_u8, tac_0_u8, encoding="uint8_rgb_0_255")
        assert (pair_null == 127 / 255).all(), "Neutral value must match the Teacher uint8 cache"
        g_contact = encoder(pair_u8)
        g_null = encoder(pair_null)
        z_contact = predictor(vl_ctx, g_contact, vl_ctx_mask=vl_ctx_mask)
        z_null = predictor(vl_ctx, g_null, vl_ctx_mask=vl_ctx_mask)
        g_delta = float((g_contact - g_null).norm())
        z_delta = float((z_contact - z_null).norm())
        assert g_delta > 0.0 and z_delta > 0.0
        print(f"[5/7] Causal sensitivity PASS: ||g_contact-g_null||={g_delta:.4f}, ||z_contact-z_null||={z_delta:.4f}")

    # 6. Independent Teacher reference, retaining both sides of the original field.
    def reference(frame, base):
        diff = frame.astype(np.int32) - base.astype(np.int32)
        u8 = np.uint8(np.clip(diff / 255.0 + 0.5, 0, 1) * 255.0)
        return cv2.resize(np.rot90(u8, -1), (256, 448), interpolation=cv2.INTER_LINEAR)

    curr, bg, prev = [x[0].permute(1, 2, 0).numpy().copy() for x in (tac_t_u8, tac_0_u8, tac_prev_u8)]
    bg[:, :10], bg[:, -10:] = 0, 255
    curr[:, :10], curr[:, -10:] = 255, 0
    expected = np.concatenate([reference(curr, bg), reference(prev, bg)], axis=-1).astype(np.float32) / 255
    actual = image_tools.preprocess_tactile_full_frame(curr, prev, bg)
    np.testing.assert_array_equal(actual, expected)
    assert (actual[0, :, :3] == 1).all() and (actual[-1, :, :3] == 0).all()
    np.testing.assert_array_equal(
        image_tools.preprocess_tactile_full_frame(*(np.rot90(a, -1) for a in (curr, prev, bg))), expected
    )
    for shape in [(224, 224, 3), (320, 240, 3)]:
        bad = np.zeros(shape, dtype=np.uint8)
        with np.testing.assert_raises_regex(ValueError, "7:4"):
            image_tools.preprocess_tactile_full_frame(bad, bad, bad)
    raw_rgb = np.full((480, 640, 3), 150, dtype=np.uint8)
    out_rgb = image_tools.resize_with_pad(raw_rgb, 224, 224)
    assert out_rgb.shape == (224, 224, 3) and (out_rgb[28:196] == 150).all() and not out_rgb[:28].any()
    print("[6/7] Full-frame Teacher pixels, both edges, portrait, invalid aspect and RGB padding PASS")

    # 7. Real production N0->Sparsh checkpoint_io check.
    import tempfile
    from n0vtla.models_pytorch.checkpoint_io import load_checkpoint_with_mode

    class _DummyPolicy(torch.nn.Module):
        def __init__(self, enc, pred):
            super().__init__()
            self.tactile_encoder = enc
            self.tactile_predictor = pred
            self.paligemma_with_expert = torch.nn.Linear(4, 4)
            self.z_proj = torch.nn.Linear(2048, 4)
            self.z_gate = torch.nn.Parameter(torch.zeros(1))

    dummy = _DummyPolicy(encoder, predictor)
    orig_patch_w = dummy.tactile_encoder.backbone.patch_embed.proj.weight.detach().clone()
    orig_proj_w = dummy.tactile_encoder.tactile_proj.weight.detach().clone()
    synth_n0 = {
        "tactile_encoder.backbone.embeddings.position_embeddings": torch.zeros(1, 1370, 768),
        "tactile_encoder.tactile_proj.weight": torch.full_like(orig_proj_w, 99.0),
        "tactile_prior.null_g": torch.full((1, 2048), 88.0),
        "z_gate": torch.tensor([-0.011612]),
        "paligemma_with_expert.weight": torch.full((4, 4), 7.0),
        "paligemma_with_expert.bias": torch.full((4,), 3.0),
    }
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "n0_base.safetensors"
        save_file(synth_n0, str(p))
        load_checkpoint_with_mode(dummy, p, mode="init_from_n0_base")
    assert torch.equal(dummy.tactile_encoder.backbone.patch_embed.proj.weight, orig_patch_w)
    assert float(dummy.z_gate.item()) == 0.0
    assert not torch.equal(dummy.tactile_encoder.tactile_proj.weight, torch.full_like(orig_proj_w, 99.0))
    assert not torch.equal(dummy.tactile_predictor.null_g, torch.full((1, 2048), 88.0))
    assert torch.equal(dummy.paligemma_with_expert.weight, torch.full((4, 4), 7.0))
    print("[7/7] N0-base checkpoint_io migration PASS (Teacher bit-exact, z_gate=0, predictor reset, base weights loaded)")


if __name__ == "__main__":
    main()

"""Offline contract check with real Teacher, small N0 transformers and synthetic frames.

Run from the repo root via python -m scripts.check_sparsh_policy. Uses the same
Transformers patch as N0. Does not require a dataset, tokenizer download or GPU.
"""
import dataclasses
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from safetensors.torch import save_model
import torch

from n0vtla import transforms
from n0vtla.models import model as model_api
from n0vtla.models import tokenizer
from n0vtla.models_pytorch import checkpoint_io as io
from n0vtla.models_pytorch import gemma_pytorch
from n0vtla.models_pytorch.n0vtla_policy import N0VTLAPolicy
from n0vtla.training import config
from n0vtla.training import sparsh_phases as phases
from scripts.serve_zmq import VtlaZmqServer


def small_policy(cfg):
    # Use the production attention, vision, expert, masking and sampling code.
    # Reduce SigLIP depth and width to match N0's built-in dummy Gemma variant.
    factory = gemma_pytorch.PaliGemmaForConditionalGeneration

    def build(config):
        vision = config.vision_config
        vision.hidden_size = vision.projection_dim = config.hidden_size = config.text_config.hidden_size
        vision.intermediate_size = 128
        vision.num_hidden_layers = 1
        vision.num_attention_heads = 4
        config.text_config.vocab_size = 512
        return factory(config=config)

    with patch.object(gemma_pytorch, "PaliGemmaForConditionalGeneration", build):
        return N0VTLAPolicy(cfg)


def expect_rejected(fn, text):
    try:
        fn()
    except ValueError as exc:
        assert text in str(exc), str(exc)
    else:
        raise AssertionError(f"Expected rejection: {text}")


def check_inputs(cfg, data):
    key = cfg.tactile_view_keys[0]
    full = f"observation.image.{key}"
    rgb = np.zeros((228, 320, 3), np.uint8)
    bg = np.full((400, 700, 3), 90, np.uint8)
    prev = bg.copy()
    prev[90:240, 230:410] += 24
    cur = bg.copy()
    cur[140:270, 260:450] += 80
    raw = {"observation.image.third_view": rgb, "observation.state": np.zeros(32, np.float32),
           full: np.stack([bg, cur, prev]), full + "_is_pad": np.array([True, False, False])}
    assert data.extra_delta_timestamps[full][-2:] == [0.0, -0.1]
    pack = data.repack_transforms.inputs[0]
    canonical = data.data_transforms.inputs[0]
    resize = next(t for t in data.model_transforms.inputs if isinstance(t, transforms.ResizeImages))
    raw.update(task=b"insert plug", action=np.zeros((50, 32), np.float32),
               action_mask=np.arange(32) < 10, action_is_pad=np.arange(50) >= 7)
    sample = resize(canonical(pack(raw)))
    assert sample["prompt"] == "insert plug"
    assert canonical(pack({**raw, "prompt": "override"}))["prompt"] == "override"
    assert canonical(pack({**raw, "prompt": " "}))["prompt"] == "insert plug"
    expect_rejected(lambda: canonical(pack({**raw, "action_is_pad": np.ones(50)})), "no valid action")
    mask = torch.tensor(sample["action_loss_mask"])[None]
    assert mask.sum() == 70 and mask[:, :7, :10].all()
    losses = torch.ones((1, 50, 32)).masked_fill(~mask, 1e6).requires_grad_()
    mse = phases.masked_action_mse(losses, mask)
    assert mse.item() == 1
    mse.backward()
    assert (losses.grad[~mask] == 0).all() and (losses.grad[mask] > 0).all()
    print("PASS  explicit prompt > task and masked MSE/gradient (70/1600 valid)")
    s6 = key + ".sparsh6"
    x = sample["image"][s6]
    assert x.shape == (448, 256, 6) and x.dtype == np.float32
    assert x[:, :, :3].max() > x[:, :, 3:].max() > 0.5
    invalid = resize(canonical(pack({**raw, full + "_baseline_valid": False})))
    assert not invalid["image_mask"][s6]
    assert np.all(invalid["image"][s6] == np.float32(127 / 255))
    missing = {**raw, full + "_prev_dropped": True}
    expect_rejected(lambda: resize(canonical(pack(missing))), "Missing prev tactile frame")
    assert sum(bool(v) for k, v in sample["image_mask"].items() if k.endswith(".sparsh6")) == 1

    # Exercise the real request conversion, without opening a socket.
    served = []
    def infer(payload):
        served.append(resize(canonical(payload)))
        return {"actions": np.zeros((50, 32), np.float32)}

    client = SimpleNamespace(_model=SimpleNamespace(config=cfg), infer=infer)
    server = VtlaZmqServer(client, "", 50, None, list(cfg.tactile_view_keys))
    def frame(image, ts):
        return {"observation/image": rgb, "observation/" + key: image, "capture_timestamp": ts}

    server._predict(frame(bg, 0.0))
    server._record_tactile(frame(prev, 0.1))
    late = cfg.tactile_view_keys[1]
    reply = server._predict({**frame(cur, 0.2), "observation/" + late: cur})
    assert not served[-1]["image_mask"][late + ".sparsh6"]
    assert late in reply["tactile_ring_telemetry"]["uncalibrated_views"]
    assert server._ring_buffer.get_baseline(late) is None
    expect_rejected(lambda: server._record_tactile(frame(cur, -0.1)), "predates")
    np.testing.assert_array_equal(served[-1]["image"][s6], x)
    expect_rejected(lambda: server._predict(frame(cur, 0.8)), "Missing prev tactile frame")
    server._reset()
    server._predict({**frame(cur, 0.0), "observation/" + late: bg})
    assert served[-1]["image_mask"][late + ".sparsh6"]
    assert np.all(served[-1]["image"][s6] == np.float32(127 / 255))
    server._reset()
    server._predict({"observation/image": rgb})
    server._predict(frame(cur, 0.1))
    assert not served[-1]["image_mask"][s6]
    print("PASS  offline / serving pixels, 100 ms history, missing-frame rejection and reset")

    def batch(d):
        return {k: torch.tensor(np.asarray(v))[None] for k, v in d.items()}

    return model_api.Observation.from_dict({
        "image": batch(sample["image"]), "image_mask": batch(sample["image_mask"]),
        "state": torch.zeros(1, 32), "tokenized_prompt": torch.tensor([[1, 2, 0]]),
        "tokenized_prompt_mask": torch.tensor([[True, True, False]]), "action_loss_mask": mask,
    })


def main():
    phase_a = phases.SparshPhaseConfig.phase_a_default()
    phase_b = phases.SparshPhaseConfig.phase_b_default()
    assert [phases.compute_vl_dropout_schedule(s, phase_a) for s in (0, 499, 500, 1250, 2000)] == [
        0, 0, 0, 0.075, 0.15
    ]
    assert phase_a.aligning(499) and not phase_a.aligning(500)
    assert not phase_b.aligning(0) and phases.compute_vl_dropout_schedule(0, phase_b) == 0.15
    print("PASS  alignment, dropout schedule and Phase B boundary")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    train = config.get_config("vtla_sparsh_tactile_posttrain")
    cfg = dataclasses.replace(train.model, paligemma_variant="dummy", action_expert_variant="dummy", dtype=os.environ.get("SPARSH_CHECK_DTYPE", "float32"))
    with tempfile.TemporaryDirectory() as td, patch.object(tokenizer, "PaligemmaTokenizer"):
        data = train.data.create(Path(td), cfg)
    obs = check_inputs(cfg, data)
    model = small_policy(cfg)
    model.train()
    model._audit_sparsh = True
    enc = model.tactile_encoder
    assert not enc.backbone.training and len(enc.backbone.state_dict()) == 174
    groups, _ = phases.build_sparsh_optimizer_param_groups(model, phases.SparshPhaseConfig.phase_a_default())
    assert [g["name"] for g in groups] == ["tactile_new", "action_expert"]
    optim = torch.optim.AdamW(groups)
    assert len(model._preprocess_observation(obs, train=False)[0]) == 3
    with patch.object(enc, "encode_backbone", wraps=enc.encode_backbone) as encode:
        g, mask, ok = model._build_g({}, {})
        assert encode.call_count == 1
    assert g.shape == (1, 52, 64) and mask.sum().item() == 13 and ok.item()
    key = cfg.tactile_view_keys[0]
    model._last_tac_mask_sparsh6_prev[key] = torch.tensor([False])
    expect_rejected(lambda: model._build_g({}, {}), "Missing Sparsh history")
    assert obs.image_masks[key + ".sparsh6_prev"].item()
    # An entirely missing sensor set must not enable VL dropout or invoke the Teacher.
    model._last_tac_mask_sparsh6[key] = torch.tensor([False])
    with patch.object(enc, "encode_backbone", wraps=enc.encode_backbone) as encode:
        empty_g, empty_mask, empty_ok = model._build_g({}, {})
        assert encode.call_count == 0 and not empty_g.any() and not empty_mask.any() and not empty_ok.any()
        assert model._vl_dropout_keep(1, torch.device("cpu"), empty_ok).all()
    print("PASS  3 RGB prefix slots, 4x13 tactile tokens, 13 valid, Teacher frozen")
    noise = torch.randn(1, 50, 32)
    actions = torch.randn_like(noise)
    for step in range(2):
        optim.zero_grad(set_to_none=True)
        losses = model(obs, actions.masked_fill(~obs.action_loss_mask, 0), noise=noise, time=torch.tensor([0.4]))
        loss = phases.masked_action_mse(losses, obs.action_loss_mask).mean()
        loss.backward()
        assert all(p.grad is None for p in enc.backbone.parameters())
        grad, _ = phases.clip_trainable_grad_norm_(optim, max_norm=1.0)
        assert np.isfinite(grad) and model.z_gate.grad.abs().item() > 0
        proj = enc.tactile_proj.weight.grad.norm().item()
        pred = model.tactile_predictor.vl_query_adapter.weight.grad.norm().item()
        audit = phases.audit_param_groups(model, optim)
        assert audit["z_proj_rms"] > 0 and audit["prev_fallback_count"] == 0
        if step == 0:
            assert proj == pred == audit["gated_z_rms"] == 0
        else:
            assert proj > 0 and pred > 0 and audit["gated_z_rms"] > 0
            assert min(audit["branch_grad_norms"].values()) > 0
        print(f"PASS  backward {step}: loss={loss.item():.6g}, gate={model.z_gate.item():.4g}, proj={proj:.4g}, predictor={pred:.4g}")
        if step == 0:
            optim.step()
    model.eval()
    with torch.no_grad():
        out = model.sample_actions(torch.device("cpu"), obs, noise=noise.clone(), num_steps=2)
        assert out.shape == (1, 50, 32) and torch.isfinite(out).all()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            save_model(model, str(path / "model.safetensors"))
            meta = io.build_sparsh_metadata(model)
            assert meta["tactile_input_hw"] == [448, 256]
            expect_rejected(lambda: io.validate_sparsh_metadata(model, {**meta, "tactile_input_hw": [320, 240]}),
                            "tactile_input_hw")
            expect_rejected(lambda: io.load_checkpoint_with_mode(model, path, mode="resume_sparsh"), "metadata")
            expect_rejected(lambda: io.validate_sparsh_metadata(model, {**meta, "prev_delta_s": 0.2}), "prev_delta_s")
            (path / io.SPARSH_METADATA_FILENAME).write_text(json.dumps(meta))
            model.z_gate.fill_(9)
            for mode in ("resume_sparsh", "inference_sparsh"):
                report = io.load_checkpoint_with_mode(model, path, mode=mode)
                assert report["metadata_validated"] and report["teacher_preserved"]
            restored = model.sample_actions(torch.device("cpu"), obs, noise=noise.clone(), num_steps=2)
            torch.testing.assert_close(restored, out, atol=0, rtol=0)
    print("PASS  checkpoint contract, tied weights and deterministic action reload (1, 50, 32)")


if __name__ == "__main__":
    main()

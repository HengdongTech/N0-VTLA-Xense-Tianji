"""Entry point for VTLA tactile-predictor (v1) PyTorch training.

Monkey-patches n0vtla's ``PI0Pytorch`` class with ``N0VTLAPolicy`` (subclass) so that
upstream ``scripts.train_pytorch.main`` constructs the predictor variant WITHOUT any change to
the base training script or the base model. The predictor path only activates when the config's
model carries ``tactile_predictor_enabled=True`` (a ``N0VTLAConfig``); with the flag off,
``N0VTLAPolicy`` is byte-identical to ``PI0Pytorch``, so running ANY existing config through
this entry is a no-op. ``scripts/gate_c_check.py`` asserts that equivalence.

Usage (single node, 8 GPUs):
    torchrun --nproc_per_node=8 scripts/train_n0vtla.py vtla_tactile_posttrain \
        --exp_name=my_experiment
"""
from __future__ import annotations

import n0vtla.models_pytorch.pi0_pytorch as _pp
from n0vtla.models_pytorch.n0vtla_policy import N0VTLAPolicy

# Patch 1: bind the predictor subclass BEFORE importing the train entry, so
# ``train_pytorch.main`` picks it up at ``n0vtla.models_pytorch.pi0_pytorch.PI0Pytorch(cfg)``.
_pp.PI0Pytorch = N0VTLAPolicy  # type: ignore[misc]

from scripts.train_pytorch import main  # noqa: E402

if __name__ == "__main__":
    main()

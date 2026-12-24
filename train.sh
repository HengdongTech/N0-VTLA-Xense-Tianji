#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$SCRIPT_DIR}"
CONFIG_NAME="${CONFIG_NAME:-vtla_tactile_posttrain}"
EXP_NAME="${EXP_NAME:-tactile_posttrain}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
CHECK_ONLY="${CHECK_ONLY:-0}"

usage() {
  cat <<'EOF'
Usage:
  bash train.sh [additional training arguments]

Environment variables:
  CONFIG_NAME=vtla_tactile_posttrain
  EXP_NAME=tactile_posttrain
  NPROC_PER_NODE=8
  CHECK_ONLY=0
  VTLA_DATASET_PATH=/path/to/dataset
  VTLA_PRETRAINED_CHECKPOINT=/path/to/checkpoint
  SPARSH_TEACHER_CKPT=models/sparsh/best_teacher_backbone.safetensors
  SPARSH_PHASE=phase_a

Examples:
  CHECK_ONLY=1 bash train.sh
  bash train.sh
  EXP_NAME=my_experiment bash train.sh
  EXP_NAME=my_experiment bash train.sh --resume
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

EXTRA_TRAIN_ARGS=("$@")

cd "$REPO_ROOT"

PYTHON_BIN="$(command -v python)"
TORCHRUN_BIN="$(command -v torchrun)"
if [[ -z "$PYTHON_BIN" || -z "$TORCHRUN_BIN" ]]; then
  echo "python or torchrun is unavailable in the active environment" >&2
  exit 1
fi

export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export N0VTLA_DATA_HOME="${N0VTLA_DATA_HOME:-$REPO_ROOT/models}"
export HF_HOME="${HF_HOME:-$N0VTLA_DATA_HOME/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export VTLA_ATTN_IMPL="${VTLA_ATTN_IMPL:-eager}"  # Match the attention implementation used during pretraining.
if [[ "$CONFIG_NAME" == *sparsh* ]]; then
  export VTLA_PREFIX_CACHE="${VTLA_PREFIX_CACHE:-0}"
  export VTLA_PREDICTOR_LR_SCALE="${VTLA_PREDICTOR_LR_SCALE:-1.0}"
else
  export VTLA_PREFIX_CACHE="${VTLA_PREFIX_CACHE:-1}"
  export VTLA_PREDICTOR_LR_SCALE="${VTLA_PREDICTOR_LR_SCALE:-0.1}"
fi

mkdir -p logs
LOG_FILE="logs/${EXP_NAME}.log"

echo "REPO_ROOT=$REPO_ROOT"
echo "CONFIG_NAME=$CONFIG_NAME"
echo "EXP_NAME=$EXP_NAME"
echo "NPROC_PER_NODE=$NPROC_PER_NODE"
echo "PYTHON_BIN=$PYTHON_BIN"
echo "TORCHRUN_BIN=$TORCHRUN_BIN"
echo "HF_HUB_OFFLINE=$HF_HUB_OFFLINE"
echo "VTLA_ATTN_IMPL=$VTLA_ATTN_IMPL"
echo "VTLA_PREFIX_CACHE=$VTLA_PREFIX_CACHE"
echo "VTLA_PREDICTOR_LR_SCALE=$VTLA_PREDICTOR_LR_SCALE"
echo "LOG_FILE=$REPO_ROOT/$LOG_FILE"

"$PYTHON_BIN" - "$CONFIG_NAME" "$NPROC_PER_NODE" "${EXTRA_TRAIN_ARGS[@]}" <<'PY'
import os
import pathlib
import sys

import torch
from transformers import AutoConfig

from n0vtla.training import config as config_module

config_name = sys.argv[1]
required_gpus = int(sys.argv[2])
cfg = config_module.get_config(config_name)

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable in this container")
visible_gpus = torch.cuda.device_count()
if visible_gpus < required_gpus:
    raise SystemExit(f"only {visible_gpus} GPUs are visible; NPROC_PER_NODE={required_gpus}")

checkpoint = pathlib.Path(cfg.pytorch_weight_path or "") / "model.safetensors"
dataset = pathlib.Path(cfg.data.repo_id)
norm = pathlib.Path(cfg.assets_base_dir) / cfg.name / cfg.data.assets.asset_id / "norm_stats.json"
required = [("dataset", dataset), ("norm stats", norm)]
if "--resume" not in sys.argv[3:]:
    required.append(("pretrained checkpoint", checkpoint))
    if getattr(cfg.model, "tactile_encoder_type", None) == "sparsh_vitb16" and os.getenv("SPARSH_PHASE", "").lower() == "phase_b":
        required.append(("Phase A metadata", checkpoint.with_name("sparsh_metadata.json")))
for label, path in required:
    if not path.exists():
        raise SystemExit(f"missing {label}: {path}")

if getattr(getattr(cfg, "model", None), "tactile_encoder_type", "dinov2") == "sparsh_vitb16":
    sparsh_ckpt = pathlib.Path(getattr(cfg.model, "tactile_sparsh_ckpt", "") or "")
    if not sparsh_ckpt.is_file():
        raise SystemExit(f"missing Sparsh Teacher checkpoint: {sparsh_ckpt}")
    from n0vtla.models_pytorch.sparsh_preprocess import compute_file_sha256
    if compute_file_sha256(sparsh_ckpt) != cfg.model.tactile_sparsh_sha256:
        raise SystemExit(f"Teacher SHA256 mismatch: {sparsh_ckpt}")
    print(f"Sparsh Teacher checkpoint OK: {sparsh_ckpt}")
else:
    AutoConfig.from_pretrained("facebook/dinov2-base", local_files_only=True)
    print("DINOv2 cache OK")
PY

if [[ "$CHECK_ONLY" == "1" ]]; then
  echo "CHECK_ONLY=1; all checks passed."
  exit 0
fi

echo "$(date '+%F %T') starting training"
"$TORCHRUN_BIN" \
  --standalone \
  --nnodes=1 \
  --nproc_per_node="$NPROC_PER_NODE" \
  scripts/train_n0vtla.py \
  "$CONFIG_NAME" \
  --exp-name="$EXP_NAME" \
  "${EXTRA_TRAIN_ARGS[@]}" \
  2>&1 | tee "$LOG_FILE"
echo "$(date '+%F %T') training completed"

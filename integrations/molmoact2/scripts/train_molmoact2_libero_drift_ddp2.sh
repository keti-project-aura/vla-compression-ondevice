#!/usr/bin/env bash
# MolmoAct2-LIBERO + Drift (one-step drifting loss, action-dimension grouping).
# 2-GPU DDP (default GPUs 2,3), per-device batch_size=16 => effective batch 32,
# matching the GridSampler comparison recipe (10k steps, eff 32, seed 1000).
# No token pruning: starts from plain allenai/MolmoAct2-LIBERO so the Drift
# effect is isolated against the no-prune baseline/control rows.
# wandb: project=vla-training, artifact upload disabled + WANDB_IGNORE_GLOBS
# (scalars only — no checkpoints/videos/large files reach wandb).
#
# Usage: [MODE=smoke] [STEPS=...] [BATCH_SIZE=...] integrations/molmoact2/scripts/train_molmoact2_libero_drift_ddp2.sh
# Requires HF_TOKEN and WANDB_API_KEY in the environment (never hardcoded here).
set -euo pipefail

cd "$(dirname "$0")/.."

: "${HF_TOKEN:?Set HF_TOKEN in the environment}"
: "${WANDB_API_KEY:?Set WANDB_API_KEY in the environment}"

MODE="${MODE:-full}"
STEPS="${STEPS:-10000}"
BATCH_SIZE="${BATCH_SIZE:-16}"
if [[ "${MODE}" == "smoke" ]]; then
  STEPS=20
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}"
export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
export HF_HUB_ENABLE_HF_TRANSFER=0
export WANDB_PROJECT=vla-training
export WANDB_LOG_MODEL=false
export WANDB_DISABLE_CODE=true
export WANDB_IGNORE_GLOBS="*.pt,*.pth,*.ckpt,*.safetensors,*.mp4,*.tar,*.zip,outputs/**,checkpoints/**"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

VENV="${VENV:-$PWD/.venv}"
OUT="${OUTPUT_DIR:-./outputs/lerobot_train_drift/drift_g8_ddp2_bs${BATCH_SIZE}_$(date +%Y%m%d_%H%M%S)}"
# NOTE: do NOT pre-create $OUT — lerobot's cfg.validate() rejects an existing output dir when resume=False.
echo "OUTPUT_DIR=$OUT"
echo "MODE=$MODE STEPS=$STEPS BATCH_SIZE=$BATCH_SIZE CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

"$VENV/bin/accelerate" launch \
  --num_processes=2 \
  --mixed_precision=bf16 \
  --main_process_port=29688 \
  -m lerobot.scripts.lerobot_train \
  --policy.type=molmoact2 \
  --policy.checkpoint_path=allenai/MolmoAct2-LIBERO \
  --policy.use_drifting_loss=true \
  --policy.drifting_gen_per_label=8 \
  --policy.drifting_perdim_loss=true \
  --policy.action_mode=both \
  --policy.chunk_size=10 \
  --policy.n_action_steps=10 \
  --policy.gradient_checkpointing=true \
  --policy.freeze_embedding=true \
  --policy.model_dtype=bfloat16 \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --dataset.repo_id=allenai/MolmoAct2-LIBERO-Dataset \
  --dataset.root=./data/MolmoAct2-LIBERO-Dataset \
  --dataset.revision=main \
  --dataset.image_transforms.enable=true \
  --batch_size="$BATCH_SIZE" \
  --steps="$STEPS" \
  --save_freq=2000 \
  --log_freq=20 \
  --num_workers=8 \
  --prefetch_factor=4 \
  --persistent_workers=true \
  --seed=1000 \
  --eval_freq=-1 \
  --save_checkpoint=true \
  --output_dir="$OUT" \
  --job_name=molmoact2_libero_drift_g8_eff32 \
  --wandb.enable=true \
  --wandb.project=vla-training \
  --wandb.disable_artifact=true

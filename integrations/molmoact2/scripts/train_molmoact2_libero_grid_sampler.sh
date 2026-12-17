#!/usr/bin/env bash
# Fine-tune MolmoAct2-LIBERO with Grid Sampler (GridS) token pruning enabled.
# Mirrors the allenai/MolmoAct2-LIBERO-LeRobot training recipe (see its
# train_config.json) with use_grid_token_sampler=true. The sampler weights are
# randomly initialized; everything else starts from allenai/MolmoAct2-LIBERO.
set -euo pipefail

MODE="${1:-full}"
case "${MODE}" in
  full | smoke) ;;
  *)
    echo "Usage: $0 [full|smoke]" >&2
    exit 2
    ;;
esac

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-${HOME}/.cache/huggingface/lerobot}"

GRID_NUM_TOKENS="${GRID_NUM_TOKENS:-16}"
DATASET_REPO_ID="${DATASET_REPO_ID:-allenai/MolmoAct2-LIBERO-Dataset}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-allenai/MolmoAct2-LIBERO}"
BATCH_SIZE="${BATCH_SIZE:-32}"
SEED="${SEED:-1000}"
NUM_WORKERS="${NUM_WORKERS:-8}"

if [[ "${MODE}" == "smoke" ]]; then
  STEPS="${STEPS:-20}"
  SAVE_FREQ="${SAVE_FREQ:-20}"
  LOG_FREQ="${LOG_FREQ:-5}"
  BATCH_SIZE="${SMOKE_BATCH_SIZE:-8}"
else
  STEPS="${STEPS:-10000}"
  SAVE_FREQ="${SAVE_FREQ:-2000}"
  LOG_FREQ="${LOG_FREQ:-20}"
fi

OUTPUT_DIR="${OUTPUT_DIR:-outputs/train_grid_sampler/${MODE}_$(date +%Y%m%d_%H%M%S)}"

lerobot-train \
  --policy.type=molmoact2 \
  --policy.checkpoint_path="${CHECKPOINT_PATH}" \
  --policy.use_grid_token_sampler=true \
  --policy.grid_token_sampler_num_tokens="${GRID_NUM_TOKENS}" \
  --policy.action_mode=both \
  --policy.chunk_size=10 \
  --policy.n_action_steps=10 \
  --policy.gradient_checkpointing=true \
  --policy.freeze_embedding=true \
  --policy.model_dtype=bfloat16 \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --dataset.revision=main \
  --dataset.image_transforms.enable=true \
  --batch_size="${BATCH_SIZE}" \
  --steps="${STEPS}" \
  --save_freq="${SAVE_FREQ}" \
  --log_freq="${LOG_FREQ}" \
  --num_workers="${NUM_WORKERS}" \
  --seed="${SEED}" \
  --output_dir="${OUTPUT_DIR}" \
  --job_name="molmoact2_libero_grid_sampler_${MODE}" \
  --wandb.enable=false

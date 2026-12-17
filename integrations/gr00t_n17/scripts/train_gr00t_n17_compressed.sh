#!/usr/bin/env bash
# Fine-tune GR00T N1.7 with the two compression settings of this repository.
#
#   VARIANT=fm        original objective (flow matching, 4-step decode), 64 tokens/camera
#   VARIANT=tokens16  input 128x128 -> 16 vision tokens/camera, flow matching
#   VARIANT=drift     one-step drift objective, 64 tokens/camera
#   VARIANT=both      one-step drift objective + 16 tokens/camera
#
# GR00T vision token count is (image_target_size / 32)^2 per camera, so the token
# reduction is set through image_target_size_override (see configuration_groot.py).
#
# Usage:
#   MODEL_PATH=<gr00t_n1_7_checkpoint> DATASET_REPO_ID=<lerobot_dataset> \
#     VARIANT=both bash integrations/gr00t_n17/scripts/train_gr00t_n17_compressed.sh
# DRIFT_VAR_ANCHOR_WEIGHT (default 0 = off) adds weight * (sample_variance - target)^2;
# the SO-101 continued fine-tuning runs used 250 with target 0.024.
set -euo pipefail

: "${MODEL_PATH:?set MODEL_PATH to a GR00T N1.7 LeRobot checkpoint}"
: "${DATASET_REPO_ID:?set DATASET_REPO_ID to a LeRobot dataset}"
VARIANT="${VARIANT:-both}"
STEPS="${STEPS:-10000}"
BATCH_SIZE="${BATCH_SIZE:-32}"
SAVE_FREQ="${SAVE_FREQ:-2000}"
SEED="${SEED:-1000}"
NUM_WORKERS="${NUM_WORKERS:-8}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/train_gr00t_n17_${VARIANT}_$(date +%Y%m%d_%H%M%S)}"

DRIFT=(
  --policy.use_drifting_loss=true
  --policy.num_inference_timesteps=1
  --policy.drifting_gen_per_label=8
  --policy.drifting_perdim_loss=true
  --policy.drifting_variance_anchor_weight="${DRIFT_VAR_ANCHOR_WEIGHT:-0}"
  --policy.drifting_variance_target="${DRIFT_VAR_TARGET:-0.024}"
)
TOKENS16=(--policy.image_target_size_override='[128,128]')

case "${VARIANT}" in
  fm) EXTRA=() ;;
  tokens16) EXTRA=("${TOKENS16[@]}") ;;
  drift) EXTRA=("${DRIFT[@]}") ;;
  both) EXTRA=("${DRIFT[@]}" "${TOKENS16[@]}") ;;
  *) echo "unknown VARIANT=${VARIANT} (fm|tokens16|drift|both)" >&2; exit 2 ;;
esac

lerobot-train \
  --policy.path="${MODEL_PATH}" \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  "${EXTRA[@]}" \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --dataset.image_transforms.enable=true \
  --batch_size="${BATCH_SIZE}" \
  --steps="${STEPS}" \
  --save_freq="${SAVE_FREQ}" \
  --num_workers="${NUM_WORKERS}" \
  --seed="${SEED}" \
  --output_dir="${OUTPUT_DIR}" \
  --job_name="gr00t_n17_${VARIANT}" \
  --wandb.enable=false

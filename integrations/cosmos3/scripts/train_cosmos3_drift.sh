#!/usr/bin/env bash
# Train a one-step Cosmos3-Edge action generator with the drifting objective.
#
# Starting point: a Cosmos3-Edge LeRobot checkpoint fine-tuned with its original
# generator (num_inference_steps=4, classifier-free guidance_scale=3.0). The drift
# run turns it into a one-step generator (num_inference_steps=1). CFG is turned off
# (guidance_scale=1.0) because the generator is trained conditional-only.
#
# Setting used for the SO-101 run: 4 GPUs x batch 1, constant lr 1e-5, 100k steps.
#
# Usage:
#   MODEL_PATH=<cosmos3_4step_cfg_checkpoint> DATASET_REPO_ID=<so101_lerobot_dataset> \
#     bash integrations/cosmos3/scripts/train_cosmos3_drift.sh
set -euo pipefail

: "${MODEL_PATH:?set MODEL_PATH to the 4-step + CFG Cosmos3-Edge checkpoint}"
: "${DATASET_REPO_ID:?set DATASET_REPO_ID to a LeRobot dataset}"
NUM_PROCESSES="${NUM_PROCESSES:-4}"
STEPS="${STEPS:-100000}"
BATCH_SIZE="${BATCH_SIZE:-1}"
SAVE_FREQ="${SAVE_FREQ:-5000}"
SEED="${SEED:-1000}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/train_cosmos3_drift_$(date +%Y%m%d_%H%M%S)}"

LAUNCH=(lerobot-train)
if [ "${NUM_PROCESSES}" -gt 1 ]; then
  LAUNCH=(accelerate launch --multi_gpu --num_processes="${NUM_PROCESSES}" -m lerobot.scripts.lerobot_train)
fi

"${LAUNCH[@]}" \
  --policy.path="${MODEL_PATH}" \
  --policy.use_drifting_loss=true \
  --policy.drifting_gen_per_label=8 \
  --policy.drifting_perdim_loss=true \
  --policy.num_inference_steps=1 \
  --policy.guidance_scale=1.0 \
  --policy.optimizer_lr=1e-5 \
  --policy.scheduler_decay_lr=1e-5 \
  --policy.scheduler_warmup_steps=0 \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --batch_size="${BATCH_SIZE}" \
  --steps="${STEPS}" \
  --save_freq="${SAVE_FREQ}" \
  --seed="${SEED}" \
  --output_dir="${OUTPUT_DIR}" \
  --job_name=cosmos3_drift \
  --wandb.enable=false

#!/usr/bin/env bash
# [Stage 2] task-FT for a ViT-pruned MolmoAct2 student (see scripts/vit_prune_molmoact2/TRAINING.md).
# Full recipe: prune+warm-start -> embed-KD (scripts/vit_prune_molmoact2/kd_train_vit.py)
#   -> assemble (build_vit_snr.py / build_vit_width.py) -> THIS script -> eval.
# CHECKPOINT_PATH must point to the ASSEMBLED pruned student (HF-format dir or hub repo,
# e.g. <hf_user>/MolmoAct2-LIBERO-ViT10L before FT, or a local student_snr10kd dir).
# Validated results (LIBERO 4-suite x 5ep, seed 1000):
#   ViT 25->10L: 96.0% | ViT 25->8L + FFN 4304->2560: 94.0% (teacher 99.0%)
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

DATASET_REPO_ID="${DATASET_REPO_ID:-allenai/MolmoAct2-LIBERO-Dataset}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:?set CHECKPOINT_PATH to the assembled pruned student}"
BATCH_SIZE="${BATCH_SIZE:-32}"
SEED="${SEED:-1000}"
NUM_WORKERS="${NUM_WORKERS:-6}"

if [[ "${MODE}" == "smoke" ]]; then
  STEPS="${STEPS:-20}"
  SAVE_FREQ="${SAVE_FREQ:-20}"
  LOG_FREQ="${LOG_FREQ:-5}"
  BATCH_SIZE="${SMOKE_BATCH_SIZE:-8}"
else
  # 6000 steps @ batch 32 was sufficient for both released configs.
  STEPS="${STEPS:-6000}"
  SAVE_FREQ="${SAVE_FREQ:-6000}"   # single final save; checkpoints carry ~42GB optimizer state
  LOG_FREQ="${LOG_FREQ:-100}"
fi

OUTPUT_DIR="${OUTPUT_DIR:-./lerobot_train_vit_prune/${MODE}_$(date +%Y%m%d_%H%M%S)}"

lerobot-train \
  --policy.type=molmoact2 \
  --policy.checkpoint_path="${CHECKPOINT_PATH}" \
  --policy.device=cuda \
  --policy.action_mode=both \
  --policy.chunk_size=10 \
  --policy.n_action_steps=10 \
  --policy.setup_type="single franka robotic arm in libero" \
  --policy.control_mode="delta end-effector pose" \
  --policy.image_keys='["observation.images.image","observation.images.wrist_image"]' \
  --policy.model_dtype=bfloat16 \
  --policy.num_flow_timesteps=8 \
  --policy.gradient_checkpointing=true \
  --policy.freeze_embedding=true \
  --policy.normalize_gripper=false \
  --policy.enable_knowledge_insulation=false \
  --policy.push_to_hub=false \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --dataset.video_backend=pyav \
  --dataset.image_transforms.enable=true \
  --wandb.enable=false \
  --job_name="vit_prune_ft_${MODE}" \
  --output_dir="${OUTPUT_DIR}" \
  --steps="${STEPS}" \
  --batch_size="${BATCH_SIZE}" \
  --num_workers="${NUM_WORKERS}" \
  --log_freq="${LOG_FREQ}" \
  --eval_freq=-1 \
  --save_checkpoint=true \
  --save_freq="${SAVE_FREQ}" \
  --seed="${SEED}"

# free the ~42GB optimizer state after the final save (weights remain in pretrained_model/)
rm -rf "${OUTPUT_DIR}"/checkpoints/*/training_state

#!/usr/bin/env bash
# MolmoAct2 SO-101 + Drift (+ KeyStone at eval) — compression by replacing the
# action expert's multi-step flow-matching objective with the one-step drifting
# loss, so inference integrates the velocity field ONCE instead of 8-10 times.
#
# SO-101 port of integrations/molmoact2/scripts/train_molmoact2_libero_drift_ddp2.sh (branch
# feat/molmoact2-drift-keystone). The compression side is unchanged (drifting
# loss, G=8, action-dimension grouping); what changes is the embodiment: starts
# from lerobot/MolmoAct2-SO100_101-LeRobot instead of allenai/MolmoAct2-LIBERO,
# and trains on the merged SO-101 corpus with balanced category sampling (see
# integrations/molmoact2/scripts/so101_molmoact2_common.sh).
#
# Compression notes:
#   * use_drifting_loss=true replaces the flow-matching MSE. `num_flow_timesteps`
#     is NOT read on the drift path (the loss expands the batch by
#     drifting_gen_per_label instead), so it stays at the checkpoint's value; the
#     knob that makes the deployed generator one-step is num_inference_steps=1,
#     which is baked into the saved config here.
#   * KeyStone is inference-only and adds no parameters, so it is not a training
#     flag. Enable it at eval with --policy.test_time_samples=8
#     --policy.test_time_clusters=4 (see eval/libero/eval_molmoact2_drift_libero.sh).
#   * No new parameters: the drift-init checkpoint has exactly the
#     MolmoAct2-SO100_101 weights.
#
# Usage:
#   HF_TOKEN=... WANDB_API_KEY=... integrations/molmoact2/scripts/train_molmoact2_so101_drift_ddp2.sh
#   MODE=smoke HF_TOKEN=... integrations/molmoact2/scripts/train_molmoact2_so101_drift_ddp2.sh
#   DATASET_REPO_ID=... DATASET_ROOT=... CATEGORY_META= integrations/molmoact2/scripts/train_molmoact2_so101_drift_ddp2.sh
# See integrations/molmoact2/scripts/so101_molmoact2_common.sh for the full list of overrides.

set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/so101_molmoact2_common.sh"

# Drift hyperparameters — Drift-VLA defaults, validated on MolmoAct2-LIBERO
# (docs/results_drift_keystone_libero.md: 1-step 97.6% vs 10-step FM 97.1%).
DRIFT_GEN_PER_LABEL="${DRIFT_GEN_PER_LABEL:-8}"
DRIFT_PERDIM="${DRIFT_PERDIM:-true}"

JOB_NAME="${JOB_NAME:-molmoact2_so101_drift_g${DRIFT_GEN_PER_LABEL}}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/checkpoints/so101/molmoact2-so101-drift-g${DRIFT_GEN_PER_LABEL}-$(date +%Y%m%d_%H%M%S)}"

launch_so101_training "$JOB_NAME" "$OUTPUT_DIR" \
  --policy.use_drifting_loss=true \
  --policy.drifting_gen_per_label="$DRIFT_GEN_PER_LABEL" \
  --policy.drifting_perdim_loss="$DRIFT_PERDIM" \
  --policy.num_inference_steps=1

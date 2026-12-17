#!/usr/bin/env bash
# MolmoAct2 SO-101 + Drift (+ KeyStone at eval) + Grid Sampler — both compression
# methods stacked.
#
# The two attack different halves of the forward pass and compose without
# interacting:
#
#   Grid Sampler  shortens the VLM prefix   (196 -> K image tokens per camera),
#                 so Vision + LLM get cheaper.
#   Drift         replaces the action expert's multi-step flow-matching objective
#                 with the one-step drifting loss, so the Action Head integrates
#                 once instead of 8-10 times.
#
# On the LIBERO measurements (docs/results_drift_keystone_libero.md) Drift alone
# took the action head from 228.3 -> 26.9 ms and the total from 260.6 -> 56.6 ms,
# leaving Vision (6.9 ms) + LLM (19.2 ms) untouched -- which is exactly the part
# Grid Sampler cuts. Stacking is therefore expected to compound rather than
# overlap.
#
# Accuracy risk is the flip side: on LIBERO each method held parity alone (Drift
# 97.6, GridSampler K=16 97.1, control 97.9) but the combination has not been
# measured on any embodiment. Two simultaneous approximations can interact, and
# the Grid Sampler is the more fragile of the two (K=8 fell to 92.0). Treat this
# variant as the one that most needs its own eval, and compare it against the
# single-method runs, not only against the baseline.
#
# Compression notes:
#   * New parameters: the Grid Sampler's scout MLP + coordinate encoder, randomly
#     initialized. Drift adds none.
#   * `num_flow_timesteps` is NOT read on the drift path; `num_inference_steps=1`
#     is what makes the deployed generator one-step.
#   * KeyStone is inference-only: enable at eval with --policy.test_time_samples=8
#     --policy.test_time_clusters=4.
#
# Usage:
#   HF_TOKEN=... WANDB_API_KEY=... integrations/molmoact2/scripts/train_molmoact2_so101_drift_grid_sampler.sh
#   MODE=smoke HF_TOKEN=... integrations/molmoact2/scripts/train_molmoact2_so101_drift_grid_sampler.sh
#   GRID_NUM_TOKENS=32 HF_TOKEN=... integrations/molmoact2/scripts/train_molmoact2_so101_drift_grid_sampler.sh
# See integrations/molmoact2/scripts/so101_molmoact2_common.sh for the full list of overrides.

set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/so101_molmoact2_common.sh"

DRIFT_GEN_PER_LABEL="${DRIFT_GEN_PER_LABEL:-8}"
DRIFT_PERDIM="${DRIFT_PERDIM:-true}"
GRID_NUM_TOKENS="${GRID_NUM_TOKENS:-16}"
# "original" predicts coordinates from the globally pooled feature map;
# "conv2d_instead_of_global_pool" scores every location and takes the top-K cells. The
# two own different parameters, so a checkpoint is tied to the one it trained with.
VTP_TYPE="${VTP_TYPE:-original}"

JOB_NAME="${JOB_NAME:-molmoact2_so101_drift_g${DRIFT_GEN_PER_LABEL}_grid_k${GRID_NUM_TOKENS}}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/checkpoints/so101/molmoact2-so101-drift-g${DRIFT_GEN_PER_LABEL}-grid-k${GRID_NUM_TOKENS}-$(date +%Y%m%d_%H%M%S)}"

launch_so101_training "$JOB_NAME" "$OUTPUT_DIR" \
  --policy.use_drifting_loss=true \
  --policy.drifting_gen_per_label="$DRIFT_GEN_PER_LABEL" \
  --policy.drifting_perdim_loss="$DRIFT_PERDIM" \
  --policy.num_inference_steps=1 \
  --policy.use_grid_token_sampler=true \
  --policy.grid_token_sampler_num_tokens="$GRID_NUM_TOKENS" \
  --policy.vtp_type="$VTP_TYPE"

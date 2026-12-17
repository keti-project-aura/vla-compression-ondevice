#!/usr/bin/env bash
# Shared setup for the MolmoAct2 SO-101 compression runs (Drift+KeyStone, Grid
# Sampler). Sourced by scripts/train_molmoact2_so101_*.sh -- not executable on
# its own.
#
# Everything here is the SO-101 side of the recipe: the dataset (balanced
# category sampling over the merged corpus), the camera renaming, and the
# embodiment flags. The compression flags live in the per-method scripts.
#
# Overridable via environment:
#   MODE                  full | smoke                 (default full)
#   STEPS SAVE_FREQ LOG_FREQ BATCH_SIZE SEED NUM_WORKERS
#   CUDA_VISIBLE_DEVICES  default 6,7
#   NUM_PROCESSES         DDP world size               (default 2)
#   DATASET_REPO_ID       merged dataset repo id
#   DATASET_ROOT          merged dataset root on disk
#   CATEGORY_META         sidecar written by prepare_so101_category_dataset.py.
#                         EMPTY BY DEFAULT -> balanced category sampling is OFF
#                         and batches are drawn by uniform shuffling. Set it to
#                         the sidecar path to turn the balanced sampler on.
#   CATEGORY_RATIOS       JSON batch ratios, only read when CATEGORY_META is set
#                         (default 6:2:3:1)
#   PRETRAINED_POLICY     starting LeRobot policy      (default lerobot/MolmoAct2-SO100_101-LeRobot)
#   OUTPUT_DIR            checkpoint dir
#   WANDB_ENABLE          true | false                 (default true)
#   SLACK_WEBHOOK_URL     optional, notifications off when unset

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

: "${HF_TOKEN:?Set HF_TOKEN in the environment}"

MODE="${MODE:-full}"
case "$MODE" in
  full | smoke) ;;
  *) echo "MODE must be full or smoke, got '$MODE'" >&2; exit 2 ;;
esac

VENV="${VENV:-$REPO_ROOT/.venv}"
NUM_PROCESSES="${NUM_PROCESSES:-2}"
SEED="${SEED:-1000}"
NUM_WORKERS="${NUM_WORKERS:-8}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-6,7}"

if [[ "$MODE" == "smoke" ]]; then
  STEPS="${STEPS:-20}"
  SAVE_FREQ="${SAVE_FREQ:-20}"
  LOG_FREQ="${LOG_FREQ:-5}"
  BATCH_SIZE="${BATCH_SIZE:-4}"
  WANDB_ENABLE="${WANDB_ENABLE:-false}"
else
  # Matches the validated SO-101 baseline recipe (exp8/9/10): 18k steps at
  # per-device batch 16 on 2 GPUs.
  STEPS="${STEPS:-18000}"
  SAVE_FREQ="${SAVE_FREQ:-3000}"
  LOG_FREQ="${LOG_FREQ:-10}"
  BATCH_SIZE="${BATCH_SIZE:-16}"
  WANDB_ENABLE="${WANDB_ENABLE:-true}"
fi

# ---------------------------------------------------------------- dataset ----
DATASET_REPO_ID="${DATASET_REPO_ID:-<your_so101_dataset>}"
DATASET_ROOT="${DATASET_ROOT:-$REPO_ROOT/merged_datasets/so101/lite-6231}"
# Balanced category sampling is OPT-IN. Default empty => uniform shuffling.
# Turn it on by pointing this at the sidecar from
# prepare_so101_category_dataset.py, e.g.
#   CATEGORY_META=$REPO_ROOT/merged_datasets/so101/lite-6231.category_meta.json
CATEGORY_META="${CATEGORY_META:-}"
DEFAULT_CATEGORY_META="$REPO_ROOT/merged_datasets/so101/lite-6231.category_meta.json"
# Batch mixing ratios A-1(5cm teleop):A-2(5cm dagger):A-3(2cm teleop):A-4(2cm dagger)
DEFAULT_CATEGORY_RATIOS='{"A-1": 6, "A-2": 2, "A-3": 3, "A-4": 1}'
CATEGORY_RATIOS="${CATEGORY_RATIOS:-$DEFAULT_CATEGORY_RATIOS}"

if [[ ! -f "$DATASET_ROOT/meta/info.json" ]]; then
  cat >&2 <<EOF
Merged SO-101 dataset not found at:
  $DATASET_ROOT
Build it first (categories A-1..A-4, batch ratios $CATEGORY_RATIOS):
  HF_TOKEN=... "$VENV/bin/python" scripts/prepare_so101_category_dataset.py \\
      --merged-root "$DATASET_ROOT" --merged-repo-id "$DATASET_REPO_ID" \\
      --ratios '$CATEGORY_RATIOS'
Or point DATASET_REPO_ID / DATASET_ROOT / CATEGORY_META at another SO-101 dataset.
EOF
  exit 1
fi

# Balanced category sampling is OPT-IN (CATEGORY_META unset by default). When on,
# every batch holds a fixed per-category count so the small DAgger categories are
# not drowned out by the large teleop ones. When off, batches follow the merged
# corpus' raw frame proportions via uniform shuffling.
if [[ -n "${CATEGORY_META}" ]]; then
  if [[ ! -f "${CATEGORY_META}" ]]; then
    echo "CATEGORY_META set but not found: ${CATEGORY_META}" >&2
    echo "Build it with scripts/prepare_so101_category_dataset.py, or unset CATEGORY_META." >&2
    exit 1
  fi
  LEROBOT_CATEGORY_RANGES_JSON="$("$VENV/bin/python" -c '
import json, sys
print(json.dumps(json.load(open(sys.argv[1]))["ranges"]))' "$CATEGORY_META")"
  export LEROBOT_CATEGORY_RANGES_JSON
  export LEROBOT_CATEGORY_RATIOS_JSON="$CATEGORY_RATIOS"
  echo "balanced category sampling: ON  ratios=$CATEGORY_RATIOS  meta=$CATEGORY_META"
else
  echo "balanced category sampling: OFF (default) -- uniform shuffling over the merged corpus"
  echo "  enable with: CATEGORY_META=$DEFAULT_CATEGORY_META"
fi

# ------------------------------------------------------------ environment ----
export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-$HF_HOME/lerobot}"
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# wandb: scalars only -- never let checkpoints or videos reach the run.
export WANDB_PROJECT="${WANDB_PROJECT:-vla-training}"
export WANDB_LOG_MODEL=false
export WANDB_DISABLE_CODE=true
export WANDB_IGNORE_GLOBS="*.pt,*.pth,*.ckpt,*.safetensors,*.mp4,*.tar,*.zip,outputs/**,checkpoints/**"
if [[ "$WANDB_ENABLE" == "true" ]]; then
  : "${WANDB_API_KEY:?Set WANDB_API_KEY, or run with WANDB_ENABLE=false}"
fi

notify_slack() {
  local text="$1"
  [[ -n "${SLACK_WEBHOOK_URL:-}" ]] || return 0
  curl -sS -X POST -H 'Content-type: application/json' \
    --data "$("$VENV/bin/python" -c 'import json,sys; print(json.dumps({"text": sys.argv[1]}))' "$text")" \
    "$SLACK_WEBHOOK_URL" >/dev/null || true
}

# The SO-101 embodiment half of the recipe, shared by both compression methods.
# Camera renaming: the recorded corpus uses top/wrist, MolmoAct2 expects
# cam0/cam1.
so101_common_args() {
  cat <<EOF
--dataset.repo_id=$DATASET_REPO_ID
--dataset.root=$DATASET_ROOT
--dataset.video_backend=torchcodec
--dataset.image_transforms.enable=true
--rename_map={"observation.images.top":"observation.images.cam0","observation.images.wrist":"observation.images.cam1"}
--policy.path=${PRETRAINED_POLICY:-lerobot/MolmoAct2-SO100_101-LeRobot}
--policy.device=cuda
--policy.action_mode=both
--policy.setup_type=single SO-101 5-DOF robotic arm with gripper
--policy.control_mode=absolute joint pose
--policy.image_keys=["observation.images.cam0","observation.images.cam1"]
--policy.model_dtype=bfloat16
--policy.gradient_checkpointing=true
--policy.freeze_embedding=true
--policy.normalize_gripper=true
--policy.joint_signs=null
--policy.joint_offsets=null
--policy.enable_knowledge_insulation=false
--policy.train_action_expert_only=false
--policy.enable_lora_vlm=false
--policy.enable_lora_action_expert=false
--policy.expected_max_action_dim=32
--policy.mask_action_dim_padding=true
--policy.optimizer_lr=1e-5
--policy.optimizer_vit_lr=5e-6
--policy.optimizer_action_expert_lr=5e-5
--policy.push_to_hub=false
--steps=$STEPS
--batch_size=$BATCH_SIZE
--num_workers=$NUM_WORKERS
--prefetch_factor=4
--persistent_workers=true
--log_freq=$LOG_FREQ
--eval_freq=-1
--save_checkpoint=true
--save_freq=$SAVE_FREQ
--seed=$SEED
--wandb.enable=$WANDB_ENABLE
--wandb.project=$WANDB_PROJECT
--wandb.disable_artifact=true
EOF
}

# Read newline-separated args into an array without word-splitting values that
# contain spaces (e.g. --policy.setup_type=single SO-101 ...).
read_args_into() {
  local -n _dest="$1"
  _dest=()
  local line
  while IFS= read -r line; do
    [[ -n "$line" ]] && _dest+=("$line")
  done
}

# EXPORT_INIT=1 diverts the run to scripts/export_molmoact2_init_checkpoint.py
# with the identical argument list, so the pushed "compression applied, training
# not started" checkpoint is the step-0 state of this exact recipe rather than a
# separately hand-written config.
export_so101_init_checkpoint() {
  local job_name="$1"
  local output_dir="$2"
  shift 2
  local extra_args=("$@")

  local common_args
  read_args_into common_args < <(so101_common_args)

  : "${INIT_EXPORT_DIR:?Set INIT_EXPORT_DIR when EXPORT_INIT=1}"
  export INIT_EXPORT_DIR
  export INIT_PUSH_REPO_ID="${INIT_PUSH_REPO_ID:-}"

  echo "EXPORT_INIT: writing step-0 checkpoint to $INIT_EXPORT_DIR"
  echo "             push target: ${INIT_PUSH_REPO_ID:-<none>}"
  notify_slack "[$job_name] init 체크포인트(경량화 적용, 학습 전) 생성 시작 → ${INIT_PUSH_REPO_ID:-local only}"

  # CPU export: no GPU needed, and it must not contend with running trainings.
  if CUDA_VISIBLE_DEVICES="" "$VENV/bin/python" scripts/export_molmoact2_init_checkpoint.py \
      "${common_args[@]}" \
      "${extra_args[@]}" \
      --policy.device=cpu \
      --wandb.enable=false \
      --job_name="${job_name}_init" \
      --output_dir="$output_dir"; then
    notify_slack "[$job_name] ✅ init 체크포인트 완료 → ${INIT_PUSH_REPO_ID:+https://huggingface.co/$INIT_PUSH_REPO_ID}${INIT_PUSH_REPO_ID:-$INIT_EXPORT_DIR}"
  else
    local rc=$?
    notify_slack "[$job_name] ❌ init 체크포인트 실패 (exit=$rc)"
    exit "$rc"
  fi
}

launch_so101_training() {
  local job_name="$1"
  local output_dir="$2"

  if [[ "${EXPORT_INIT:-0}" == "1" ]]; then
    export_so101_init_checkpoint "$@"
    return 0
  fi

  shift 2
  local extra_args=("$@")

  local common_args
  read_args_into common_args < <(so101_common_args)

  echo "MODE=$MODE STEPS=$STEPS BATCH_SIZE=$BATCH_SIZE (x$NUM_PROCESSES GPUs) SEED=$SEED"
  echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  echo "DATASET=$DATASET_REPO_ID root=$DATASET_ROOT"
  echo "OUTPUT_DIR=$output_dir"
  printf 'compression args:\n'; printf '  %s\n' "${extra_args[@]}"

  local sampling_desc="uniform shuffling"
  [[ -n "${LEROBOT_CATEGORY_RANGES_JSON:-}" ]] && sampling_desc="balanced categories $CATEGORY_RATIOS"
  notify_slack "[$job_name] 학습 시작 — steps=$STEPS batch=$BATCH_SIZE x${NUM_PROCESSES}GPU, dataset=$DATASET_REPO_ID (sampling: $sampling_desc), out=$output_dir"

  local launch_args=(--num_processes="$NUM_PROCESSES" --mixed_precision=no --dynamo_backend=no
                     --main_process_port="${MAIN_PROCESS_PORT:-0}")
  if (( NUM_PROCESSES > 1 )); then
    launch_args=(--multi_gpu "${launch_args[@]}")
  fi

  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "--- DRY_RUN: command that would be executed ---"
    printf '%q ' "$VENV/bin/accelerate" launch "${launch_args[@]}" "$VENV/bin/lerobot-train" \
      "${common_args[@]}" "${extra_args[@]}" "--job_name=$job_name" "--output_dir=$output_dir"
    echo
    return 0
  fi

  if "$VENV/bin/accelerate" launch \
      "${launch_args[@]}" \
      "$VENV/bin/lerobot-train" \
      "${common_args[@]}" \
      "${extra_args[@]}" \
      --job_name="$job_name" \
      --output_dir="$output_dir"; then
    notify_slack "[$job_name] ✅ 학습 완료 — 체크포인트: $output_dir/checkpoints/last"
  else
    local rc=$?
    notify_slack "[$job_name] ❌ 학습 실패 (exit=$rc) — 로그 확인 필요: $output_dir"
    exit "$rc"
  fi
}

#!/usr/bin/env bash
# LIBERO evaluation for a Drift-trained MolmoAct2 checkpoint (one-step decode).
#
# Same protocol as eval/libero/eval_molmoact2_libero.sh (which it wraps conceptually)
# but defaults to num_inference_steps=1 and exposes the KeyStone test-time
# selector. Comparison-table protocol: N_EPISODES=20 over the 4 suites
# (10 tasks each) = 800 episodes per model.
#
# Usage:
#   POLICY_PATH=/path/to/checkpoints/010000/pretrained_model \
#     eval/libero/eval_molmoact2_drift_libero.sh [full|smoke]
# KeyStone on: KEYSTONE_K=8 (adds --policy.test_time_samples=8, C=4, and
# disables the CUDA-graph path, which the K>1 branch bypasses anyway).
set -euo pipefail

MODE="${1:-full}"
case "${MODE}" in
  full | smoke) ;;
  *)
    echo "Usage: $0 [full|smoke]" >&2
    exit 2
    ;;
esac

export HF_HOME="${HF_HOME:-./hf_home}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

POLICY_PATH="${POLICY_PATH:?Set POLICY_PATH to the drift-trained checkpoint (pretrained_model dir or hub id)}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-1}"
KEYSTONE_K="${KEYSTONE_K:-0}"
KEYSTONE_C="${KEYSTONE_C:-4}"
BATCH_SIZE="${BATCH_SIZE:-1}"
SEED="${SEED:-1000}"
EVAL_SEED="${EVAL_SEED:-1000}"
NUM_STEPS_WAIT="${NUM_STEPS_WAIT:-50}"
MAX_PARALLEL_TASKS="${MAX_PARALLEL_TASKS:-1}"
MODEL_DTYPE="${MODEL_DTYPE:-bfloat16}"
USE_AMP="${USE_AMP:-true}"
USE_ASYNC_ENVS="${USE_ASYNC_ENVS:-false}"
ENABLE_CUDA_GRAPH="${ENABLE_CUDA_GRAPH:-true}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/eval/molmoact2_drift_libero_${MODE}_$(date +%Y%m%d_%H%M%S)}"
JOB_NAME="${JOB_NAME:-molmoact2_drift_libero_${MODE}}"
TASK_IDS="${TASK_IDS:-}"

if [[ "${MODE}" == "smoke" ]]; then
  TASKS="${TASKS:-libero_goal}"
  N_EPISODES="${N_EPISODES:-1}"
  TASK_IDS="${TASK_IDS:-[0]}"
else
  TASKS="${TASKS:-libero_10,libero_goal,libero_object,libero_spatial}"
  N_EPISODES="${N_EPISODES:-20}"
fi

if [[ "${KEYSTONE_K}" -gt 1 ]]; then
  # The K>1 candidate path bypasses the CUDA-graph inference machinery; keep the
  # graph disabled so warmup capture is not wasted on the unused path.
  ENABLE_CUDA_GRAPH=false
fi

mkdir -p "${OUTPUT_DIR}"

eval_args=(
  --policy.path="${POLICY_PATH}"
  --policy.inference_action_mode=continuous
  --policy.num_inference_steps="${NUM_INFERENCE_STEPS}"
  --policy.model_dtype="${MODEL_DTYPE}"
  --policy.use_amp="${USE_AMP}"
  --policy.enable_inference_cuda_graph="${ENABLE_CUDA_GRAPH}"
  --policy.device=cuda
  --policy.per_episode_seed=true
  --policy.eval_seed="${EVAL_SEED}"
  --env.type=libero
  --env.task="${TASKS}"
  --env.camera_name_mapping='{"agentview_image":"image","robot0_eye_in_hand_image":"wrist_image"}'
  --env.max_parallel_tasks="${MAX_PARALLEL_TASKS}"
  --eval.batch_size="${BATCH_SIZE}"
  --eval.n_episodes="${N_EPISODES}"
  --eval.use_async_envs="${USE_ASYNC_ENVS}"
  --seed="${SEED}"
  --job_name="${JOB_NAME}"
  --output_dir="${OUTPUT_DIR}"
)

if [[ "${KEYSTONE_K}" -gt 1 ]]; then
  eval_args+=(
    --policy.test_time_samples="${KEYSTONE_K}"
    --policy.test_time_clusters="${KEYSTONE_C}"
  )
fi

if [[ -n "${TASK_IDS}" ]]; then
  eval_args+=(--env.task_ids="${TASK_IDS}")
fi

echo "HF_HOME=${HF_HOME}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"
echo "POLICY_PATH=${POLICY_PATH}"
echo "MODE=${MODE} TASKS=${TASKS} TASK_IDS=${TASK_IDS:-all} N_EPISODES=${N_EPISODES}"
echo "NUM_INFERENCE_STEPS=${NUM_INFERENCE_STEPS} KEYSTONE_K=${KEYSTONE_K} KEYSTONE_C=${KEYSTONE_C}"
echo "NUM_STEPS_WAIT=${NUM_STEPS_WAIT} USE_ASYNC_ENVS=${USE_ASYNC_ENVS} ENABLE_CUDA_GRAPH=${ENABLE_CUDA_GRAPH}"

run_eval() {
  exec "$@" - "${NUM_STEPS_WAIT}" "${eval_args[@]}" <<'PY'
import functools
import sys

num_steps_wait = int(sys.argv[1])
eval_args = sys.argv[2:]

from lerobot.envs import libero as libero_module

original_init = libero_module.LiberoEnv.__init__


@functools.wraps(original_init)
def patched_init(self, *args, **kwargs):
    kwargs.setdefault("num_steps_wait", num_steps_wait)
    return original_init(self, *args, **kwargs)


libero_module.LiberoEnv.__init__ = patched_init
sys.argv = ["lerobot-eval", *eval_args]

from lerobot.scripts.lerobot_eval import main

main()
PY
}

if command -v uv >/dev/null 2>&1 && [[ -f pyproject.toml ]]; then
  run_eval uv run --locked --extra molmoact2 --extra libero python
fi

run_eval python

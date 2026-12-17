#!/usr/bin/env bash
# Copy this repository's modules and policy overlays into a LeRobot checkout.
#
#   bash integrations/apply_overlay.sh /path/to/lerobot [molmoact2|gr00t_n17|cosmos3|all]
#
# Core modules are installed under the module names the overlays import:
#   vla_compress/token_pruning/grid_sampler.py -> src/lerobot/policies/active_token_sampler.py
#   vla_compress/distill/drift_loss.py         -> src/lerobot/policies/drifting_util.py
# Overlays were developed against LeRobot v0.5.2. Cosmos3 also needs
# integrations/cosmos3/factory_register_cosmos3.patch applied (git apply).
set -euo pipefail

LEROBOT_DIR="${1:?usage: apply_overlay.sh /path/to/lerobot [molmoact2|gr00t_n17|cosmos3|all]}"
TARGET="${2:-all}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
POL="${LEROBOT_DIR}/src/lerobot/policies"

[ -d "${POL}" ] || { echo "not a LeRobot checkout: ${LEROBOT_DIR}" >&2; exit 1; }

install_core() {
  if [ -f "${ROOT}/vla_compress/token_pruning/grid_sampler.py" ]; then
    cp "${ROOT}/vla_compress/token_pruning/grid_sampler.py" "${POL}/active_token_sampler.py"
  fi
  if [ -f "${ROOT}/vla_compress/distill/drift_loss.py" ]; then
    cp "${ROOT}/vla_compress/distill/drift_loss.py" "${POL}/drifting_util.py"
  fi
}

install_overlay() {
  local name="$1"
  local src="${ROOT}/integrations/${name}/overlay"
  [ -d "${src}" ] || { echo "no overlay for ${name}" >&2; return 1; }
  cp -R "${src}/." "${LEROBOT_DIR}/"
  echo "installed overlay: ${name}"
}

install_core
case "${TARGET}" in
  molmoact2 | gr00t_n17 | cosmos3) install_overlay "${TARGET}" ;;
  all)
    for d in "${ROOT}"/integrations/*/overlay; do
      [ -d "${d}" ] && install_overlay "$(basename "$(dirname "${d}")")"
    done
    ;;
  *) echo "unknown target: ${TARGET}" >&2; exit 2 ;;
esac

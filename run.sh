#!/usr/bin/env bash
set -euo pipefail
bundle_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MUJOCO_GL=egl WANDB_MODE=disabled
exec "${REPLAY_ENV_ROOT:-$bundle_dir/.venvs}/microduck_rl/bin/python" "$bundle_dir/tools/replay_microduck_gpu_catalog.py" "$@"

#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
env_root="${REPLAY_ENV_ROOT:-$root/.venvs}"
command -v uv >/dev/null || { echo 'Install uv: https://docs.astral.sh/uv/getting-started/installation/' >&2; exit 1; }
python="$env_root/microduck_rl/bin/python"
if [[ ! -x "$python" ]]; then uv venv --python 3.12 "$env_root/microduck_rl"; fi
uv pip install --python "$python" --no-deps -r "$root/requirements/runtime.txt"
uv pip install --python "$python" --no-deps -e "$root/upstream"
echo 'Installed. Run: bash run.sh walk --seed 42'

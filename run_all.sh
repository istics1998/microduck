#!/usr/bin/env bash
set -euo pipefail
bundle_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
for action in walk getup velstand sitstand pick kick_left kick_right roulade roller crouch; do
 extra=()
 if [[ "$action" == gymnastics ]]; then extra=(--deployment); fi
 bash "$bundle_dir/run.sh" "$action" --seed 42 "${extra[@]}"
done

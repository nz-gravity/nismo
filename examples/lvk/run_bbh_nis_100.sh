#!/usr/bin/env bash
# Run, pause, or check the 100-injection NIS campaign.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cache=${BBH_RUN_ROOT:-"$HOME/bbh-20261106"}
export PYTHONDONTWRITEBYTECODE=1
exec "$cache/.venv/bin/python" "$script_dir/bbh_nis_campaign.py" --cache "$cache" "$@"

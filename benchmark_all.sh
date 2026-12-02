#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PYTHON=${PYTHON:-python}
for model in RRDBCond RRDBExplicitCond BSRNCond RealESRGAN; do
  case "$model" in
    RealESRGAN) config=basicsr/options/test/benchmark_RealESRGAN_x4plus.yml ;;
    *) config=basicsr/options/test/benchmark_${model}_x4.yml ;;
  esac
  [[ -f "$config" ]] || { echo "Missing config: $config" >&2; exit 1; }
  "$PYTHON" -m basicsr.test -opt "$config"
done

#!/usr/bin/env bash
# Fast 1-command bootstrap for a fresh Google Colab runtime
set -euo pipefail

export LC_ALL=en_US.UTF-8
export LANG=en_US.UTF-8
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PROJECT_DIR="${1:-/content/colab-guardian}"
WHEELHOUSE_DIR="${2:-/content/drive/MyDrive/ColabGuardian/wheelhouse}"

echo "[ColabGuardian Bootstrap] Preparing runtime environment..."
mkdir -p "${WHEELHOUSE_DIR}"

if [ -d "${PROJECT_DIR}" ]; then
  pip install -q --no-deps --find-links "${WHEELHOUSE_DIR}" -e "${PROJECT_DIR}"
fi

python3 -m colab_guardian.cli doctor
echo "[ColabGuardian Bootstrap] Runtime ready for seamless auto-resume."

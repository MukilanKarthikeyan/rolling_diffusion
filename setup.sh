#!/usr/bin/env bash
# Set up this repo on a new machine (Linux, NVIDIA GPU). Run from the repo root:  ./setup.sh [--aloha]
# Creates .venv (Python 3.12: toys, audit, profiling). With --aloha also creates .venv311b
# (Python 3.11, MuJoCo 2.3.7: ALOHA sim scripted demos).
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v uv >/dev/null; then
  echo "uv not found. Install it first: https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi

# torch: the default PyPI wheel is right for x86_64 + CUDA 12. On a Jetson AGX Thor (aarch64, CUDA 13)
# use the cu132 index. Override with TORCH_INDEX=... for anything else.
if [ -z "${TORCH_INDEX:-}" ] && [ "$(uname -m)" = "aarch64" ]; then
  TORCH_INDEX=https://download.pytorch.org/whl/cu132
fi

uv venv -q --python 3.12 .venv
if [ -n "${TORCH_INDEX:-}" ]; then
  uv pip install -q -p .venv --index-url "$TORCH_INDEX" torch
else
  uv pip install -q -p .venv torch
fi
uv pip install -q -p .venv numpy matplotlib scipy pandas pyarrow huggingface_hub
.venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

if [ "${1:-}" = "--aloha" ]; then
  # ACT-era versions: under MuJoCo 3.x the end-effector env's mocap weld is soft and the handover drops the cube.
  uv venv -q --python 3.11 .venv311b
  uv pip install -q -p .venv311b "mujoco==2.3.7" "dm_control==1.0.14" "numpy<2" gymnasium
  uv pip install -q -p .venv311b --no-deps gym-aloha
  MUJOCO_GL=egl .venv311b/bin/python -c "import mujoco, dm_control; print('mujoco', mujoco.__version__)"
fi

mkdir -p runs data
echo "Setup done. Next: ./reproduce.sh quick   (see HANDOFF.md)"

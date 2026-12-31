# source this before running anything: keeps caches in the project and renders without a screen
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HF_HOME="$R/data/hf" LIBERO_CONFIG_PATH="$R/data/libero_cfg" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false PYTHONPATH="$R" OMP_NUM_THREADS=2
PY="$HOME/miniforge3/envs/thinkact/bin/python"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

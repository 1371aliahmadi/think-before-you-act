"""First lines of every Kaggle job: install the same versions, set headless rendering, find our code."""
import glob
import os
import subprocess
import sys

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "lerobot[smolvla,libero,training]==0.7.0",
                       "mujoco==3.3.7", "hf_libero==0.1.6"])
CODE = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/tba/sim.py", recursive=True)[0]))
os.makedirs("/tmp/libero", exist_ok=True)
os.environ.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", LIBERO_CONFIG_PATH="/tmp/libero", HF_HOME="/tmp/hf",
                  HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false", PYTHONPATH=CODE, OMP_NUM_THREADS="1")
sys.path.insert(0, CODE)

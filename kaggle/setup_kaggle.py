"""First lines of every Kaggle job: install the same versions, set headless rendering, find our code."""
import glob
import os
import shutil
import subprocess
import sys

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "lerobot[smolvla,libero,training]==0.7.0",
                       "mujoco==3.3.7", "hf_libero==0.1.6"])
print([p for p in glob.glob("/kaggle/input/**", recursive=True)][:40], flush=True)
CODE = "/tmp/code"  # Kaggle may unpack our folder with or without its name, so copy the files to a fixed place
os.makedirs(f"{CODE}/tba", exist_ok=True)
found = glob.glob("/kaggle/input/**/rollout.py", recursive=True)
if found:
    for f in glob.glob(os.path.join(os.path.dirname(found[0]), "*.py")):
        shutil.copy(f, f"{CODE}/tba/")
else:
    shutil.unpack_archive(glob.glob("/kaggle/input/**/tba.zip", recursive=True)[0], f"{CODE}/tba")
os.makedirs("/tmp/libero", exist_ok=True)
os.environ.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", LIBERO_CONFIG_PATH="/tmp/libero", HF_HOME="/tmp/hf",
                  HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false", PYTHONPATH=CODE, OMP_NUM_THREADS="1")
sys.path.insert(0, CODE)

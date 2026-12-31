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

import json
import time

TEST = '''
import json, time, torch
from tba.policy import Policy
from tba.rollout import Episode, ROBOTS, run
from tba.workers import Pool
if __name__ == "__main__":
    p, pool = Policy(), Pool(2)
    eps = [Episode("libero_object", 0, i) for i in range(6)]
    t = time.time(); run(ROBOTS["A"], eps, p, pool); s = (time.time() - t) / 6; pool.close()
    json.dump(dict(gpu=torch.cuda.get_device_name(0), gpus=torch.cuda.device_count(), bf16=torch.cuda.is_bf16_supported(),
                   seconds_per_episode=s, success=[e.success for e in eps], steps=[e.steps for e in eps]),
              open("/kaggle/working/test.json", "w"))
'''
open("/kaggle/working/test_run.py", "w").write(TEST)
subprocess.check_call([sys.executable, "/kaggle/working/test_run.py"])
print(open("/kaggle/working/test.json").read())

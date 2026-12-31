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

# ---- Step 3: ACT and SmolVLA on the demonstrations of ONE task, each on its own GPU, at the same time.
import json
import time

import pandas as pd
from huggingface_hub import snapshot_download

TASK = "put the bowl on the plate"  # libero_goal, task 8
STEPS = 20000
# HuggingFaceVLA/libero has a wrong index (episodes are not in the files it names). lerobot/libero: all 1,693 checked, all right.
DATA, REV = "lerobot/libero", "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4"
folder = snapshot_download(DATA, repo_type="dataset", revision=REV, allow_patterns=["meta/**", "data/**"])
task_id = pd.read_parquet(f"{folder}/meta/tasks.parquet").loc[TASK, "task_index"]
frames = pd.concat([pd.read_parquet(f, columns=["episode_index", "task_index"])
                    for f in glob.glob(f"{folder}/data/**/*.parquet", recursive=True)])
episodes = sorted(int(e) for e in frames[frames.task_index == task_id].episode_index.unique())
print(TASK, len(episodes), "demonstrations", flush=True)
assert episodes

COMMON = [f"--dataset.repo_id={DATA}", f"--dataset.revision={REV}", f"--dataset.episodes={json.dumps(episodes)}", "--seed=0",
          "--policy.push_to_hub=false", "--env_eval_freq=0", "--log_freq=100", "--num_workers=2"]
JOBS = {
    "act": ["--policy.type=act", "--policy.chunk_size=50", "--policy.n_action_steps=10", "--batch_size=8"],
    "smolvla": ["--policy.path=lerobot/smolvla_base", "--batch_size=4", "--policy.empty_cameras=1",
                '--rename_map={"observation.images.image": "observation.images.camera1", '
                '"observation.images.image2": "observation.images.camera2"}'],
}


def launch(name, gpu, steps, save, folder):
    log = open(f"/kaggle/working/{name}_{steps}.log", "w")
    cmd = ["lerobot-train", *COMMON, *JOBS[name], f"--steps={steps}", f"--save_freq={save}", f"--output_dir={folder}/{name}",
           f"--job_name={name}"]
    return subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}, stdout=log, stderr=subprocess.STDOUT)


def both(steps, save, folder):
    start, jobs, minutes = time.time(), {n: launch(n, g, steps, save, folder) for g, n in enumerate(JOBS)}, {}
    while len(minutes) < len(jobs):
        for n, j in jobs.items():
            if n not in minutes and j.poll() is not None:
                minutes[n] = dict(minutes=round((time.time() - start) / 60, 1), exit=j.returncode)
        time.sleep(5)
    print(steps, minutes, flush=True)
    return minutes


short = both(40, 40, "/tmp/short")  # a short try first, so a wrong option costs minutes and not hours
for n in JOBS:
    print(n, open(f"/kaggle/working/{n}_40.log").read()[-2500:], flush=True)
if any(v["exit"] for v in short.values()):
    raise SystemExit("short try failed")
full = both(STEPS, 5000, "/tmp/full")
json.dump(dict(task=TASK, demonstrations=len(episodes), steps=STEPS, **full), open("/kaggle/working/train.json", "w"))
for n in JOBS:  # keep only the last model, without the optimizer
    src = sorted(glob.glob(f"/tmp/full/{n}/checkpoints/[0-9]*"))[-1] + "/pretrained_model"
    shutil.copytree(src, f"/kaggle/working/{n}")

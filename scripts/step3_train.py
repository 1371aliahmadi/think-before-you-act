"""Step 3: train ACT or fine-tune SmolVLA on the demonstrations of ONE task, on the laptop. Uses LeRobot's training program.

python scripts/step3_train.py act|smolvla [STEPS] [FOLDER]
A checkpoint is saved every 2,500 steps; started again, it continues from the last one.
"""
import glob
import json
import os
import subprocess
import sys

import pandas as pd
from huggingface_hub import snapshot_download

TASK = "put the bowl on the plate"  # libero_goal, task 8
DATA, REV = "lerobot/libero", "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4"
JOBS = {
    "act": ["--policy.type=act", "--policy.chunk_size=50", "--policy.n_action_steps=10", "--batch_size=8"],
    "smolvla": ["--policy.path=lerobot/smolvla_base", "--batch_size=4", "--policy.empty_cameras=1",
                '--rename_map={"observation.images.image": "observation.images.camera1", '
                '"observation.images.image2": "observation.images.camera2"}'],
}


def demonstrations():
    """Which episodes of the data set show our task (needs only the files that are already on the disk)."""
    root = snapshot_download(DATA, repo_type="dataset", revision=REV, allow_patterns=["meta/**", "data/**"],
                             cache_dir=f"{os.environ['HF_HOME']}/lerobot/hub")
    task_id = pd.read_parquet(f"{root}/meta/tasks.parquet").loc[TASK, "task_index"]
    frames = pd.concat([pd.read_parquet(f, columns=["episode_index", "task_index"])
                        for f in glob.glob(f"{root}/data/**/*.parquet", recursive=True)])
    return sorted(int(e) for e in frames[frames.task_index == task_id].episode_index.unique())


if __name__ == "__main__":
    name, steps = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    out = sys.argv[3] if len(sys.argv) > 3 else f"runs/step3_{name}"
    program = os.path.join(os.path.dirname(sys.executable), "lerobot-train")
    last = f"{out}/checkpoints/last/pretrained_model"
    if os.path.exists(f"{out}/checkpoints/{steps:06d}/pretrained_model/model.safetensors"):
        sys.exit(print(name, "is already trained"))
    if os.path.exists(f"{last}/train_config.json"):
        cmd = [program, f"--config_path={last}/train_config.json", "--resume=true"]
    else:
        subprocess.run(["rm", "-rf", out])  # only an unfinished start without a checkpoint
        episodes = demonstrations()
        print(TASK, len(episodes), "demonstrations", flush=True)
        cmd = [program, f"--dataset.repo_id={DATA}", f"--dataset.revision={REV}", f"--dataset.episodes={json.dumps(episodes)}", "--seed=0",
               "--policy.push_to_hub=false", "--env_eval_freq=0", "--log_freq=100", "--num_workers=2", *JOBS[name], f"--steps={steps}",
               f"--save_freq={min(2500, steps)}", f"--output_dir={out}", f"--job_name={name}"]
    sys.exit(subprocess.run(cmd).returncode)

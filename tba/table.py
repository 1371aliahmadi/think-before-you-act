"""Raw results as CSV. Saved after every task, so a stopped job continues where it was."""
import os
import subprocess
import time
from itertools import groupby

import pandas as pd

from tba.rollout import run


def machine():
    out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout
    return out.splitlines()[0].strip() if out.strip() else "cpu"


def row(robot, e, **more):
    return dict(robot=robot.name, suite=e.suite, task=e.task_id, init=e.init_id, dx=e.offset[0], dy=e.offset[1], seed=e.seed,
                success=int(e.success), steps=e.steps, looks=e.looks, n=robot.n, every=round(sum(robot.every) / len(robot.every), 2), pick=robot.pick,
                machine=machine(), **more)


def run_table(path, robot, episodes, policy, pool, after=None, **kw):
    """Runs the episodes that are not in the CSV yet. `after(episodes)` can save extra data of one task."""
    key = ["robot", "suite", "task", "init", "dx", "dy", "seed"]
    done = set()
    if os.path.exists(path):
        done = set(pd.read_csv(path)[key].itertuples(index=False, name=None))
    todo = [e for e in episodes if (robot.name, e.suite, e.task_id, e.init_id, *e.offset, e.seed) not in done]
    for (suite, task), group in groupby(sorted(todo, key=lambda e: (e.suite, e.task_id)), lambda e: (e.suite, e.task_id)):
        group, start = list(group), time.time()
        run(robot, group, policy, pool, **kw)
        if after:
            after(group)
        pd.DataFrame([row(robot, e) for e in group]).to_csv(path, mode="a", index=False, header=not os.path.exists(path))
        print(f"{robot.name} {suite} {task}: {sum(e.success for e in group)}/{len(group)} in {time.time() - start:.0f} s", flush=True)

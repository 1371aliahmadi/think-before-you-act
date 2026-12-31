"""Step 7b: the map. Robots B and D, 3 thinking times, 3 object speeds, 2 tasks x 50 starts.

python scripts/step7_run.py tuning     choose the speeds: only a plain robot, 1 suggestion, on tuning starts
python scripts/step7_run.py final7     the map
"""
import json
import os
import sys

import pandas as pd

from tba.load import imagination
from tba.moving import run_moving
from tba.policy import Policy
from tba.rollout import ROBOTS
from tba.starts import starts, task_index
from tba.table import machine
from tba.workers import Pool

THINKING = {"small": dict(D=3, B=2), "middle": dict(D=6, B=4), "large": dict(D=12, B=8)}  # steps of 50 ms per look

if __name__ == "__main__":
    which = sys.argv[1]
    cfg = json.load(open("results/step7_setup.json"))
    motion = pd.read_csv("results/step7_motion.csv")
    motion = {(r.set, r.suite, r.task, r.init, r.dx, r.dy, r.seed): r.angle for r in motion.itertuples()}
    policy, pool, judge, out = Policy(), Pool(4), imagination(), f"results/step7_{which}.csv"
    fields = [(s, t, r) for s in cfg["speeds_cm_s"] for t in THINKING for r in "BD"] if which == "final7" else \
             [(s, t, "B") for s in cfg["speeds_to_try_cm_s"] for t in ("middle",)]
    done = set(pd.read_csv(out)[["speed_cm_s", "thinking", "robot", "suite", "task"]].itertuples(index=False, name=None)) \
        if os.path.exists(out) else set()
    for speed, thinking, name in fields:
        for suite, task in [tuple(t) for t in cfg["tasks"]]:
            if (speed, thinking, name, suite, task) in done:
                continue
            eps, K = starts(which, only=[(suite, task)]), THINKING[thinking][name]
            angles = [motion[(which, e.suite, e.task_id, e.init_id, *e.offset, e.seed)] for e in eps]
            run_moving(ROBOTS[name], K, speed / 100, eps, angles, policy, pool, judge, task_index())
            pd.DataFrame([dict(robot=name, thinking=thinking, steps_per_look=K, speed_cm_s=speed, suite=suite, task=task, init=e.init_id,
                               dx=e.offset[0], dy=e.offset[1], seed=e.seed, success=int(e.success), steps=e.steps, looks=e.looks,
                               machine=machine()) for e in eps]).to_csv(out, mode="a", index=False, header=not os.path.exists(out))
            print(name, thinking, speed, suite, task, sum(e.success for e in eps), "/", len(eps), flush=True)
    pool.close()

"""Step 2b: fix every start position before any other result. Writes results/starts.csv.

LIBERO has 50 start scenes per task. Each set below uses its own scenes, so no scene is shared between practice, tuning and
the final tests. A start = scene + a small extra move of the target object (0 to MOVE_CM in a random direction).
"""
import json

import numpy as np
import pandas as pd

from scripts.step2_screen import move
from tba.sim import LiberoSim

SETS = {  # name: (scenes, starts per task, seed)
    "practice": (range(0, 18), 220, 1),
    "tuning": (range(18, 24), 30, 2),
    "final6": (range(24, 34), 50, 3),   # used only in step 6
    "final7": (range(34, 43), 50, 4),   # used only in step 7
    "final8": (range(43, 50), 50, 5),   # used only in step 8
}

if __name__ == "__main__":
    cfg = json.load(open("results/tasks.json"))
    rows, rejected = [], []
    sims = [LiberoSim(suite, task) for suite, task in cfg["tasks"]]
    for name, (scenes, n, seed) in SETS.items():
        for k, (suite, task) in enumerate(cfg["tasks"]):
            rng = np.random.default_rng([seed, k])
            for i in range(n):
                while True:  # draw again if the moved object overlaps something, falls or tips
                    dx, dy = move(rng, cfg["move_cm"])
                    problem = sims[k].start_problem(scenes[i % len(scenes)], (dx, dy))
                    if not problem:
                        break
                    rejected.append(dict(set=name, suite=suite, task=task, init=scenes[i % len(scenes)], dx=dx, dy=dy, why=problem))
                rows.append(dict(set=name, suite=suite, task=task, init=scenes[i % len(scenes)], dx=dx, dy=dy, seed=i))
    d = pd.DataFrame(rows)
    keys = d.groupby("set").apply(lambda g: set(g.init), include_groups=False)
    names = list(keys.index)
    assert all(not keys[a] & keys[b] for a in names for b in names if a < b), "two sets share a scene"
    d.to_csv("results/starts.csv", index=False)
    pd.DataFrame(rejected).to_csv("results/starts_rejected.csv", index=False)
    print(len(rejected), "draws rejected")
    print(d.groupby(["set", "suite", "task"]).size().unstack(0))

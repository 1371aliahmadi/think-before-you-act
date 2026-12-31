"""Step 2b: fix every start position before any other result. Writes results/starts.csv.

LIBERO has 50 start scenes per task. Each set below uses its own scenes, so no scene is shared between practice, tuning and
the final tests. A start = scene + a small extra move of the target object (0 to MOVE_CM in a random direction).
"""
import json
import multiprocessing as mp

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



def one_task(k):
    """All sets of one task, each start checked in the simulator."""
    cfg = json.load(open("results/tasks.json"))
    (suite, task), rows, rejected = cfg["tasks"][k], [], []
    sim = LiberoSim(suite, task)
    for name, (scenes, n, seed) in SETS.items():
        rng = np.random.default_rng([seed, k])
        for i in range(n):
            scene = scenes[i % len(scenes)]
            while True:  # draw again if the moved object overlaps something, falls or tips
                dx, dy = move(rng, cfg["move_cm"])
                start = dict(set=name, suite=suite, task=task, init=scene, dx=dx, dy=dy)
                problem = sim.start_problem(scene, (dx, dy))
                if not problem:
                    break
                rejected.append(dict(**start, why=problem))
            rows.append(dict(**start, seed=i))
    sim.close()
    return rows, rejected


if __name__ == "__main__":
    names = list(SETS)
    assert all(not set(SETS[a][0]) & set(SETS[b][0]) for a in names for b in names if a < b), "two sets share a scene"
    n_tasks = len(json.load(open("results/tasks.json"))["tasks"])
    with mp.get_context("spawn").Pool(n_tasks) as pool:
        parts = pool.map(one_task, range(n_tasks), chunksize=1)
    d = pd.DataFrame([r for rows, _ in parts for r in rows])
    d.to_csv("results/starts.csv", index=False)
    bad = pd.DataFrame([r for _, rej in parts for r in rej])
    bad.to_csv("results/starts_rejected.csv", index=False)
    print(len(bad), "draws rejected")
    print(d.groupby(["set", "suite", "task"]).size().unstack(0))

"""Step 7d, added AFTER seeing the map, so only a hint: does robot D lose at large thinking time because of the delay or because of its picks?

All with an object that stands still, the 30 tuning starts of the two tasks x 3 noise seeds:
B 8 steps per look | A 12 steps, one suggestion | C 12 steps, random pick of 8 | D 12 steps, world model picks.
A - B = only the longer delay. D - A = only the picking. C - A = only the larger noise of the other suggestions.
"""
import os
from dataclasses import replace

import pandas as pd

from tba.load import imagination
from tba.moving import run_moving
from tba.policy import Policy
from tba.rollout import ROBOTS
from tba.starts import starts, task_index
from tba.stats import bootstrap
from tba.table import machine
from tba.workers import Pool

OUT, TASKS = "results/step7_why.csv", [("libero_goal", 2), ("libero_object", 4)]

if __name__ == "__main__":
    done = set(pd.read_csv(OUT)[["robot", "suite", "task"]].itertuples(index=False, name=None)) if os.path.exists(OUT) else set()
    policy, pool, im = Policy(), Pool(4), imagination()
    for name, K in (("B", 8), ("A", 12), ("C", 12), ("D", 12)):
        for suite, task in TASKS:
            if (name, suite, task) in done:
                continue
            eps = [replace(e, seed=e.seed + 1000 * k, log=[]) for k in range(3) for e in starts("tuning", only=[(suite, task)])]
            run_moving(ROBOTS[name], K, 0, eps, [0.0] * len(eps), policy, pool, im, task_index())
            pd.DataFrame([dict(robot=name, steps_per_look=K, suite=suite, task=task, init=e.init_id, dx=e.offset[0], dy=e.offset[1], seed=e.seed,
                               success=int(e.success), steps=e.steps, machine=machine()) for e in eps]).to_csv(OUT, mode="a", index=False, header=not os.path.exists(OUT))
            print(name, K, suite, task, sum(e.success for e in eps), "/", len(eps), flush=True)
    pool.close()
    x = pd.read_csv(OUT).pivot(index=["suite", "task", "init", "dx", "dy", "seed"], columns="robot", values="success")
    q = x.reset_index()
    start = (q.suite + "_" + q.init.astype(str) + "_" + q.dx.astype(str) + "_" + q.dy.astype(str)).to_numpy()
    rows = [dict(difference=f"{a} - {b}", points=100 * m, low=100 * lo, high=100 * hi)
            for a, b in (("A", "B"), ("D", "A"), ("C", "A"), ("D", "C"), ("D", "B")) for m, lo, hi in [bootstrap(x[a] - x[b], start)]]
    pd.DataFrame(rows).round(1).to_csv("results/step7_why_differences.csv", index=False)
    print(x.mean().round(3).to_string(), "\n", pd.DataFrame(rows).round(1).to_string())

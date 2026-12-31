"""Step 2b: 8 candidate tasks, 30 fresh practice starts each, robot A. Then choose 5 by a rule fixed before this run.

Candidates: from the screening with a moved object (10 tests each), tasks between 20 and 80% where one loose object stands on
the table and is moved to one place.
RULE: keep tasks between 30 and 80%; take the ones closest to 55% (the middle); at most 3 from one suite; equal -> listed first.
"""
import json

import numpy as np
import pandas as pd

from scripts.step2_screen import move
from tba.policy import Policy
from tba.rollout import Episode, ROBOTS
from tba.sim import LiberoSim
from tba.table import run_table
from tba.workers import Pool

CANDIDATES = [("libero_goal", 2), ("libero_goal", 6), ("libero_goal", 8), ("libero_goal", 9), ("libero_object", 3),
              ("libero_object", 4), ("libero_object", 7), ("libero_spatial", 2)]
MOVE_CM, N, OUT = 5.0, 30, "results/step2_confirm.csv"

if __name__ == "__main__":
    eps = []
    for k, (suite, task) in enumerate(CANDIDATES):
        sim, rng, bad = LiberoSim(suite, task), np.random.default_rng([99, k]), 0
        for i in range(N):
            while True:
                off = move(rng, MOVE_CM)
                if not sim.start_problem(i % 18, off):
                    break
                bad += 1
            eps.append(Episode(suite, task, i % 18, off, 5000 + i))
        print(suite, task, sim.language, "| moves:", sim.target, "| rejected draws:", bad, flush=True)
        sim.close()
    policy, pool = Policy(), Pool(4)
    run_table(OUT, ROBOTS["A"], eps, policy, pool)
    pool.close()
    rate = pd.read_csv(OUT).groupby(["suite", "task"]).success.mean()
    chosen = []
    for s, t in sorted(CANDIDATES, key=lambda c: abs(rate[c] - 0.55)):
        if 0.3 <= rate[(s, t)] <= 0.8 and sum(c[0] == s for c in chosen) < 3 and len(chosen) < 5:
            chosen.append([s, t])
    print(rate, chosen)
    assert len(chosen) == 5, "fewer than 5 tasks in range"
    json.dump(dict(tasks=sorted(chosen), move_cm=MOVE_CM), open("results/tasks.json", "w"), indent=1)

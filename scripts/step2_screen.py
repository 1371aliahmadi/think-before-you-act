"""Step 2a: robot A on all 40 LIBERO tasks, to find tasks with room. Uses practice starts only (init 0 to 19).

python scripts/step2_screen.py OFFSET_CM N OUT.csv
"""
import sys

import numpy as np
import pandas as pd

from tba.policy import Policy
from tba.rollout import Episode, ROBOTS
from tba.table import run_table
from tba.workers import Pool

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def move(rng, cm):
    """The target object moves 0 to `cm` centimetres in a random direction. In metres."""
    a, r = rng.uniform(0, 2 * np.pi), rng.uniform(0, cm / 100)
    return (round(float(r * np.cos(a)), 4), round(float(r * np.sin(a)), 4))


if __name__ == "__main__":
    cm, n, out = float(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    rng = np.random.default_rng(0)
    eps = [Episode(s, t, i, move(rng, cm)) for s in SUITES for t in range(10) for i in range(n)]
    policy, pool = Policy(), Pool(4)
    run_table(out, ROBOTS["A"], eps, policy, pool)
    pool.close()
    print(pd.read_csv(out).pivot_table(index="task", columns="suite", values="success").round(2).to_string())

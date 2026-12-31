"""Step 2a: robot A on all 40 LIBERO tasks, to find tasks with room. Starts 0-9 only (these become practice starts)."""
import sys

import pandas as pd

from tba.policy import Policy
from tba.rollout import Episode, ROBOTS, run
from tba.workers import Pool

if __name__ == "__main__":
    offset_cm, n, out = float(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    import numpy as np
    rng = np.random.default_rng(0)

    def move():
        """A random direction, distance 0 to offset_cm, in metres."""
        a, r = rng.uniform(0, 2 * np.pi), rng.uniform(0, offset_cm / 100)
        return (round(float(r * np.cos(a)), 4), round(float(r * np.sin(a)), 4))

    eps = [Episode(s, t, i, move() if offset_cm else (0.0, 0.0)) for s in
           ("libero_spatial", "libero_object", "libero_goal", "libero_10") for t in range(10) for i in range(n)]
    policy, pool = Policy(), Pool(5)
    run(ROBOTS["A"], eps, policy, pool)
    pool.close()
    d = pd.DataFrame([dict(robot="A", suite=e.suite, task=e.task_id, init=e.init_id, dx=e.offset[0], dy=e.offset[1],
                           success=int(e.success), steps=e.steps, machine="laptop RTX 4060") for e in eps])
    d.to_csv(out, index=False)
    print(d.pivot_table(index="task", columns="suite", values="success").round(2).to_string())

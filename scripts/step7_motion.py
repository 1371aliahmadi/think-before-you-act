"""Step 7a: a direction of movement for every start, checked in the simulator without any robot policy."""
import multiprocessing as mp

import numpy as np
import pandas as pd

from tba.sim import LiberoSim
from tba.starts import starts, tasks


def one_task(k):
    suite, task = tasks()[k]
    sim, rows = LiberoSim(suite, task), []
    for name in ("tuning", "final7"):
        rng = np.random.default_rng([7, k, len(name)])
        for e in starts(name, only=[(suite, task)]):
            for draw in range(12):
                angle = round(float(rng.uniform(0, 2 * np.pi)), 4)
                problem = sim.path_problem(e.init_id, e.offset, angle)
                if not problem:
                    break
            rows.append(dict(set=name, suite=suite, task=task, init=e.init_id, dx=e.offset[0], dy=e.offset[1], seed=e.seed,
                             angle=angle, draws=draw + 1, problem=problem))
    sim.close()
    return rows


if __name__ == "__main__":
    with mp.get_context("spawn").Pool(4) as pool:
        d = pd.DataFrame(sum(pool.map(one_task, range(len(tasks())), chunksize=1), []))
    d.to_csv("results/step7_motion.csv", index=False)
    print(d.groupby(["set", "suite", "task"]).agg(starts=("angle", "size"), no_free_path=("problem", lambda p: (p != "").sum()),
                                                  mean_draws=("draws", "mean")).round(2).to_string())

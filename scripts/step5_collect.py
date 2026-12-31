"""Step 5a: practice episodes with robots A and C, successes AND failures. 100 per robot and task = 1,000."""
import os

import numpy as np

from tba.policy import Policy
from tba.rollout import ROBOTS
from tba.starts import starts, task_index, tasks
from tba.table import run_table
from tba.workers import Pool

FOLDER = "data/practice"


def save(robot):
    def after(episodes):
        """One file per robot and task. A step i -> i+1 of the same episode is one training example."""
        rows = [(k, i, x) for k, e in enumerate(episodes) for i, x in enumerate(e.log)]
        e0, none = episodes[0], np.zeros((10, 7), np.float32)
        np.savez(f"{FOLDER}/{robot}_{e0.suite}_{e0.task_id}.npz",
                 features=np.stack([x["features"] for *_, x in rows]), state=np.stack([x["state"] for *_, x in rows]),
                 actions=np.stack([none if x["actions"] is None else x["actions"] for *_, x in rows]),
                 last=np.array([x["actions"] is None for *_, x in rows]), t=np.array([x["t"] for *_, x in rows]),
                 episode=np.array([k for k, *_ in rows]), success=np.array([episodes[k].success for k, *_ in rows]),
                 scene=np.array([episodes[k].init_id for k, *_ in rows]), task=task_index()[(e0.suite, e0.task_id)])
        for e in episodes:
            e.log = []
    return after


if __name__ == "__main__":
    os.makedirs(FOLDER, exist_ok=True)
    policy, pool = Policy(), Pool(4)
    for robot, part in (("A", slice(0, 100)), ("C", slice(100, 200))):
        eps = [e for t in tasks() for e in starts("practice", only=[t])[part]]
        run_table("results/step5_practice.csv", ROBOTS[robot], eps, policy, pool, after=save(robot), record=True)
    pool.close()

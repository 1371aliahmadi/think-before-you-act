"""Step 6a: measured thinking time of the five robots, on tuning starts, laptop only, one simulator, nothing else running.

Checks that B gets the same time per robot step as D (within 5%).
"""
import numpy as np
import pandas as pd

from tba.load import imagination
from tba.policy import Policy
from tba.rollout import ROBOTS, run
from tba.starts import starts, task_index
from tba.table import machine
from tba.workers import Pool

if __name__ == "__main__":
    policy, pool, judge, rows = Policy(), Pool(1), imagination(), []
    for turn in range(2):  # every robot twice, second time in reverse order, so a warm laptop hits all of them
        for name in list(ROBOTS)[::1 if turn == 0 else -1]:
            times, eps = [], starts("tuning")[turn * 3::30]
            run(ROBOTS[name], eps, policy, pool, judge, task_index(), times=times)
            rows += [dict(robot=name, turn=turn, ms=t, machine=machine()) for t in times[3:]]
    pool.close()
    d = pd.DataFrame(rows).round(2)
    d.to_csv("results/step6_time_raw.csv", index=False)
    out = d.groupby("robot").ms.describe(percentiles=[0.05, 0.5, 0.95])[["count", "50%", "5%", "95%"]]
    out["steps_per_look"] = [np.mean(ROBOTS[r].every) for r in out.index]
    out["ms_per_step"] = out["50%"] / out.steps_per_look
    out.round(2).to_csv("results/step6_time.csv")
    print(out.round(2).to_string())
    print("B per step compared with D: %.3f" % (out.ms_per_step["B"] / out.ms_per_step["D"]))

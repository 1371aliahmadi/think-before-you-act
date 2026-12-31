"""Step 6b: the experiment. Five robots x 5 tasks x 50 starts, the same starts for all."""
import sys

from tba.load import imagination
from tba.policy import Policy
from tba.rollout import ROBOTS
from tba.starts import starts, task_index
from tba.table import run_table
from tba.workers import Pool

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "final6"  # "tuning" is allowed for trials
    policy, pool, judge = Policy(), Pool(4), imagination()
    for name in "ABCDE":
        run_table(f"results/step6_{which}.csv", ROBOTS[name], starts(which), policy, pool, judge=judge, task_index=task_index())
    pool.close()

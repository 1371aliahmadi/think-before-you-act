"""Step 8c: A, A steered by the SAC agent, and A after the two LoRA trainings, on the same 50 final starts x 3 noise seeds."""
import os
from dataclasses import replace

import pandas as pd
import torch

from scripts.step8_lora import TASK, add_lora
from scripts.step8_rl import steer_with
from tba.load import imagination
from tba.policy import Policy
from tba.rollout import ROBOTS, run
from tba.sac import SAC
from tba.starts import starts
from tba.stats import bootstrap, wilson
from tba.table import machine
from tba.workers import Pool

TEST = bool(os.environ.get("TEST"))
RUNS, RESULTS = ("runs/test", "runs/test") if TEST else ("runs", "results")
OUT = f"{RESULTS}/step8_final8.csv"

if __name__ == "__main__":
    pool, rows = Pool(4), []
    for name in ("A", "A + SAC noise", "A + LoRA from D", "A + LoRA from A"):
        policy, steer = Policy(), None
        if "SAC" in name:
            agent = SAC(2 * 960 + 8)
            agent.actor.load_state_dict(torch.load(f"{RUNS}/sac_actor.pt", weights_only=True))
            steer = steer_with(agent, imagination(), True)
        if "LoRA" in name:
            lora = add_lora(policy)
            missing = lora.load_state_dict(torch.load(f"{RUNS}/lora_{name[-1]}.pt", weights_only=True), strict=False)
            assert not missing.unexpected_keys
            lora.eval()
        eps = [replace(e, seed=e.seed + 1000 * k, log=[]) for k in range(1 if TEST else 3)
               for e in starts("tuning" if TEST else "final8", n=4 if TEST else None, only=[TASK])]
        run(ROBOTS["A"], eps, policy, pool, steer=steer)
        rows += [dict(robot=name, suite=e.suite, task=e.task_id, init=e.init_id, dx=e.offset[0], dy=e.offset[1], seed=e.seed,
                      success=int(e.success), steps=e.steps, machine=machine()) for e in eps]
        print(name, sum(e.success for e in eps), "/", len(eps), flush=True)
        del policy
        torch.cuda.empty_cache()
    pool.close()
    d = pd.DataFrame(rows)
    d.to_csv(OUT, index=False)
    x = d.pivot(index=["init", "dx", "dy", "seed"], columns="robot", values="success")
    start = x.reset_index().apply(lambda r: f"{r.init}_{r.dx}_{r.dy}", axis=1).to_numpy()  # 3 seeds of one start belong together
    out = []
    for r in x:
        lo, hi = wilson(x[r].sum(), len(x))
        m, dlo, dhi = bootstrap(x[r] - x["A"], start)
        out.append(dict(robot=r, success=x[r].mean(), low=lo, high=hi, minus_A=100 * m, minus_A_low=100 * dlo, minus_A_high=100 * dhi))
    pd.DataFrame(out).round(3).to_csv(f"{RESULTS}/step8_table.csv", index=False)
    print(pd.DataFrame(out).round(3).to_string())

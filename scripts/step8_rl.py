"""Step 8a: SAC chooses SmolVLA's starting noise. One task, practice starts, tested on tuning starts every few rounds.

python scripts/step8_rl.py HOURS
"""
import os
import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import torch

from tba.load import imagination
from tba.policy import Policy
from tba.rollout import ROBOTS, run
from tba.sac import ACT, SAC, SCALE, observation
from tba.starts import starts
from tba.workers import Pool

TASK, PER_ROUND, WARMUP_ROUNDS, BATCH = ("libero_object", 4), 20, 6, 256


def steer_with(agent, im, best):
    def steer(look, noise):
        a, _ = agent.act(observation(look.features, look.state, im), best)
        noise = noise.to(a.device).clone()
        noise[:, 0, :10, :7] = SCALE * a.view(-1, 10, 7)
        return noise
    return torch.no_grad()(steer)


if __name__ == "__main__":
    hours, begin = float(sys.argv[1]), time.time()
    torch.manual_seed(0)
    policy, pool, im, rng = Policy(), Pool(4), imagination(), np.random.default_rng(0)
    agent, train, tune = SAC(2 * 960 + 8), starts("practice", only=[TASK]), starts("tuning", only=[TASK])
    buf = {k: [] for k in ("o", "a", "r", "o2", "done")}
    rows, rounds, best_rate = [], 0, -1
    while time.time() - begin < hours * 3600:
        eps = [replace(train[i], seed=10000 + rounds * PER_ROUND + j, log=[]) for j, i in enumerate(rng.integers(0, len(train), PER_ROUND))]
        warm = rounds < WARMUP_ROUNDS
        run(ROBOTS["A"], eps, policy, pool, record=True, steer=None if warm else steer_with(agent, im, False))
        for e in eps:
            f = torch.from_numpy(np.stack([x["features"] for x in e.log])).cuda()
            o = observation(f, torch.from_numpy(np.stack([x["state"] for x in e.log])).cuda(), im)
            a = torch.from_numpy(np.stack([x["noise"] for x in e.log[:-1]])).cuda().flatten(1) / SCALE
            n = len(a)
            r = torch.zeros(n, device="cuda")
            r[-1] = float(e.success)
            done = torch.zeros(n, device="cuda")
            done[-1] = 1.0
            for k, v in dict(o=o[:-1], a=a.clamp(-0.999, 0.999), r=r, o2=o[1:], done=done).items():
                buf[k].append(v)
        data = {k: torch.cat(v) for k, v in buf.items()}
        info = {}
        if rounds + 1 >= WARMUP_ROUNDS:
            for _ in range(sum(len(e.log) - 1 for e in eps) * 2):  # 2 updates per new look
                i = torch.randint(len(data["r"]), (BATCH,), device="cuda")
                info = agent.update(*(data[k][i] for k in ("o", "a", "r", "o2", "done")))
        rounds += 1
        row = dict(round=rounds, episodes=rounds * PER_ROUND, minutes=round((time.time() - begin) / 60, 1),
                   train_success=np.mean([e.success for e in eps]), **info)
        if rounds == WARMUP_ROUNDS or rounds % 10 == 0:
            test = [replace(e, log=[]) for e in tune]
            run(ROBOTS["A"], test, policy, pool, steer=steer_with(agent, im, True) if rounds > WARMUP_ROUNDS else None)
            row["tuning_success"] = np.mean([e.success for e in test])
            if row["tuning_success"] >= best_rate and rounds > WARMUP_ROUNDS:  # keep the agent that is best on tuning starts
                best_rate = row["tuning_success"]
                torch.save(agent.actor.state_dict(), "runs/sac_actor.pt")
        rows.append(row)
        pd.DataFrame(rows).round(4).to_csv("results/step8_rl_curve.csv", index=False)
        print(row, flush=True)
    pool.close()

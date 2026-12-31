"""Step 1: does it run, how fast, how much memory? Laptop only."""
import json
import platform
import time

import numpy as np
import pandas as pd
import torch

from tba.imagine import Imagination, millions
from tba.policy import Policy
from tba.rollout import Episode, ROBOTS, run
from tba.sim import LiberoSim
from tba.workers import Pool

REPEATS = 60


def ms(f, n=REPEATS):
    out = []
    for i in range(n + 10):
        torch.cuda.synchronize()
        t = time.perf_counter()
        f()
        torch.cuda.synchronize()
        out.append((time.perf_counter() - t) * 1000)
    return np.array(out[10:])  # first 10 are warm-up


if __name__ == "__main__":
    policy, sim = Policy(), LiberoSim("libero_object", 0)
    im = Imagination(5).cuda().eval()
    obs, words = sim.reset(0), sim.language
    print("world model %.1f M, judge %.1f M, direct judge %.1f M" % (millions(im.world), millions(im.judge), millions(im.direct)))
    noise = {n: policy.noise([0], n) for n in (1, 8)}

    def look():
        return policy.look([obs], [words])

    def think(n, pick=None):
        l = look()
        a = policy.suggest(l, noise[n])
        best = 0 if pick is None else int(im.score(pick, l, a[:, :, :10], [0]).argmax())
        return policy.to_robot(a[:, best])

    rows = []
    for name, f in dict(look_only=look, one=lambda: think(1), eight=lambda: think(8), eight_imagine=lambda: think(8, "imagine"),
                        eight_judge=lambda: think(8, "judge")).items():
        t = ms(f)
        rows.append(dict(what=name, median_ms=np.median(t), p5=np.percentile(t, 5), p95=np.percentile(t, 95), n=len(t),
                         machine="laptop RTX 4060"))
        print(rows[-1])
    pd.DataFrame(rows).round(2).to_csv("results/step1_times.csv", index=False)
    print("torch peak MiB", torch.cuda.max_memory_allocated() / 2**20)
    sim.close()

    # 20 episodes, one simulator, one after the other: honest seconds per episode
    pool = Pool(1)
    eps = [Episode("libero_object", 0, i) for i in range(20)]
    start = time.time()
    run(ROBOTS["A"], eps, policy, pool)
    one = (time.time() - start) / 20
    pool.close()
    pool = Pool(5)
    many = [Episode("libero_object", 0, i) for i in range(20)]
    start = time.time()
    run(ROBOTS["A"], many, policy, pool)
    five = (time.time() - start) / 20
    pool.close()
    pd.DataFrame([dict(robot="A", suite=e.suite, task=e.task_id, init=e.init_id, success=int(e.success), steps=e.steps,
                       looks=e.looks, simulators=k, machine="laptop RTX 4060")
                  for k, es in ((1, eps), (5, many)) for e in es]).to_csv("results/step1_episodes.csv", index=False)
    out = dict(seconds_per_episode_1_sim=one, seconds_per_episode_5_sims=five, success_1_sim=np.mean([e.success for e in eps]),
               success_5_sims=np.mean([e.success for e in many]), host=platform.system())
    json.dump(out, open("results/step1_summary.json", "w"), indent=1)
    print(out)

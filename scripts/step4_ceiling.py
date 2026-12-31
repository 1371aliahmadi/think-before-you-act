"""Step 4: can picking help at all? 30 moments x 8 suggestions x 3 tries.

Choose the best suggestion on 2 tries, score it on the 3rd: choosing and scoring on the same tries would count luck as skill.
python scripts/step4_ceiling.py NOISE OUT.csv
"""
import os
import sys

import numpy as np
import pandas as pd

from tba.policy import Policy
from tba.rollout import Episode, ROBOTS, run, seed_of
from tba.starts import starts, tasks
from tba.stats import bootstrap
from tba.table import machine
from tba.workers import Pool

PER_TASK, TRIES = 6, 3


def analyse(d):
    """d: one row per try. Returns the table of robot-independent results."""
    x = d.pivot_table(index=["moment", "suggestion"], columns="try_", values="success").to_numpy().reshape(-1, 8, TRIES)
    rng, best = np.random.default_rng(0), []
    for m in x:  # every try is the scoring try once
        for k in range(TRIES):
            seen = m[:, [j for j in range(TRIES) if j != k]].mean(1)
            top = seen == seen.max()
            best.append(m[top, k].mean())  # several equally good: average over them
    best = np.array(best).reshape(-1, TRIES).mean(1)
    out = {"random suggestion": x.mean((1, 2)), "suggestion 0 (normal noise)": x[:, 0].mean(1), "best of 8, fresh try": best,
           "best of 8, same tries (too good)": x.mean(2).max(1)}
    rows = [dict(what=k, mean=v.mean(), low=bootstrap(v)[1], high=bootstrap(v)[2]) for k, v in out.items()]
    gain = best - out["random suggestion"]
    rows.append(dict(what="gain: best of 8 minus random", mean=gain.mean(), low=bootstrap(gain)[1], high=bootstrap(gain)[2]))
    rows.append(dict(what="moments where the suggestions differ at all", mean=(x.mean(2).max(1) != x.mean(2).min(1)).mean(), low=np.nan, high=np.nan))
    return pd.DataFrame(rows).round(3)


if __name__ == "__main__":
    noise, out = float(sys.argv[1]), sys.argv[2]
    policy, pool, rng = Policy(), Pool(4), np.random.default_rng(4)
    # 1. Reach the moments: robot A runs until a random look between step 20 and 60% of the time limit
    reach = []
    for suite, task in tasks():
        limit = {"libero_10": 520, "libero_goal": 300}.get(suite, 280)
        for e in starts("practice", only=[(suite, task)])[200:220]:  # these 20 are used only here
            e.stop_at = int(rng.integers(2, int(limit * 0.6) // 10 + 1)) * 10
            reach.append(e)
    run(ROBOTS["A"], reach, policy, pool)
    moments = []
    for t in tasks():
        ok = [e for e in reach if (e.suite, e.task_id) == t and e.end_state is not None][:PER_TASK]
        assert len(ok) == PER_TASK, f"{t}: only {len(ok)} moments"
        moments += ok
    # 2. At every moment: 8 suggestions, each continued 3 times with other seeds
    tries, info, keep = [], [], []
    for m, e in enumerate(moments):
        pool.send(0, "restore", e.suite, e.task_id, e.end_state)
        obs, sentence, _ = pool.recv(0)
        look = policy.look([obs], [sentence])
        actions = policy.suggest(look, policy.noise([seed_of(e, e.steps)], 8, noise))
        moves = policy.to_robot(actions)[0, :, :10]
        keep.append(dict(features=look.features[0].cpu().numpy(), state=look.state[0].cpu().numpy(),
                         actions=actions[0, :, :10].cpu().numpy(), task=tasks().index((e.suite, e.task_id))))
        for s in range(8):
            for k in range(TRIES):
                tries.append(Episode(e.suite, e.task_id, e.init_id, e.offset, seed=100000 + 1000 * m + 10 * s + k,
                                     state=e.end_state, first=moves[s]))
                info.append(dict(moment=m, suggestion=s, try_=k, at_step=e.steps, noise=noise))
    run(ROBOTS["A"], tries, policy, pool)
    pool.close()
    d = pd.DataFrame([dict(**i, suite=e.suite, task=e.task_id, init=e.init_id, success=int(e.success), steps=e.steps,
                           machine=machine()) for i, e in zip(info, tries)])
    d.to_csv(out, index=False)
    os.makedirs("runs", exist_ok=True)  # used in step 5: do the judges rank these suggestions correctly?
    np.savez("runs/" + os.path.basename(out).replace(".csv", ".npz"), **{k: np.stack([x[k] for x in keep]) for k in keep[0]})
    table = analyse(d)
    table.to_csv(out.replace(".csv", "_summary.csv"), index=False)
    print(table.to_string())

"""Step 3: ACT and our own fine-tuned SmolVLA on the same 50 test starts (LIBERO's standard starts of one task).

Uses LeRobot's own loading and pre/post-processing, because these two models are not part of the five robots.
python scripts/step3_eval.py NAME FOLDER
"""
import sys

import numpy as np
import pandas as pd
import torch

from tba.stats import wilson
from tba.table import machine
from tba.workers import Pool

SUITE, TASK, EVERY = "libero_goal", 8, 10


def load(folder):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(folder)
    policy = get_policy_class(cfg.type).from_pretrained(folder).cuda().eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=folder)
    return policy, pre, post


@torch.no_grad()
def suggest(policy, pre, post, obs, sentences):
    """Observations of several simulators -> (B, chunk, 7) moves."""
    img = lambda k: torch.from_numpy(np.stack([o[k] for o in obs])).permute(0, 3, 1, 2).float() / 255
    batch = pre({"observation.images.image": img("image"), "observation.images.image2": img("wrist"),
                 "observation.state": torch.from_numpy(np.stack([o["state"] for o in obs])), "task": list(sentences)})
    policy.reset()
    return post(policy.predict_action_chunk(batch)).cpu().numpy()


if __name__ == "__main__":
    name, folder = sys.argv[1:3]
    torch.manual_seed(0)
    model, pool, rows = load(folder), Pool(4), []
    for first in range(0, 50, 4):  # groups of 4 starts, one per simulator
        group = list(range(first, min(first + 4, 50)))
        now = {}
        for w, init in enumerate(group):
            pool.send(w, "reset", SUITE, TASK, init, (0.0, 0.0))
        for w in range(len(group)):
            now[w] = pool.recv(w)
        while now:
            ws = sorted(now)
            moves = suggest(*model, [now[w][0] for w in ws], [now[w][1] for w in ws])[:, :EVERY]
            for w, m in zip(ws, moves):
                pool.send(w, "run", m, False)
            for w in ws:
                obs, success, _, t, _ = pool.recv(w)
                if success or t >= now[w][2]:
                    rows.append(dict(model=name, suite=SUITE, task=TASK, init=group[w], success=int(success), steps=t,
                                     every=EVERY, machine=machine()))
                    del now[w]
                else:
                    now[w] = (obs, *now[w][1:])
    pool.close()
    d = pd.DataFrame(rows).sort_values("init")
    d.to_csv(f"results/step3_{name}.csv", index=False)
    k = d.success.sum()
    print(name, f"{k}/50 = {k / 50:.0%}, 95% interval {wilson(k, 50)[0]:.0%} to {wilson(k, 50)[1]:.0%}")

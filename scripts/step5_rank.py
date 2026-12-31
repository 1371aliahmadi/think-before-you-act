"""Step 5c: do the judges rank the 8 suggestions of ONE moment correctly? Uses the 720 tries of step 4.

A judge can be good at "this episode goes well" and still be useless at "suggestion 3 is better than suggestion 5".
"""
import types

import numpy as np
import pandas as pd
import torch

from tba.load import imagination
from tba.stats import bootstrap

if __name__ == "__main__":
    z = np.load("runs/step4_noise12.npz")
    truth = pd.read_csv("results/step4_noise12.csv").groupby(["moment", "suggestion"]).success.mean().unstack().to_numpy()  # (30, 8)
    im = imagination()
    look = types.SimpleNamespace(features=torch.from_numpy(z["features"]).cuda(), state=torch.from_numpy(z["state"]).cuda())
    actions, rows = torch.from_numpy(z["actions"]).cuda(), []
    mixed = truth.max(1) > truth.min(1)  # moments where the choice matters
    for robot, mode in (("D", "imagine"), ("E", "judge")):
        score = im.score(mode, look, actions, z["task"]).cpu().numpy()
        gain = truth[np.arange(len(truth)), score.argmax(1)] - truth.mean(1)
        pairs = [(np.sign(score[m, i] - score[m, j]) == np.sign(truth[m, i] - truth[m, j])) for m in np.where(mixed)[0]
                 for i in range(8) for j in range(i) if truth[m, i] != truth[m, j]]
        m, lo, hi = bootstrap(gain)
        rows.append(dict(robot=robot, gain_over_random=m, low=lo, high=hi, right_pairs=np.mean(pairs), pairs=len(pairs),
                         moments=len(truth), moments_that_matter=int(mixed.sum()),
                         score_spread_inside=float(torch.sigmoid(torch.tensor(score)).std(1).mean())))
    pd.DataFrame(rows).round(3).to_csv("results/step5_rank.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string())

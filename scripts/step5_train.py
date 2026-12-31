"""Step 5b: train the world model, the judge and the direct judge. Test them on scenes that were not used for training.

python scripts/step5_train.py            trains, writes runs/imagination.pt, results/step5_*.csv
"""
import glob
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from tba.imagine import FEATURES, Imagination, millions
from tba.starts import tasks

VAL_SCENES = (15, 16, 17)  # practice scenes kept away from training
EPOCHS_WORLD, EPOCHS_JUDGE, BATCH = 60, 12, 256


def load():
    """All looks of all practice episodes, on the GPU. Pairs (i, i+1) of one episode are world-model examples."""
    parts = []
    for robot_id, robot in enumerate("AC"):
        for f in sorted(glob.glob(f"data/practice/{robot}_*.npz")):
            z = dict(np.load(f))
            n = len(z["t"])
            z["episode"] = z["episode"] + 10000 * len(parts)
            z["task"] = np.full(n, int(z["task"]))
            z["next"] = np.where(z["last"], -1, np.arange(n) + 1 + sum(len(p["t"]) for p in parts))
            parts.append(z)
    d = {k: torch.from_numpy(np.concatenate([p[k] for p in parts])).cuda() for k in parts[0]}
    d["val"] = torch.isin(d["scene"], torch.tensor(VAL_SCENES, device="cuda"))
    return d


def batches(ids, rng, size=BATCH):
    p = ids[torch.from_numpy(rng.permutation(len(ids))).to(ids.device)]
    return p.split(size)


def auc(score, label):
    """Chance that a success gets a higher score than a failure. 0.5 = guessing."""
    s, y = np.asarray(score, float), np.asarray(label).astype(bool)
    if y.all() or not y.any():
        return np.nan
    r = pd.Series(s).rank().to_numpy()
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def fit(params, loss_of, ids, epochs, lr, check):
    """AdamW with a warm-up and a falling learning rate. Keeps the weights of the best check."""
    params = list(params)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.05)
    steps = epochs * (len(ids) // BATCH + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps + 1, pct_start=0.1)
    rng, best, kept, curve = np.random.default_rng(0), np.inf, None, []
    for epoch in range(epochs):
        total = 0
        for b in batches(ids, rng):
            loss = loss_of(b)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(b)
        value = check()
        curve.append(dict(epoch=epoch, train=total / len(ids), val=value))
        if value < best:
            best, kept = value, [p.detach().clone() for p in params]
    with torch.no_grad():
        for p, k in zip(params, kept):
            p.copy_(k)
    return pd.DataFrame(curve)


if __name__ == "__main__":
    torch.manual_seed(0)
    start, d = time.time(), load()
    im = Imagination(len(tasks())).cuda()
    train, val = torch.where(~d["val"])[0], torch.where(d["val"])[0]
    sample = d["features"][train][::5].float()
    im.mean.copy_(sample.mean((0, 1)))
    im.std.copy_(sample.std((0, 1)) + 1e-3)
    X = lambda i: im.scale(d["features"][i])
    S, A, T, Y = d["state"], d["actions"], d["task"], d["success"].float()
    pair = lambda ids: ids[d["next"][ids] >= 0]
    tr, va = pair(train), pair(val)
    print(f"{len(train)} looks for training, {len(val)} for checking; {len(tr)} and {len(va)} steps", flush=True)

    # ---- world model
    def world_loss(i, actions=None):
        f, s = im.world(X(i), S[i], A[i] if actions is None else actions)
        n = d["next"][i]
        return F.mse_loss(f, X(n)), F.mse_loss(s, S[n])

    @torch.no_grad()
    def world_check(mode="model"):
        im.world.eval()
        out = []
        for b in va.split(512):
            if mode == "nothing changes":
                n = d["next"][b]
                f, s = F.mse_loss(X(b), X(n)), F.mse_loss(S[b], S[n])
            else:
                other = None
                if mode == "shuffled actions":  # actions of another moment of the same task
                    other = A[b].clone()
                    for t in range(len(tasks())):
                        m = torch.where(T[b] == t)[0]
                        other[m] = A[b][m.roll(1 + len(m) // 2)]
                f, s = world_loss(b, other)
            out.append((f.item() * len(b), s.item() * len(b)))
        im.world.train()
        return np.array(out).sum(0) / len(va)

    im.world.train()
    curve = fit(im.world.parameters(), lambda i: sum(world_loss(i)), tr, EPOCHS_WORLD, 3e-4, lambda: world_check().sum())
    curve.to_csv("results/step5_world_curve.csv", index=False)
    im.world.eval()
    checks = pd.DataFrame([dict(prediction=m, image_error=e[0], state_error=e[1]) for m in
                           ("nothing changes", "model", "shuffled actions") for e in [world_check(m)]]).round(4)
    checks.to_csv("results/step5_world_check.csv", index=False)
    print(checks.to_string(), "\nworld model trained", round((time.time() - start) / 60, 1), "min", flush=True)

    # ---- judges
    @torch.no_grad()
    def imagined(i):
        return im.world(X(i), S[i], A[i])

    def judge_loss(i):
        """Half of the time the judge sees an imagined look, because that is what robot D will show it."""
        n = torch.where(d["next"][i] >= 0, d["next"][i], i)
        f, s = X(n), S[n]
        fi, si = imagined(i)
        use = ((torch.rand(len(i), device="cuda") < 0.5) & (d["next"][i] >= 0))
        f, s = torch.where(use[:, None, None], fi, f), torch.where(use[:, None], si, s)
        return F.binary_cross_entropy_with_logits(im.judge(f, s, T[i]), Y[i])

    direct_loss = lambda i: F.binary_cross_entropy_with_logits(im.direct(X(i), S[i], T[i], A[i]), Y[i])

    @torch.no_grad()
    def predict(which):
        im.eval()
        out = []
        for b in va.split(512):
            if which == "judge, real look":
                out.append(im.judge(X(d["next"][b]), S[d["next"][b]], T[b]))
            elif which == "judge, imagined look (robot D)":
                out.append(im.judge(*imagined(b), T[b]))
            else:
                out.append(im.direct(X(b), S[b], T[b], A[b]))
        im.judge.train(), im.direct.train()
        return torch.cat(out)

    bce = lambda w: F.binary_cross_entropy_with_logits(predict(w), Y[va]).item()
    names = ("judge, real look", "judge, imagined look (robot D)", "direct judge (robot E)")
    im.judge.train(), im.direct.train()
    c1 = fit(im.judge.parameters(), judge_loss, tr, EPOCHS_JUDGE, 2e-4, lambda: bce(names[1])).assign(net="judge")
    c2 = fit(im.direct.parameters(), direct_loss, tr, EPOCHS_JUDGE, 2e-4, lambda: bce(names[2])).assign(net="direct judge")
    pd.concat([c1, c2]).to_csv("results/step5_judge_curve.csv", index=False)

    rows, bins, y, t = [], [], Y[va].cpu().numpy(), T[va].cpu().numpy()
    base = np.array([Y[tr][T[tr] == k].mean().item() for k in range(len(tasks()))])[t]
    for w in names:
        p = torch.sigmoid(predict(w)).cpu().numpy()
        cell = np.minimum((p * 10).astype(int), 9)
        ece = sum(abs(p[cell == c].mean() - y[cell == c].mean()) * (cell == c).mean() for c in range(10) if (cell == c).any())
        rows.append(dict(judge=w, auc_inside_tasks=np.nanmean([auc(p[t == k], y[t == k]) for k in range(len(tasks()))]),
                         brier=((p - y) ** 2).mean(), brier_task_average=((base - y) ** 2).mean(), calibration_error=ece))
        bins += [dict(judge=w, bin=c, predicted=p[cell == c].mean(), happened=y[cell == c].mean(), n=int((cell == c).sum()))
                 for c in range(10) if (cell == c).any()]
    pd.DataFrame(rows).round(3).to_csv("results/step5_judge_check.csv", index=False)
    pd.DataFrame(bins).round(3).to_csv("results/step5_calibration.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string())
    torch.save(im.eval().state_dict(), "runs/imagination.pt")
    json.dump(dict(world_millions=millions(im.world), judge_millions=millions(im.judge), direct_millions=millions(im.direct),
                   minutes=round((time.time() - start) / 60, 1), looks=len(d["t"]), steps_train=len(tr), steps_val=len(va)),
              open("results/step5_train.json", "w"), indent=1)

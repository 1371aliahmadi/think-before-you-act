"""Step 7: the world does not wait. While the robot thinks, the arm finishes its old movement and the object keeps moving.

The computer always thinks. Thinking takes K steps of 50 ms, so:
    look at step t  ->  the arm does K more steps of the OLD movement  ->  the new movement is ready at step t + K.
The new movement was planned for step t onwards, so its first K actions are already in the past and are skipped.
"""
import numpy as np
import torch

from tba.rollout import Robot, seed_of
from tba.sim import DUMMY


def imagine_scores(judge, look, old, new, K, task):
    """Robot D: imagine the rest of the old movement and then each new one, until the new one would be replaced.

    old: (B, K, 7) already fixed actions, new: (B, N, 50, 7) suggestions; both normalised. Returns (B, N).
    """
    B, N = new.shape[:2]
    rep = lambda x: x.repeat_interleave(N, 0)
    rounds = -(-2 * K // 10)  # the world model makes jumps of 10 steps
    plan = torch.cat([rep(old), new.flatten(0, 1)[:, K:]], 1)
    f, s = rep(judge.scale(look.features)), rep(look.state)
    with torch.no_grad():
        for r in range(rounds):
            f, s = judge.world(f, s, plan[:, 10 * r:10 * r + 10])
        return judge.judge(f, s, rep(torch.as_tensor(task, device=f.device))).view(B, N)


def run_moving(robot: Robot, K, speed, episodes, angles, policy, pool, judge, task_index):
    """Runs all episodes of one task; a simulator that is finished takes the next episode at once."""
    hold = (torch.tensor(DUMMY, dtype=torch.float32, device=policy.device) - policy.a_mean) / policy.a_std
    waiting = list(range(len(episodes)))[::-1]
    active, now, old = {}, {}, {}  # simulator -> episode, (obs, sentence, max_steps), rest of the old movement

    def start(ws):
        ws = [w for w in ws if waiting]
        for w in ws:
            i = waiting.pop()
            e = active[w] = episodes[i]
            pool.send(w, "reset", e.suite, e.task_id, e.init_id, e.offset)
            pool.send(w, "motion", speed, angles[i])
        for w in ws:
            now[w] = pool.recv(w)
            pool.recv(w)
            old[w] = hold.expand(K, 7)  # nothing planned yet: the arm waits

    start(range(len(pool)))
    while active:
        ws = sorted(active)
        eps = [active[w] for w in ws]
        look = policy.look([now[w][0] for w in ws], [now[w][1] for w in ws])
        new = policy.suggest(look, policy.noise([seed_of(e, e.steps) for e in eps], robot.n, robot.others))
        fixed, best = torch.stack([old[w] for w in ws]), [0] * len(ws)
        if robot.pick == "imagine":
            tasks = [task_index[(e.suite, e.task_id)] for e in eps]
            best = imagine_scores(judge, look, fixed, new, K, tasks).argmax(1).tolist()
        elif robot.pick == "random":
            best = [int(np.random.default_rng(seed_of(e, e.steps, "dice")).integers(robot.n)) for e in eps]
        moves = policy.to_robot(fixed)
        for j, w in enumerate(ws):
            pool.send(w, "run", moves[j], False)
            old[w] = new[j, best[j], K:2 * K]
        finished = []
        for j, w in enumerate(ws):
            obs, eps[j].success, _, eps[j].steps, _ = pool.recv(w)
            eps[j].looks += 1
            now[w] = (obs, *now[w][1:])
            if eps[j].success or eps[j].steps >= now[w][2]:
                del active[w]
                finished.append(w)
        start(finished)
    return episodes

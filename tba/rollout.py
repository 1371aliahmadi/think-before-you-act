"""The five robots and the loop that runs them: look, suggest, choose, move, repeat."""
import time
import zlib
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Robot:
    name: str
    n: int = 1               # suggestions per look
    every: tuple = (10,)     # steps between two looks; (7, 6) means 7, 6, 7, 6, ...
    pick: str = "first"      # first | random | imagine | judge
    others: float = 1.2      # noise size of suggestions 1 to 7


ROBOTS = {
    "A": Robot("A"),
    "B": Robot("B", every=(7, 7, 6)),  # 6.7 steps on average: same time per step as D, from step 1
    "C": Robot("C", n=8, pick="random"),
    "D": Robot("D", n=8, pick="imagine"),
    "E": Robot("E", n=8, pick="judge"),
}


@dataclass
class Episode:
    suite: str
    task_id: int
    init_id: int
    offset: tuple = (0.0, 0.0)
    seed: int = 0
    success: bool = False
    steps: int = 0
    looks: int = 0
    log: list = field(default_factory=list)     # per look: step, features, state, actions
    frames: list = field(default_factory=list)
    state: dict = None                          # start from this saved moment instead of a start scene
    first: np.ndarray = None                    # do these moves first (robot numbers), then let the robot decide
    stop_at: int = None                         # stop at this step (used to reach a moment)
    end_state: dict = None


def seed_of(ep: Episode, t: int, salt: str = "") -> int:
    """The same start and the same step always give the same noise, for every robot."""
    text = f"{ep.suite}|{ep.task_id}|{ep.init_id}|{ep.offset}|{ep.seed}|{t}|{salt}"
    return zlib.crc32(text.encode())


def choose(robot: Robot, look, actions, seeds, judge=None, task_index=None):
    """Which of the N suggestions to do. actions: (B, N, 50, 7), normalised. Returns (B,) indices."""
    if robot.pick == "first":
        return np.zeros(len(actions), dtype=int)
    if robot.pick == "random":
        return np.array([np.random.default_rng(s).integers(robot.n) for s in seeds])
    scores = judge.score(robot.pick, look, actions[:, :, :10], task_index)  # (B, N), higher is better
    return scores.argmax(1).cpu().numpy()


def run(robot: Robot, episodes: list, policy, pool, judge=None, task_index=None, record=False, video=False,
        progress=None, times=None, steer=None, images=False):
    """Run all episodes, several at a time. The world waits while the robot thinks. Fills in the episodes.

    steer: a function (look, noise) -> noise, used by the reinforcement learning of step 8.
    images: also keep the camera images of every look in the log.
    times: a list that receives the ms of every look (only meaningful with one simulator).
    """
    waiting = sorted(range(len(episodes)), key=lambda i: (episodes[i].suite, episodes[i].task_id))[::-1]
    active, now = {}, {}  # worker -> episode; worker -> (obs, sentence, max_steps)

    def start(w):
        if waiting:
            ep = active[w] = episodes[waiting.pop()]
            if ep.state is None:
                pool.send(w, "reset", ep.suite, ep.task_id, ep.init_id, ep.offset)
            else:
                ep.steps = ep.state["t"]
                pool.send(w, "restore", ep.suite, ep.task_id, ep.state)

    for w in range(len(pool)):
        start(w)
    fresh = set(active)
    while active:
        for w in sorted(fresh):
            now[w] = pool.recv(w)
        fresh = set()
        clock = time.perf_counter()
        ws = sorted(active)
        eps = [active[w] for w in ws]
        look = policy.look([now[w][0] for w in ws], [now[w][1] for w in ws])
        noise = policy.noise([seed_of(e, e.steps) for e in eps], robot.n, robot.others)
        if steer:
            noise = steer(look, noise)
        actions = policy.suggest(look, noise)
        tasks = None if task_index is None else [task_index[(e.suite, e.task_id)] for e in eps]
        best = choose(robot, look, actions, [seed_of(e, e.steps, "dice") for e in eps], judge, tasks)
        chosen = actions[range(len(ws)), best]
        moves = policy.to_robot(chosen)
        if times is not None:
            times.append((time.perf_counter() - clock) * 1000)
        for j, w in enumerate(ws):
            if record:
                eps[j].log.append(dict(t=eps[j].steps, features=look.features[j].half().cpu().numpy(),
                                       state=look.state[j].cpu().numpy(), actions=chosen[j, :10].cpu().numpy(),
                                       noise=noise[j, best[j], :10, :7].cpu().numpy()))
                if images:
                    eps[j].log[-1].update(image=now[w][0]["image"], wrist=now[w][0]["wrist"], raw_state=now[w][0]["state"])
            if eps[j].first is not None:
                pool.send(w, "run", eps[j].first, video)
                eps[j].first = None
            else:
                pool.send(w, "run", moves[j][:robot.every[eps[j].looks % len(robot.every)]], video)
        for j, w in enumerate(ws):
            obs, success, _, t, frames = pool.recv(w)
            ep = eps[j]
            ep.success, ep.steps, ep.looks = success, t, ep.looks + 1
            ep.frames += frames
            now[w] = (obs, *now[w][1:])
            if ep.stop_at is not None and t >= ep.stop_at and not success:
                pool.send(w, "save")
                ep.end_state = pool.recv(w)
            if success or t >= now[w][2] or ep.end_state is not None:
                if record:  # one last look, so the world model also sees how episodes end
                    end = policy.look([obs], [now[w][1]])
                    ep.log.append(dict(t=t, features=end.features[0].half().cpu().numpy(),
                                       state=end.state[0].cpu().numpy(), actions=None))
                if progress:
                    progress(ep)
                del active[w]
                start(w)
                if w in active:
                    fresh.add(w)
    return episodes

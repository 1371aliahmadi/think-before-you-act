"""Several LIBERO simulators in parallel processes. SmolVLA stays in the main process and serves all of them."""
import multiprocessing as mp
import traceback


def _worker(pipe, size):
    from tba.sim import LiberoSim

    sims, sim = {}, None
    try:
        while True:
            cmd, args = pipe.recv()
            if cmd == "close":
                break
            if cmd == "reset":  # args: suite, task_id, init_id, offset
                key = args[:2]
                if key not in sims:
                    for old in sims.values():
                        old.close()
                    sims.clear()  # one open simulator per process keeps GPU memory low
                    sims[key] = LiberoSim(*key, size=size)
                sim = sims[key]
                pipe.send((sim.reset(*args[2:]), sim.language, sim.max_steps))
            elif cmd == "run":  # args: list of actions, keep frames?
                actions, keep = args
                frames, success, done_steps = [], False, 0
                for a in actions:
                    obs, success = sim.step(a)
                    done_steps += 1
                    if keep:
                        frames.append(obs["image"])
                    if success or sim.t >= sim.max_steps:
                        break
                pipe.send((obs, success, done_steps, sim.t, frames))
            elif cmd == "motion":  # args: speed, angle
                pipe.send(sim.set_motion(*args))
            elif cmd == "save":
                pipe.send(sim.save())
            elif cmd == "restore":  # args: suite, task_id, saved state
                key = args[:2]
                if key not in sims:
                    for old in sims.values():
                        old.close()
                    sims.clear()
                    sims[key] = LiberoSim(*key, size=size)
                sim = sims[key]
                pipe.send((sim.restore(args[2]), sim.language, sim.max_steps))
    except Exception:  # tell the main process instead of dying silently
        pipe.send(("ERROR", traceback.format_exc()))


class Pool:
    def __init__(self, n, size=256):
        ctx = mp.get_context("spawn")
        self.pipes, self.procs = [], []
        for _ in range(n):
            ours, theirs = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(theirs, size), daemon=True)
            p.start()
            self.pipes.append(ours)
            self.procs.append(p)

    def __len__(self):
        return len(self.pipes)

    def send(self, i, cmd, *args):
        self.pipes[i].send((cmd, args))

    def recv(self, i):
        out = self.pipes[i].recv()
        if isinstance(out, tuple) and isinstance(out[0], str) and out[0] == "ERROR":
            raise RuntimeError(f"simulator {i} failed:\n{out[1]}")
        return out

    def close(self):
        for p in self.pipes:
            p.send(("close", ()))
        for p in self.procs:
            p.join(timeout=20)

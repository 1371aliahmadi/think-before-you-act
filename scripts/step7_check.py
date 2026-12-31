"""Step 7: checks of the moving world. The object really moves at the chosen speed, stays within 5 cm, and stops after a lift."""
import numpy as np
import pandas as pd

from tba.sim import DUMMY, LiberoSim

if __name__ == "__main__":
    m = pd.read_csv("results/step7_motion.csv").query("set == 'tuning'").groupby(["suite", "task"]).head(1)
    for r in m.itertuples():
        sim = LiberoSim(r.suite, r.task)
        sim.reset(r.init, (r.dx, r.dy))
        sim.set_motion(0.02, r.angle)
        adr, xy = sim._target_qpos(), []
        for _ in range(200):
            sim.step(DUMMY)
            xy.append(np.array(sim.env.sim.data.qpos[adr:adr + 2]))
        xy = np.array(xy)
        way = np.linalg.norm(xy - sim.origin[:2], axis=1)
        speed = np.linalg.norm(np.diff(xy, axis=0), axis=1) / 0.05
        print(f"{r.suite} {r.task} {sim.language!r} moves {sim.target}: median speed {100 * np.median(speed):.2f} cm/s, "
              f"largest distance {100 * way.max():.1f} cm", flush=True)
        assert 0.017 < np.median(speed) < 0.023 and way.max() < 0.056
        sim.env.sim.data.qpos[adr + 2] += 0.1  # as if the gripper lifted it
        sim._slide()
        assert sim.carried
        sim.close()

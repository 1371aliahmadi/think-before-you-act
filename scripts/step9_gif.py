"""Step 9: one GIF with robots A, B and D side by side on the same start. Speed of the GIF = time in the simulator.

python scripts/step9_gif.py SUITE TASK ROW     ROW = number of the start inside the tuning set (no final start is shown)
"""
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

from tba.load import imagination
from tba.policy import Policy
from tba.rollout import ROBOTS, run
from tba.starts import starts, task_index
from tba.workers import Pool

NAMES = {"A": "A plain", "B": "B looks again", "D": "D imagines"}

if __name__ == "__main__":
    suite, task, number = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    policy, pool, films = Policy(), Pool(1), {}
    for r in NAMES:
        e = starts("tuning", only=[(suite, task)])[number]
        run(ROBOTS[r], [e], policy, pool, imagination(), task_index(), video=True)
        films[r] = (e.frames, e.success)
        print(r, e.success, e.steps, "steps", e.looks, "looks")
    pool.close()
    longest, frames = max(len(f) for f, _ in films.values()), []
    for t in range(0, longest + 20, 2):  # every 2nd step of 50 ms -> 10 pictures per second
        row = []
        for r, (f, ok) in films.items():
            im = Image.fromarray(f[min(t, len(f) - 1)])
            text = NAMES[r] + ("" if t < len(f) else ": done" if ok else ": failed")
            draw = ImageDraw.Draw(im)
            draw.rectangle([0, 0, 256, 20], fill=(0, 0, 0))
            draw.text((6, 4), text, fill=(255, 255, 255))
            row.append(np.asarray(im))
        frames.append(np.concatenate(row, 1))
    raw = np.stack(frames)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{raw.shape[2]}x{raw.shape[1]}",
                    "-r", "10", "-i", "-", "-vf", "split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse", "results/robots.gif"],
                   input=raw.tobytes(), check=True)

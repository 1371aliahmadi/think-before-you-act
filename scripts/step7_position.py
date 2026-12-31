"""Step 7, a check after the map: where is the sliding object after t seconds, and when do successful robots finish?

The path is a line of 5 cm to each side, so the distance from the start is a zigzag. No simulator needed.
"""
import numpy as np
import pandas as pd


def distance(t, speed, reach=5.0):
    """cm from the start position after t seconds of free sliding."""
    x = (speed * np.asarray(t, float)) % (4 * reach)
    return np.where(x < reach, x, np.where(x < 3 * reach, np.abs(2 * reach - x), 4 * reach - x))


if __name__ == "__main__":
    t = np.arange(0.5, 6.01, 0.5)
    print(pd.DataFrame({"seconds": t, "2 cm/s": distance(t, 2), "4 cm/s": distance(t, 4)}).round(1).to_string(index=False))
    d = pd.read_csv("results/step7_final7.csv").query("success == 1")
    print((d.groupby(["suite", "task", "speed_cm_s"]).steps.describe()[["25%", "50%", "75%"]] * 0.05).round(1).to_string())

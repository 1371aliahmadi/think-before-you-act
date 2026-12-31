"""Step 7c: D minus B in each of the 9 fields, and the trend over all fields together.

The same 100 starts are used in every field, so the bootstrap always draws whole starts (all 9 fields of a start together).
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

THINKING = ["small", "middle", "large"]
KEY = ["suite", "task", "init", "dx", "dy", "seed"]


def differences(d):
    """Array (starts, 3 thinking times, 3 speeds) of D minus B, and the speeds."""
    speeds = sorted(d.speed_cm_s.unique())
    x = d.pivot(index=KEY, columns=["robot", "thinking", "speed_cm_s"], values="success")
    assert x.notna().all().all() and x.shape[1] == 6 * len(speeds)
    return np.array([[x["D"][t][s] - x["B"][t][s] for s in speeds] for t in THINKING]).transpose(2, 0, 1), speeds


def summary(diff):
    """Per field: D - B. Trend: how much D - B changes from the smallest to the largest thinking time or speed (straight line)."""
    m = 100 * diff.mean(0)
    line = np.array([-0.5, 0, 0.5])  # levels -1, 0, 1: end minus start of the fitted line, 3 equally spaced levels
    return dict(fields=m, all_fields=m.mean(), more_thinking=2 * line @ m.mean(1), more_speed=2 * line @ m.mean(0))


def intervals(diff, repeats=10000, seed=0):
    rng, draws = np.random.default_rng(seed), []
    for _ in range(repeats):
        draws.append(summary(diff[rng.integers(0, len(diff), len(diff))]))
    return {k: np.percentile([s[k] for s in draws], [2.5, 97.5], axis=0) for k in draws[0]}


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "results/step7_final7.csv"
    base = path.removesuffix(".csv")
    d = pd.read_csv(path)
    diff, speeds = differences(d)
    s, i = summary(diff), intervals(diff)
    success = d.pivot_table(index=["thinking", "speed_cm_s"], columns="robot", values="success").round(3)
    rows = [dict(thinking=t, speed_cm_s=v, B=success.B[t, v], D=success.D[t, v], D_minus_B=s["fields"][a, b],
                 low=i["fields"][0][a, b], high=i["fields"][1][a, b], tests=len(diff)) for a, t in enumerate(THINKING) for b, v in enumerate(speeds)]
    pd.DataFrame(rows).round(3).to_csv(f"{base}_map.csv", index=False)
    trend = pd.DataFrame([dict(what=k, points=s[k], low=i[k][0], high=i[k][1]) for k in ("all_fields", "more_thinking", "more_speed")]).round(1)
    trend.to_csv(f"{base}_trend.csv", index=False)
    per_task = d.pivot_table(index=["suite", "task", "thinking", "speed_cm_s"], columns="robot", values="success").round(2)
    per_task.to_csv(f"{base}_tasks.csv")
    print(pd.DataFrame(rows).round(3).to_string(), "\n", trend.to_string(), "\n", per_task.to_string())

    fig, ax = plt.subplots(figsize=(7.4, 5))
    im = ax.imshow(s["fields"], cmap="RdBu_r", vmin=-30, vmax=30, origin="lower", aspect="auto")
    for a, t in enumerate(THINKING):
        for b, v in enumerate(speeds):
            ax.text(b, a, f"{s['fields'][a, b]:+.0f}\n[{i['fields'][0][a, b]:.0f}, {i['fields'][1][a, b]:.0f}]\n"
                          f"D {100 * success.D[t, v]:.0f}%, B {100 * success.B[t, v]:.0f}%", ha="center", va="center", fontsize=10,
                    color="white" if abs(s["fields"][a, b]) > 20 else "black")
    ax.set_xticks(range(len(speeds)), [f"{v:g}" for v in speeds])
    ax.set_yticks(range(3), ["small\nD 150 ms, B 100 ms", "middle\nD 300 ms, B 200 ms", "large\nD 600 ms, B 400 ms"])
    ax.set(xlabel="speed of the object (cm/s)", ylabel="thinking time per look", title="D (imagines) minus B (looks again), points, 95% interval")
    ax.spines[:].set_visible(False)
    fig.colorbar(im, label="blue: B better     red: D better")
    fig.savefig(f"{base}.png", dpi=160, bbox_inches="tight")

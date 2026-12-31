"""Step 6c: success with 95% intervals, paired differences, per task, and the figure."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from tba.stats import bootstrap, wilson

NAMES = {"A": "A plain", "B": "B looks again", "C": "C dice", "D": "D imagines", "E": "E judges only"}

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "final6"
    d, time = pd.read_csv(f"results/step6_{which}.csv"), pd.read_csv("results/step6_time.csv", index_col=0)
    keys = ["suite", "task", "init", "dx", "dy", "seed"]
    x = d.pivot(index=keys, columns="robot", values="success")
    assert x.notna().all().all()
    n = len(x)
    main = pd.DataFrame([dict(robot=NAMES[r], success=x[r].mean(), low=wilson(x[r].sum(), n)[0], high=wilson(x[r].sum(), n)[1], tests=n,
                              ms_per_look=time["50%"][r], ms_per_step=time.ms_per_step[r]) for r in x])
    main.round(3).to_csv(f"results/step6_{which}_table.csv", index=False)
    scene = x.reset_index().assign(g=lambda q: q.suite + q.task.astype(str) + "_" + q.init.astype(str)).g.to_numpy()
    rows = []
    for a, b in (("D", "B"), ("D", "E"), ("D", "C"), ("D", "A"), ("B", "A")):
        diff = (x[a] - x[b]).to_numpy()
        m, lo, hi = bootstrap(diff)
        _, glo, ghi = bootstrap(diff, scene)
        rows.append(dict(difference=f"{a} - {b}", points=100 * m, low=100 * lo, high=100 * hi, low_by_scene=100 * glo, high_by_scene=100 * ghi,
                         only_first=int((diff == 1).sum()), only_second=int((diff == -1).sum())))
    pd.DataFrame(rows).round(1).to_csv(f"results/step6_{which}_differences.csv", index=False)
    per_task = d.pivot_table(index=["suite", "task"], columns="robot", values="success").round(2)
    per_task.to_csv(f"results/step6_{which}_tasks.csv")
    print(main.round(3).to_string(), "\n", pd.DataFrame(rows).round(1).to_string(), "\n", per_task.to_string())

    fig, ax = plt.subplots(figsize=(7, 4.2))
    colors = dict(A="#7a7a7a", B="#1f77b4", C="#c9a227", D="#c0392b", E="#7d3c98")
    for r, m in zip(x, main.itertuples()):
        ax.errorbar(m.ms_per_step, 100 * m.success, yerr=[[100 * (m.success - m.low)], [100 * (m.high - m.success)]], fmt="o", ms=8,
                    capsize=4, color=colors[r])
    # C, D and E lie almost above each other, so the names go into a legend with the numbers
    ax.legend([f"{NAMES[r]}: {100 * m.success:.0f}%" for r, m in zip(x, main.itertuples())], frameon=False, loc="center left",
              bbox_to_anchor=(1.01, 0.5))
    ax.set(xlabel="thinking time per robot step (ms, measured on the laptop)", ylabel="success (%)", ylim=(0, 100),
           title=f"Same starts for all robots, {n} tests each, bars: 95% interval")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(f"results/step6_{which}.png", dpi=160, bbox_inches="tight")

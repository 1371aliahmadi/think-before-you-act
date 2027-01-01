"""Step 8d: the learning curves of both SAC runs. Left: success. Right: the critic's value, which should stay below 1."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for f, name, c in (("step8_rl_curve_run1", "run 1", "#d1495b"), ("step8_rl_curve", "run 2 (values cut to 0..1)", "#2f6690")):
    d = pd.read_csv(f"results/{f}.csv")
    t = d.dropna(subset="tuning_success")
    ax[0].plot(t.episodes, 100 * t.tuning_success, "o-", color=c, label=name, ms=4)
    ax[1].plot(d.episodes, d.q, color=c, label=name)
ax[0].set(xlabel="practice episodes", ylabel="success on 30 tuning starts (%)", ylim=(0, 100))
ax[1].axhline(1, color="gray", ls="--", lw=1)
ax[1].text(2420, 1.15, "highest possible reward", color="gray", fontsize=8, ha="right")
ax[1].set(xlabel="practice episodes", ylabel="value (log scale)", yscale="log")
ax[0].legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 0.12), fontsize=8)
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("results/step8_rl_curves.png", dpi=150)

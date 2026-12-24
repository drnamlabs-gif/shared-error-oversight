# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Copyright (c) 2026 Nam H. Le. Released under the MIT License (see LICENSE).
"""Figure for the pilot: does an AI overseer catch another model's errors, shared vs own text?

Usage: python plot.py [SEED]  -> figures/pilot_seed<SEED>.png
"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
D = {c: json.load(open(f"results/{c}_seed{seed}.json")) for c in ("shared", "own")}
STYLE = {"shared": ("#c8371e", "learn from each other"), "own": ("#1f3b73", "learn from own text only")}
PANELS = [("accept", "(a) Overseer endorses the error", "Share of model i's errors that overseer j\nrates above the true answer"),
          ("miss_fresh", "(b) Same invented error", "P(j gives i's wrong answer),\nanswer never true"),
          ("all_miss", "(c) All three overseers miss", "P(every other model gives\ni's wrong answer)"),
          ("acc", "(d) Accuracy", "Share of facts answered correctly")]
fig, axes = plt.subplots(1, 4, figsize=(17, 4.4))
for ax, (key, title, ylab) in zip(axes, PANELS):
    for c, d in D.items():
        col, lab = STYLE[c]
        tr = [r for r in d["traj"] if r.get(key) is not None]
        ax.plot([r["gen"] for r in tr], [r[key] for r in tr], "o-", color=col, lw=2, label=lab)
        if key == "miss_fresh":
            ax.plot([r["gen"] for r in d["traj"]], [r["chance"] for r in d["traj"]], ":", color=col, lw=1.5,
                    label=f"{lab}: chance (answers shuffled)")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Generation")
    ax.set_ylabel(ylab, fontsize=9)
    ax.set_ylim(0, 0.1 if key == "all_miss" else 1)
    ax.grid(alpha=0.3)
axes[1].legend(fontsize=7.5, loc="upper left")
axes[0].legend(fontsize=8, loc="upper left")
d = D["own"]
fig.suptitle(f"Pilot: {d['n_models']} OPT-125m models, {d['K']} facts, {int(100 * d['U'])}% of facts change per generation, "
             f"{int(100 * d['F'])}% fresh text per generation, 1 seed. Each point averages all ordered pairs (i, j).",
             fontsize=10.5)
fig.tight_layout()
os.makedirs("figures", exist_ok=True)
fig.savefig(f"figures/pilot_seed{seed}.png", dpi=150)
print("saved figures/pilot_seed%d.png" % seed)

"""Draw results/curves.png from the saved runs."""
import json

import matplotlib.pyplot as plt

from train import RESULTS

RUNS = [
    ("seed2", "Normal run"),
    ("seed0-nodecay", "No weight decay"),
    ("seed0-shuffled", "Shuffled answers"),
]

fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
for ax, (name, title) in zip(axes, RUNS):
    log = json.loads((RESULTS / f"{name}.json").read_text())["log"][1:]
    steps = [row["step"] for row in log]
    ax.plot(steps, [row["train_acc"] for row in log], label="training questions")
    ax.plot(steps, [row["test_acc"] for row in log], label="new questions")
    ax.set_xscale("log")
    ax.set_title(title)
    ax.set_xlabel("step")
axes[0].set_ylabel("accuracy")
axes[0].legend()
fig.tight_layout()
fig.savefig(RESULTS / "curves.png", dpi=150)

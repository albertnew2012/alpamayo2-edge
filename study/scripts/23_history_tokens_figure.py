"""Session 3 (doc 10): a picture of how the 20 history poses become 57 tokens. CPU only, seconds.

    python study/scripts/23_history_tokens_figure.py

Uses the README sample (cached) and the repository's own DeltaTrajectoryTokenizer.
Writes study/outputs/history_tokens.png.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import OUT, example, load_sample  # noqa: E402

from alpamayo2_edge.models.delta_tokenizer import DeltaTrajectoryTokenizer  # noqa: E402

data = load_sample(**example())
xyz = data["ego_history_xyz"].reshape(20, 3).float()
tokenizer = DeltaTrajectoryTokenizer(pad_origin_at_beginning=False)  # as the checkpoint config: +-4/+-4/+-10 m, 1000 bins
bins = tokenizer.encode(xyz[None, :1], None, xyz[None], data["ego_history_rot"].reshape(1, 20, 3, 3))[0].numpy()
steps = (xyz[1:] - xyz[:-1]).numpy()
print("57 bins:", bins.tolist())

fig = plt.figure(figsize=(17, 10))
grid = fig.add_gridspec(3, 1, height_ratios=[1.1, 0.9, 1.5], hspace=0.45)

# 1. the 20 positions and the 19 steps between them
ax = fig.add_subplot(grid[0])
ax.plot(xyz[:, 0], xyz[:, 1], "-", color="#cccccc", zorder=1)
ax.scatter(xyz[:, 0], xyz[:, 1], s=40, color="#2a78d6", zorder=3)
for i in (0, 1, 2, 19):
    ax.annotate(f"pose {i}\n{xyz[i, 0]:.2f} m", (xyz[i, 0], xyz[i, 1]), xytext=(0, 14), textcoords="offset points",
                ha="center", fontsize=9)
for i in (0, 1, 2):
    ax.annotate("", xy=(xyz[i + 1, 0], -0.03), xytext=(xyz[i, 0], -0.03),
                arrowprops=dict(arrowstyle="->", color="#eb6834", lw=2))
    ax.text((xyz[i, 0] + xyz[i + 1, 0]) / 2, -0.06, f"step {i + 1}\n+{steps[i, 0]:.3f} m", ha="center", va="top",
            fontsize=8, color="#eb6834")
ax.set_ylim(-0.12, 0.09)
ax.set_xlabel("x (m, forward); 0 = where the car is now")
ax.set_yticks([])
ax.set_title("1. The last 1.9 s: 20 positions, one every 0.1 s (blue). What gets written down is the 19 STEPS between "
             "them (orange): how far the car moved each 0.1 s", fontsize=11, loc="left")

# 2. one number -> one word: the ruler
ax = fig.add_subplot(grid[1])
ax.set_xlim(-4.3, 4.3)
ax.set_ylim(-1, 1.6)
ax.axhline(0, color="k", lw=1)
for value, word in ((-4, 0), (-2, 250), (0, 500), (2, 750), (4, 999)):
    ax.plot([value, value], [-0.12, 0.12], "k-")
    ax.text(value, -0.35, f"{value:+d} m", ha="center", fontsize=9)
    ax.text(value, 0.3, f"<i{word}>", ha="center", fontsize=9, color="#52514e")
ax.plot([steps[0, 0]], [0], "o", color="#eb6834", ms=10)
ax.annotate(f"step 1 forward = {steps[0, 0]:.3f} m  ->  word <i{bins[0]}>", (steps[0, 0], 0), xytext=(steps[0, 0], 1.05),
            ha="center", fontsize=11, color="#eb6834", arrowprops=dict(arrowstyle="->", color="#eb6834"))
ax.text(-4.25, 1.35, "2. A dictionary of 1,000 number-words, <i0> ... <i999>, spread evenly from -4 m to +4 m (8 mm apart). "
        "Each number is rounded to the nearest word.", fontsize=11)
ax.axis("off")

# 3. the sentence: 19 steps x 3 numbers = 57 words
ax = fig.add_subplot(grid[2])
ax.set_xlim(0, 19)
ax.set_ylim(-0.6, 3.9)
ax.axis("off")
ax.text(0, 3.6, "3. The sentence the model reads: each step is 3 numbers (forward, sideways, up), each number is one word.  "
        "19 steps x 3 = 57 words, in this order:", fontsize=11)
for s in range(19):
    for k, (name, color) in enumerate((("fwd", "#2a78d6"), ("side", "#1baf7a"), ("up", "#8a4fbf"))):
        y = 2.4 - k * 0.8
        ax.add_patch(plt.Rectangle((s + 0.05, y), 0.9, 0.62, facecolor=color, alpha=0.18, edgecolor=color))
        ax.text(s + 0.5, y + 0.31, f"<i{bins[3 * s + k]}>", ha="center", va="center", fontsize=7.2)
    ax.text(s + 0.5, -0.05, f"step {s + 1}", ha="center", fontsize=7.5)
for k, name in enumerate(("forward", "sideways", "up")):
    ax.text(-0.1, 2.71 - k * 0.8, name, ha="right", va="center", fontsize=9)
ax.text(0, -0.55, "Read left to right, top to bottom within a step: <i583> <i499> <i500> <i584> <i499> <i500> ... "
        "Forward climbs 583 -> 595: the car was speeding up. Sideways and up stay ~500 = 0 m: straight and flat.",
        fontsize=10)
fig.suptitle("How 20 history poses become 57 tokens (README sample)", fontsize=13)
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "history_tokens.png", dpi=90, bbox_inches="tight")
print("wrote", OUT / "history_tokens.png")

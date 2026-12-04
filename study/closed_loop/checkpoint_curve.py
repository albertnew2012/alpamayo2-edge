"""Closed-loop metrics of several checkpoints against how far training moved the expert.

    python study/closed_loop/checkpoint_curve.py

Reads study/outputs/closed_loop/{eval_before,eval_iter004,eval_iter014,eval_after}/rollouts.csv
(those that exist) and grpo/train_log.jsonl, writes report/checkpoints.{json,png}.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "study/outputs/closed_loop"
train = {line.strip() for line in (ROOT / "study/closed_loop/scenes/train.txt").read_text().splitlines()
         if line.strip() and not line.startswith("#")}
drift = {r["iteration"]: r["update"]["weight_drift_rel"] for r in
         (json.loads(line) for line in (OUT / "grpo/train_log.jsonl").read_text().splitlines() if line.strip())
         if not r.get("failed")}
last = max(drift)
runs = [("eval_before", "release", 0.0), ("eval_iter004", "iteration 4", drift.get(4)),
        ("eval_iter014", "iteration 14", drift.get(14)), ("eval_after", f"final (iteration {last})", drift[last])]

rows = []
for tag, label, d in runs:
    f = OUT / tag / "rollouts.csv"
    if not f.exists():
        continue
    df = pl.read_csv(f).with_columns(pl.col("scene_key").str.split("@").list.first().is_in(train).alias("is_train"))
    row = {"run": tag, "label": label, "weight_change_pct": 100 * (d or 0.0), "rollouts": df.height}
    for name, part in (("all", df), ("train", df.filter(pl.col("is_train"))), ("heldout", df.filter(~pl.col("is_train")))):
        row[f"{name}_incident"] = float(part["offroad_or_collision"].mean())
        row[f"{name}_dist"] = float(part["dist_to_gt_trajectory"].mean())
        row[f"{name}_progress"] = float(part["progress"].mean())
        row[f"{name}_reward"] = float(part["reward"].mean())
    rows.append(row)
(OUT / "report").mkdir(parents=True, exist_ok=True)
(OUT / "report/checkpoints.json").write_text(json.dumps(rows, indent=2))
for r in rows:
    print(f"{r['label']:22s} dW {r['weight_change_pct']:.2f}%  incidents all {r['all_incident']:.3f} "
          f"train {r['train_incident']:.3f} held-out {r['heldout_incident']:.3f} | dist all {r['all_dist']:.2f} "
          f"held-out {r['heldout_dist']:.2f} m | reward all {r['all_reward']:+.3f}")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
x = [r["weight_change_pct"] for r in rows]
for ax, key, title in ((axes[0], "incident", "off-road or collision rate"),
                       (axes[1], "dist", "distance to the logged path (m)"),
                       (axes[2], "reward", "reward (AlpaGym progress_safety)")):
    for part, color, name in (("train", "#d62728", "4 training scenes"), ("heldout", "#2a78d6", "8 held-out scenes"),
                              ("all", "#52514e", "all 12")):
        ax.plot(x, [r[f"{part}_{key}"] for r in rows], "o-", color=color, label=name)
    for r in rows:
        ax.annotate(r["label"], (r["weight_change_pct"], r[f"all_{key}"]), fontsize=7, xytext=(3, 3),
                    textcoords="offset points")
    ax.set_xlabel("expert weight change from the release (%)")
    ax.set_title(title)
    ax.grid(color="#e1e0d9")
axes[0].legend(fontsize=8)
fig.suptitle("Closed-loop evaluation (12 scenes x 4 rollouts x 8 s, ODE sampling) along the GRPO run")
fig.tight_layout()
fig.savefig(OUT / "report/checkpoints.png", dpi=100)
print("wrote", OUT / "report/checkpoints.png")

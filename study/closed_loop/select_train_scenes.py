"""Pick GRPO training scenes from the screening evaluation.

    python study/closed_loop/select_train_scenes.py --screen screen_baseline --n 4

GRPO learns only from groups whose rollouts score differently, and most from scenes where
the policy sometimes fails, so scenes are ranked by baseline incident rate (off-road or
collision), then by the spread of the reward across rollouts, then by low mean reward.
The rest stay held out. Writes study/closed_loop/scenes/train.txt and heldout.txt.
"""

import argparse
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]

parser = argparse.ArgumentParser()
parser.add_argument("--screen", default="screen_baseline")
parser.add_argument("--n", type=int, default=4)
args = parser.parse_args()

df = pl.read_csv(ROOT / "study/outputs/closed_loop" / args.screen / "rollouts.csv")
stats = (df.group_by("scene_key")
           .agg(pl.col("offroad_or_collision").mean().alias("incident_rate"),
                pl.col("reward").std().alias("reward_std"),
                pl.col("reward").mean().alias("reward_mean"),
                pl.col("progress").mean().alias("progress"),
                pl.col("dist_to_gt_trajectory").mean().alias("dist_to_gt"),
                pl.len().alias("rollouts"))
           .sort(["incident_rate", "reward_std", "reward_mean"], descending=[True, True, False]))
print(stats)
scenes = [s.split("@")[0] for s in stats["scene_key"].to_list()]
train, held = scenes[:args.n], scenes[args.n:]
header = f"# chosen by select_train_scenes.py from {args.screen}: incident rate, reward spread, low reward\n"
(ROOT / "study/closed_loop/scenes/train.txt").write_text(header + "\n".join(train) + "\n")
(ROOT / "study/closed_loop/scenes/heldout.txt").write_text(header + "\n".join(held) + "\n")
print("train:", train)
print("held out:", held)

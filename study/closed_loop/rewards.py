"""Per-rollout AlpaSim metrics and the AlpaGym ``progress_safety`` reward.

AlpaSim writes every rollout's metric time series to ``<log_dir>/aggregate/
metrics_unprocessed.parquet``. Aggregating them with AlpaSim's own eval code and modifiers
(default modifiers, plus "stop scoring once 4 m off the logged path") gives the same
per-rollout numbers its ``results-summary.json`` averages.

Reward (AlpaGym ``conf/reward/progress_safety.yaml``):
    R = progress - 10 * collision_any - 5 * offroad - 0.01 * dist_to_gt_trajectory
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

REWARD_TERMS = {"progress": 1.0, "collision_any": -10.0, "offroad": -5.0, "dist_to_gt_trajectory": -0.01}
REPORT_METRICS = ["progress", "progress_rel", "collision_any", "collision_at_fault", "offroad",
                  "offroad_or_collision", "dist_to_gt_trajectory", "dist_traveled_m",
                  "min_distance_to_obstacle_m", "plan_deviation", "wrong_lane"]


def rollout_metrics(log_dir: Path, max_dist_to_gt: float = 4.0, dist_weight: float = 0.01) -> pl.DataFrame:
    """One row per rollout: scene_key, rollout_id, AlpaSim metrics, reward.

    ``dist_weight`` scales the distance-to-logged-path penalty (AlpaGym: 0.01).
    """
    from eval.aggregation.modifiers import RemoveTimestepsAfterEvent
    from eval.aggregation.processing import aggregate_and_write_metrics_results_txt

    unprocessed = pl.read_parquet(Path(log_dir) / "aggregate" / "metrics_unprocessed.parquet")
    processed = aggregate_and_write_metrics_results_txt(
        unprocessed, force_same_run=True, output_path=None,
        additional_modifiers=[RemoveTimestepsAfterEvent(pl.col("dist_to_gt_trajectory") >= max_dist_to_gt)])
    df = processed.df_wide_avg_t
    keep = ["scene_key", "rollout_id"] + [c for c in REPORT_METRICS if c in df.columns]
    df = df.select(keep)
    terms = {**REWARD_TERMS, "dist_to_gt_trajectory": -dist_weight}
    reward = sum(pl.col(name).fill_null(0.0) * scale for name, scale in terms.items())
    return df.with_columns(reward.alias("reward")).sort("scene_key", "rollout_id")


def group_advantages(df: pl.DataFrame, min_std: float = 1e-3) -> dict[str, float]:
    """GRPO advantages: (R - group mean) / group std within each scene; 0 for flat groups."""
    advantages: dict[str, float] = {}
    for _, group in df.group_by("scene_key"):
        rewards = group["reward"].to_numpy()
        std = float(rewards.std())
        for rollout, r in zip(group["rollout_id"].to_list(), rewards, strict=True):
            advantages[rollout] = float((r - rewards.mean()) / std) if std > min_std else 0.0
    return advantages


def summarize(df: pl.DataFrame) -> dict[str, float]:
    out = {"n_rollouts": df.height, "n_scenes": df["scene_key"].n_unique()}
    for column in ["reward"] + [c for c in REPORT_METRICS if c in df.columns]:
        values = df[column].drop_nulls().to_numpy()
        out[column] = float(np.mean(values)) if len(values) else float("nan")
    return out

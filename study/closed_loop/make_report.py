"""Before/after tables and figures for the closed-loop GRPO run.

    python study/closed_loop/make_report.py --before eval_before --after eval_after --train grpo

Reads study/outputs/closed_loop/<tag>/{rollouts.csv,summary.json,train_log.jsonl} and writes
study/outputs/closed_loop/report/{comparison.json,training_curves.png,per_scene.png,metrics.png}.
Differences are after minus before. Confidence intervals: bootstrap over scenes (the unit
that varies), resampling rollouts within each scene, 10 000 draws.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[2] / "study" / "outputs" / "closed_loop"
METRICS = [("reward", "reward (AlpaGym progress_safety)", 1),
           ("collision_any", "collision rate", -1),
           ("collision_at_fault", "at-fault collision rate", -1),
           ("offroad", "off-road rate", -1),
           ("offroad_or_collision", "off-road or collision rate", -1),
           ("progress", "progress (fraction of route)", 1),
           ("dist_to_gt_trajectory", "distance to logged path (m)", -1),
           ("dist_traveled_m", "distance driven (m)", 0),
           ("min_distance_to_obstacle_m", "closest approach to an obstacle (m)", 1),
           ("plan_deviation", "plan deviation", -1)]


def scene_means(df: pl.DataFrame, metric: str) -> dict[str, np.ndarray]:
    return {k[0]: g[metric].drop_nulls().to_numpy() for k, g in df.group_by("scene_key")}


def bootstrap_diff(before: dict, after: dict, n: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    scenes = sorted(set(before) & set(after))
    rng = np.random.default_rng(seed)
    point = np.mean([after[s].mean() - before[s].mean() for s in scenes])
    draws = np.empty(n)
    for i in range(n):
        picked = rng.choice(scenes, len(scenes))
        draws[i] = np.mean([rng.choice(after[s], len(after[s])).mean() - rng.choice(before[s], len(before[s])).mean()
                            for s in picked])
    return float(point), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def km_per_incident(df: pl.DataFrame) -> float:
    km = df["dist_traveled_m"].sum() / 1000
    incidents = (df["offroad"].fill_null(0) > 0) | (df["collision_at_fault"].fill_null(0) > 0)
    return float(km / incidents.sum()) if incidents.sum() else float("inf")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--train", required=True)
    parser.add_argument("--train-scenes", type=Path, default=None)
    parser.add_argument("--out", default="report")
    parser.add_argument("--marks", default="", help='vertical markers "iteration:label;..."')
    parser.add_argument("--noise-baseline", default=None,
                        help="a second baseline run (e.g. screen_baseline): before vs this = run-to-run noise")
    args = parser.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    before = pl.read_csv(ROOT / args.before / "rollouts.csv")
    after = pl.read_csv(ROOT / args.after / "rollouts.csv")
    train_scenes = set()
    if args.train_scenes:
        train_scenes = {line.strip() for line in args.train_scenes.read_text().splitlines()
                        if line.strip() and not line.startswith("#")}
    subsets = {"all scenes": lambda d: d}
    if train_scenes:
        subsets["training scenes"] = lambda d: d.filter(pl.col("scene_key").str.split("@").list.first().is_in(train_scenes))
        subsets["held-out scenes"] = lambda d: d.filter(~pl.col("scene_key").str.split("@").list.first().is_in(train_scenes))

    comparison: dict = {}
    for label, select in subsets.items():
        b, a = select(before), select(after)
        if b.height == 0 or a.height == 0:
            continue
        rows = {}
        for metric, _, _ in METRICS:
            if metric not in b.columns or metric not in a.columns:
                continue
            point, lo, hi = bootstrap_diff(scene_means(b, metric), scene_means(a, metric))
            rows[metric] = {"before": float(b[metric].drop_nulls().mean()), "after": float(a[metric].drop_nulls().mean()),
                            "diff": point, "ci95": [lo, hi]}
        rows["km_per_at_fault_incident"] = {"before": km_per_incident(b), "after": km_per_incident(a)}
        comparison[label] = {"n_scenes": b["scene_key"].n_unique(), "rollouts_before": b.height,
                             "rollouts_after": a.height, "metrics": rows}
    per_scene = {}
    for metric in ("reward", "offroad_or_collision", "progress", "dist_to_gt_trajectory"):
        bm, am = scene_means(before, metric), scene_means(after, metric)
        per_scene[metric] = {s.split("@")[0]: {"before": float(bm[s].mean()), "after": float(am[s].mean())}
                             for s in sorted(set(bm) & set(am))}
    comparison["per_scene"] = per_scene
    if args.noise_baseline:
        other = pl.read_csv(ROOT / args.noise_baseline / "rollouts.csv")
        noise = {}
        for metric, _, _ in METRICS:
            if metric in other.columns and metric in before.columns:
                point, lo, hi = bootstrap_diff(scene_means(other, metric), scene_means(before, metric))
                noise[metric] = {"baseline_a": float(other[metric].drop_nulls().mean()),
                                 "baseline_b": float(before[metric].drop_nulls().mean()), "diff": point, "ci95": [lo, hi]}
        comparison["noise_floor_two_baselines"] = noise
    (out / "comparison.json").write_text(json.dumps(comparison, indent=2))

    # Training curves, from the per-iteration rollout tables.
    log = [json.loads(line) for line in (ROOT / args.train / "train_log.jsonl").read_text().splitlines() if line.strip()]
    log = [r for r in log if not r.get("failed")]
    if log:
        its = [r["iteration"] for r in log]
        frames = []
        for it in its:
            f = ROOT / args.train / "sims" / f"iter_{it:03d}_rollouts.csv"
            if f.exists():
                frames.append(pl.read_csv(f).with_columns(pl.lit(it).alias("iteration")))
        per_iter = pl.concat(frames).with_columns(pl.col("scene_key").str.slice(7, 8).alias("scene"))
        marks = [(int(a), b) for a, b in (m.split(":", 1) for m in args.marks.split(";") if m)] if args.marks else []
        fig, axes = plt.subplots(2, 3, figsize=(17, 8))
        scenes_tr = sorted(per_iter["scene"].unique().to_list())
        colors = dict(zip(scenes_tr, ["#d62728", "#2a78d6", "#1baf7a", "#eda100", "#8a4fbf", "#52514e"]))

        def series(metric, agg):
            g = per_iter.group_by(["iteration", "scene"]).agg(agg(pl.col(metric)).alias("v")).sort("iteration")
            return {s_: g.filter(pl.col("scene") == s_) for s_ in scenes_tr}

        for s_, d in series("offroad_or_collision", lambda c: 1 - c.mean()).items():
            axes[0, 0].plot(d["iteration"], d["v"], "o-", ms=3, color=colors[s_], label=s_)
        axes[0, 0].set_title("on-road, no-collision share of the 6 training rollouts")
        for s_, d in series("reward", lambda c: c.mean()).items():
            axes[0, 1].plot(d["iteration"], d["v"], "o-", ms=3, color=colors[s_], label=s_)
        axes[0, 1].set_title("mean reward per scene")
        for s_, d in series("dist_to_gt_trajectory", lambda c: c.mean()).items():
            axes[0, 2].plot(d["iteration"], d["v"], "o-", ms=3, color=colors[s_], label=s_)
        axes[0, 2].set_title("distance to the logged path (m, capped at 4)")
        axes[1, 0].plot(its, [r["train_rollouts"]["reward"] for r in log], "o-", ms=3, color="#2a78d6")
        axes[1, 0].set_title("mean reward over the iteration's 12 rollouts")
        axes[1, 1].plot(its, [r["update"].get("grad_norm", np.nan) for r in log], "o-", ms=3, color="#52514e")
        axes[1, 1].set_title("GRPO gradient norm (before clipping at 1)")
        axes[1, 2].plot(its, [100 * r["update"].get("weight_drift_rel", np.nan) for r in log], "o-", ms=3, color="#8a4fbf")
        axes[1, 2].set_title("expert weight change from the release, ||dW|| / ||W|| (%)")
        for ax in axes.flat:
            ax.set_xlabel("GRPO iteration")
            ax.grid(color="#e1e0d9")
            for it, label in marks:
                ax.axvline(it - 0.5, color="#9a9a9a", ls="--", lw=1)
                ax.text(it - 0.4, ax.get_ylim()[1], label, fontsize=7, va="top", color="#52514e")
        for ax in axes[0]:
            ax.legend(fontsize=7, loc="lower left")
        fig.suptitle("Closed-loop GRPO on Alpamayo 2 Edge's flow-matching expert (training rollouts, SDE exploration)")
        fig.tight_layout()
        fig.savefig(out / "training_curves.png", dpi=100)
        plt.close(fig)

    # Per-scene before/after.
    scenes = list(per_scene["reward"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 0.45 * len(scenes) + 2))
    y = np.arange(len(scenes))
    for ax, metric, title in ((axes[0], "reward", "mean reward per scene"),
                              (axes[1], "offroad_or_collision", "incident rate per scene")):
        bvals = [per_scene[metric][s]["before"] for s in scenes]
        avals = [per_scene[metric][s]["after"] for s in scenes]
        ax.barh(y - 0.2, bvals, 0.4, color="#9a9a9a", label="before RL")
        ax.barh(y + 0.2, avals, 0.4, color="#2a78d6", label="after RL")
        ax.set_yticks(y, [s[7:15] + (" (train)" if s in train_scenes else "") for s in scenes], fontsize=8)
        ax.set_title(title)
        ax.grid(color="#e1e0d9", axis="x")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "per_scene.png", dpi=100)
    plt.close(fig)

    # Headline metrics with CIs.
    labels = [m for m in METRICS if m[0] in comparison["all scenes"]["metrics"]]
    fig, axes = plt.subplots(1, len(labels), figsize=(2.3 * len(labels), 3.6))
    for ax, (metric, title, _) in zip(axes, labels, strict=True):
        row = comparison["all scenes"]["metrics"][metric]
        ax.bar([0, 1], [row["before"], row["after"]], color=["#9a9a9a", "#2a78d6"])
        ax.set_xticks([0, 1], ["before", "after"])
        ax.set_title(f"{title}\nΔ {row['diff']:+.3f} [{row['ci95'][0]:+.3f}, {row['ci95'][1]:+.3f}]", fontsize=7.5)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(out / "metrics.png", dpi=100)
    plt.close(fig)
    print(json.dumps({k: v for k, v in comparison.items() if k != "per_scene"}, indent=1))


if __name__ == "__main__":
    main()

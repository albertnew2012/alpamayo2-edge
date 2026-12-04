"""Session 11 video: one held-out scene driven through several cameras at once (lenses, mounts, layouts).

    python study/scripts/20_intrinsics_video.py                        # 3 samples picked from sweep.json
    python study/scripts/20_intrinsics_video.py --clip-id <id> --t0 4.5 [--variants raw focal_1.25 ...]

At every tick (every 0.2 s from t0 - 1 s to t0 + 4 s) the six cameras are re-rendered for each
variant (``_camera.VARIANTS``) and Edge plans once per variant with the same seed. Each frame
shows, per variant, the front camera exactly as the model saw it with that variant's plan
projected through that variant's lens (dashed white: the logged path), the reasoning text,
and a bird's-eye view comparing all variants with the logged path.

Run ``19_intrinsics_sweep.py`` first (the default picks its samples from sweep.json).
Writes study/outputs/intrinsics/videos/intrinsics_<clip>_<t0>.mp4.
"""

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["text.parse_math"] = False
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _camera import CAMERA_NAMES, Rerenderer, calibration, label, project  # noqa: E402
from _common import avdi, load_edge, predict, prepare  # noqa: E402

from alpamayo2_edge.load_physical_aiavdataset import load_physical_aiavdataset  # noqa: E402

sweep = importlib.import_module("19_intrinsics_sweep")
VIDEOS = sweep.OUTDIR / "videos"
COLORS = {"raw": "#00e5ff", "focal_0.80": "#7dff6b", "focal_1.25": "#ff8a3d", "pinhole": "#ff6bd6",
          "focal_0.90": "#b6ff9e", "focal_1.10": "#ffc08a", "pp_down_80": "#ffd23d", "pp_right_80": "#b18cff",
          "identity": "#ffffff", "half_res": "#cccccc", "front_focal_1.25": "#ff4d4d",
          "pitch_down_2": "#ff8a3d", "pitch_down_5": "#ff4d4d", "pitch_up_2": "#7dff6b", "roll_3": "#ffd23d",
          "front_yaw_left_2": "#b18cff", "front_black": "#ff6bd6", "rear_black": "#ffd23d",
          "swap_cross_lr": "#7dff6b", "swap_front_tele": "#ff8a3d"}
BEV_COLORS = {"raw": "#1f77d4", "focal_0.80": "#1baf7a", "focal_1.25": "#eb6834", "pinhole": "#d64fa8",
              "focal_0.90": "#5fc79a", "focal_1.10": "#f0a070", "pp_down_80": "#d49a00", "pp_right_80": "#7b5cd6",
              "identity": "#52514e", "half_res": "#999999", "front_focal_1.25": "#c0392b",
              "pitch_down_2": "#eb6834", "pitch_down_5": "#c0392b", "pitch_up_2": "#1baf7a", "roll_3": "#d49a00",
              "front_yaw_left_2": "#7b5cd6", "front_black": "#d64fa8", "rear_black": "#d49a00",
              "swap_cross_lr": "#1baf7a", "swap_front_tele": "#eb6834"}


class CachedAVDI:
    """The SDK interface with ``get_clip_feature`` memoized, so a clip streams once (as in 12_demo_videos)."""

    def __init__(self, inner) -> None:
        self.inner, self.features, self.revision = inner, inner.features, inner.revision
        self.cache = {}

    def get_clip_feature(self, clip_id, feature, maybe_stream=False):
        key = (clip_id, feature)
        if key not in self.cache:
            self.cache[key] = self.inner.get_clip_feature(clip_id, feature, maybe_stream=maybe_stream)
        return self.cache[key]


def logged_path(ego, t0_us: int, seconds: float = 6.4) -> np.ndarray | None:
    end = t0_us + int(seconds * 1e6)
    if end > int(ego.time_range[1]):
        return None
    poses = ego(np.arange(t0_us, end + 1, 100_000)).pose
    xyz = np.asarray(poses.translation)
    return poses.rotation[0].inv().apply(xyz - xyz[0])[1:]


def pick_from_sweep(n: int, tag: str, variants: list[str]) -> list[tuple[str, int]]:
    """The samples whose plan moves most under the chosen variants, then a typical one."""
    records = json.loads((sweep.OUTDIR / f"{tag}.json").read_text())["records"]

    def swing(r):
        return float(np.mean([r["variants"][v]["shift_m"] for v in variants if v != "raw" and v in r["variants"]]))

    ranked = sorted(records, key=swing, reverse=True)
    picks = ranked[: n - 1] + [ranked[len(ranked) // 2]]
    return [(r["clip_id"], r["t0_us"]) for r in picks]


def render_frame(clip_id, t_us, nav, results, logged, models, ego_to_cam, renderer, extent, frames):
    variants = list(results)
    fig = plt.figure(figsize=(19.2, 10.8), facecolor="#111111")
    grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.82], left=0.01, right=0.99, top=0.93, bottom=0.02,
                            wspace=0.04, hspace=0.16)
    for i, v in enumerate(variants[:4]):
        ax = fig.add_subplot(grid[i // 2, i % 2])
        target, transform = renderer.views(models, ego_to_cam, v)[1]
        ax.imshow(frames[v], extent=(0, target.width, target.height, 0))
        ax.set_xlim(0, target.width)
        ax.set_ylim(target.height, 0)
        ax.set_axis_off()
        if logged is not None:
            px, vis = project(target, transform, np.hstack([logged[:, :2], np.zeros((len(logged), 1))]))
            if vis.sum() > 1:
                ax.plot(px[vis, 0], px[vis, 1], "w--", lw=1.8)
        plan = results[v]["plan"]
        px, vis = project(target, transform, np.hstack([plan[:, :2], np.zeros((64, 1))]))
        if vis.sum() > 1:
            ax.plot(px[vis, 0], px[vis, 1], color=COLORS.get(v, "#00e5ff"), lw=3.2)
        dist = results[v]["distance"]
        ax.text(0.012, 0.975, f"{label(v)}  |  plans {dist:.0f} m in 6.4 s", transform=ax.transAxes,
                color="white", fontsize=13, weight="bold", va="top",
                bbox=dict(facecolor="black", alpha=0.6, pad=3, lw=0))
        ax.text(0.012, 0.03, textwrap.fill(results[v]["cot"], 92), transform=ax.transAxes, color="white",
                fontsize=10, va="bottom", bbox=dict(facecolor=COLORS.get(v, "#00e5ff"), alpha=0.35, pad=3, lw=0))
    ax = fig.add_subplot(grid[:, 2])
    (x_lo, x_hi), y_half = extent
    ax.set_facecolor("#f7f6f2")
    if logged is not None:
        ax.plot(logged[:, 1], logged[:, 0], "k--", lw=2.2, label="logged future")
    for v in variants:
        plan = results[v]["plan"]
        ax.plot(plan[:, 1], plan[:, 0], color=BEV_COLORS.get(v, "#1f77d4"), lw=2.8, label=label(v))
    ax.add_patch(Rectangle((-1.0, -1.0), 2.0, 4.8, facecolor="#2b2b2b", zorder=5))
    ax.set_xlim(y_half, -y_half)
    ax.set_ylim(x_lo, x_hi)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(color="#dddcd5")
    ax.tick_params(labelsize=9, colors="#cccccc")
    ax.set_xlabel("y (m), left +", color="#cccccc")
    ax.set_ylabel("x (m), forward", color="#cccccc")
    ax.legend(fontsize=11, loc="lower left", framealpha=0.9)
    fig.suptitle(f"Same scene, other cameras (held out, challenging)  |  clip {clip_id[:8]}  t = {t_us / 1e6:.1f} s"
                 f"  |  route: {nav}  |  Edge never sees calibration: only the pixels change", color="white", fontsize=14)
    fig.canvas.draw()
    array = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return array


def make_video(model, renderer, clip_id: str, t0_us: int, variants: list[str], args) -> Path:
    interface = CachedAVDI(avdi())
    f = interface.features
    ego = interface.get_clip_feature(clip_id, f.LABELS.EGOMOTION, maybe_stream=True)
    readers = [interface.get_clip_feature(clip_id, getattr(f.CAMERA, name.upper()), True)
               for name in CAMERA_NAMES.values()]
    lo = max(int(r.timestamps[0]) for r in readers) + 2_000_000
    hi = min(int(r.timestamps[-1]) for r in readers) - 10_000
    ticks = [t for t in range(t0_us - int(args.before * 1e6), t0_us + int(args.after * 1e6) + 1,
                              int(args.stride * 1e6)) if lo <= t <= hi]
    navs = sweep.nav_texts([(clip_id, t) for t in ticks])
    models, ego_to_cam = calibration(clip_id)
    paths = [p for p in (logged_path(ego, t) for t in ticks[::3]) if p is not None]
    fwd = max([float(np.abs(p[:, 0]).max()) for p in paths] + [30.0])
    lat = max([float(np.abs(p[:, 1]).max()) for p in paths] + [5.0])
    x_hi = float(np.clip(fwd * 1.35 + 8, 30, 200))
    extent = ((-12.0, x_hi), float(np.clip(max(lat + 8, 0.42 * (x_hi + 12)), 12, 110)))
    out = VIDEOS / f"{args.prefix}_{clip_id[:8]}_{t0_us // 100_000:03d}.mp4"
    VIDEOS.mkdir(parents=True, exist_ok=True)
    writer = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                               "-s", "1920x1080", "-r", str(1 / args.stride), "-i", "-", "-c:v", "libx264",
                               "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(out)],
                              stdin=subprocess.PIPE)
    poster = None
    for n, t in enumerate(ticks):
        nav = navs.get((clip_id, t), "Continue straight")
        data = load_physical_aiavdataset(clip_id, t, nav_text=nav, avdi=interface)
        front = int(np.nonzero(data["camera_indices"].numpy() == 1)[0][-1])
        results, frames = {}, {}
        for v in variants:
            rendered, _ = renderer.apply(data, clip_id, models, v)
            frames[v] = rendered["image_frames"][front, 0].permute(1, 2, 0).numpy()
            xyz, _, extra = predict(model, prepare(model, rendered), seed=args.model_seed)
            plan = xyz.reshape(64, 3).float().cpu().numpy()
            steps = np.diff(np.vstack([[0, 0], plan[:, :2]]), axis=0)
            results[v] = {"plan": plan, "cot": str(extra["cot"].reshape(-1)[0]),
                          "distance": float(np.linalg.norm(steps, axis=1).sum())}
        frame = render_frame(clip_id, t, nav, results, logged_path(ego, t), models, ego_to_cam, renderer, extent,
                             frames)
        writer.stdin.write(frame.tobytes())
        if t >= t0_us and poster is None:
            poster = frame
        print(f"  tick {n + 1}/{len(ticks)} t={t / 1e6:.1f}s  " + "  ".join(
            f"{v}: {results[v]['distance']:.0f} m" for v in variants), flush=True)
        torch.cuda.empty_cache()
    writer.stdin.close()
    writer.wait()
    if poster is not None:
        plt.imsave(out.with_name(out.stem + "_poster.jpg"), poster)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip-id")
    parser.add_argument("--t0", type=float, help="seconds into the clip (the event anchor)")
    parser.add_argument("--n", type=int, default=3, help="samples picked from sweep.json when no --clip-id")
    parser.add_argument("--variants", nargs="+", default=["raw", "focal_0.80", "focal_1.25", "pinhole"])
    parser.add_argument("--before", type=float, default=1.0)
    parser.add_argument("--after", type=float, default=4.0)
    parser.add_argument("--stride", type=float, default=0.2)
    parser.add_argument("--model-seed", type=int, default=43)
    parser.add_argument("--sweep-tag", default="sweep", help="pick samples from <tag>.json")
    parser.add_argument("--prefix", default="lens", help="video file name prefix")
    args = parser.parse_args()
    samples = ([(args.clip_id, int(round(args.t0 * 1e6)))] if args.clip_id
               else pick_from_sweep(args.n, args.sweep_tag, args.variants))
    model, _ = load_edge()
    import alpamayo2_edge.helper as helper

    processor = helper.get_processor(model.tokenizer, model.config)
    helper.get_processor = lambda tokenizer, config: processor
    renderer = Rerenderer()
    for clip_id, t0_us in samples:
        print(f"== {clip_id}  t0 {t0_us / 1e6:.2f} s")
        print("wrote", make_video(model, renderer, clip_id, t0_us, args.variants, args))


if __name__ == "__main__":
    main()

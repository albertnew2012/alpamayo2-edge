"""Session 11: Edge on held-out validation samples, and how its output changes with the cameras.

    python study/scripts/19_intrinsics_sweep.py [--n-samples 48] [--candidates 6]        # lenses (doc 14)
    python study/scripts/19_intrinsics_sweep.py --set placement --tag placement          # mounting/layout (doc 15)

Samples: (clip, t0) pairs from PhysicalAI-AV ``splits/challenging_scenarios.parquet``, NVIDIA's
Alpamayo open-loop evaluation set (1,156 clips, 1,434 critical-event anchors), all in the
``test`` split of ``splits/alpamayo_aligned.parquet``, i.e. never trained on. Route text:
``navigation/navigation.parquet``, the instruction the Alpamayo models receive at t0.

Edge never reads calibration (doc 14). For every sample the six cameras are re-rendered for
each variant in ``_camera.VARIANTS`` (same scene, same camera position, another lens) and
Edge runs with the same seed on each. The recorded frames are also run with a second seed:
the run-to-run noise of sampling, the floor any effect must clear.

Per sample and variant: K candidates (independent CoT + trajectory each); ADE/FDE vs the
logged future; shift of the plan vs the recorded-frames plan; planned distance (speed);
end-point lateral offset; reasoning text.
Writes study/outputs/intrinsics/{<tag>.json, <tag>_plans.npz, <tag>_*.png} (tag "sweep" by default).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["text.parse_math"] = False
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _camera import (  # noqa: E402
    INTRINSIC_SWEEP,
    PLACEMENT_SWEEP,
    VARIANTS,
    Rerenderer,
    calibration,
    label,
    project,
)
from _common import (  # noqa: E402
    OUT,
    REPO,
    ade,
    banner,
    fde,
    load_edge,
    load_logged_future,
    load_sample,
    predict,
    prepare,
)

META = REPO / "tmp" / "dataset_meta"
OUTDIR = OUT / "intrinsics"
NOISE = "raw_seed2"  # recorded frames, second seed
MODEL_CARD_MIN_ADE_5S = 0.52  # Edge model card: minADE_6 at 5 s on 1,392 samples


def meta(name: str) -> Path:
    path = META / name
    if not path.is_file():
        from huggingface_hub import hf_hub_download

        hf_hub_download("nvidia/PhysicalAI-Autonomous-Vehicles", name, repo_type="dataset", local_dir=META)
    return path


def held_out_pairs(seed: int) -> list[tuple[str, int]]:
    """Challenging-scenario (clip, t0) pairs in a seeded random order; all are alpamayo_aligned test."""
    challenging = pd.read_parquet(meta("splits/challenging_scenarios.parquet"))
    aligned = pd.read_parquet(meta("splits/alpamayo_aligned.parquet"))
    assert (aligned.loc[challenging.index, "split"] == "test").all()
    pairs = [(clip, int(t0)) for clip, t0s in challenging["t0"].items() for t0 in t0s]
    order = np.random.default_rng(seed).permutation(len(pairs))
    return [pairs[i] for i in order]


def nav_texts(pairs: list[tuple[str, int]]) -> dict[tuple[str, int], str]:
    """The instruction at t0: the clip's last navigation row with timestamp <= t0."""
    clips = sorted({c for c, _ in pairs})
    nav = pd.read_parquet(meta("navigation/navigation.parquet"), filters=[("clip_id", "in", clips)])
    out = {}
    for clip, t0 in pairs:
        rows = nav[nav["clip_id"] == clip]
        if len(rows):
            i = max(int(np.searchsorted(rows["timestamp"].to_numpy(), t0, side="right")) - 1, 0)
            out[(clip, t0)] = rows["nav_text"].iloc[i]
    return out


def fetch(clip: str, t0: int, nav: str, attempts: int = 2):
    """Inputs, logged future and calibration for one sample (disk-cached in tmp/sample_cache).

    The dataset SDK is not thread-safe (concurrent loads fail with FileNotFoundError), so this
    runs in a single background thread, overlapping downloads with GPU work."""
    for attempt in range(attempts):
        try:
            logged = load_logged_future(clip, t0)
            if logged is None:
                raise ValueError("clip ends before t0 + 6.4 s")
            data = load_sample(clip, t0, nav)
            models, ego_to_cam = calibration(clip)
            return data, logged, models, ego_to_cam
        except FileNotFoundError:
            if attempt == attempts - 1:
                raise


def path_length(cands: np.ndarray) -> np.ndarray:
    steps = np.diff(np.concatenate([np.zeros((len(cands), 1, 2)), cands[..., :2]], 1), axis=1)
    return np.linalg.norm(steps, axis=-1).sum(-1)


def end_speed(cands: np.ndarray) -> np.ndarray:
    return np.linalg.norm(cands[:, -1, :2] - cands[:, -2, :2], axis=-1) * 10


def bootstrap(values: np.ndarray, n: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    values = values[np.isfinite(values)]
    draws = np.random.default_rng(seed).choice(values, (n, len(values))).mean(1)
    return float(values.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-samples", type=int, default=48)
    parser.add_argument("--seed", type=int, default=0, help="sample draw seed")
    parser.add_argument("--candidates", type=int, default=6)
    parser.add_argument("--model-seed", type=int, default=43)
    parser.add_argument("--set", choices=["intrinsics", "placement"], default="intrinsics",
                        help="which variant list of _camera.py to run (--variants overrides)")
    parser.add_argument("--variants", nargs="+", default=None)
    parser.add_argument("--tag", default="sweep", help="output file prefix")
    parser.add_argument("--workers", type=int, default=1, help="background download threads (SDK is not thread-safe)")
    args = parser.parse_args()
    args.variants = args.variants or (INTRINSIC_SWEEP if args.set == "intrinsics" else PLACEMENT_SWEEP)
    OUTDIR.mkdir(parents=True, exist_ok=True)

    pairs = held_out_pairs(args.seed)[: args.n_samples * 2 + 8]
    navs = nav_texts(pairs)
    pairs = [p for p in pairs if p in navs]
    print(f"{len(pairs)} candidate samples from challenging_scenarios (held out); "
          f"keeping the first {args.n_samples} that load")

    model, _ = load_edge()
    import alpamayo2_edge.helper as helper

    processor = helper.get_processor(model.tokenizer, model.config)
    helper.get_processor = lambda tokenizer, config: processor  # reloaded from disk every call otherwise
    renderer = Rerenderer()

    records, plans = [], {}
    pool = concurrent.futures.ThreadPoolExecutor(args.workers)
    futures = [pool.submit(fetch, c, t, navs[(c, t)]) for c, t in pairs]
    try:
        run_samples(args, pairs, futures, navs, model, renderer, records, plans)
    finally:  # do not let a pending download keep the process (and its GPU memory) alive
        pool.shutdown(wait=False, cancel_futures=True)
    np.savez_compressed(OUTDIR / f"{args.tag}_plans.npz", **plans)

    summary = summarize(records, list(records[0]["variants"]))
    (OUTDIR / f"{args.tag}.json").write_text(json.dumps({"args": vars(args), "summary": summary, "records": records},
                                                        indent=1))
    print_summary(summary)
    plot_effects(summary, args.tag)
    if args.set == "intrinsics":
        plot_validation(records, plans)
    plot_gallery(records, plans, renderer, args.tag)
    print(f"wrote {OUTDIR}")


def run_samples(args, pairs, futures, navs, model, renderer, records, plans) -> None:
    K = args.candidates
    start = time.time()
    for (clip, t0), future in zip(pairs, futures, strict=True):
        if len(records) == args.n_samples:
            break
        try:
            data, logged, models, ego_to_cam = future.result()
        except Exception as error:  # missing camera, calibration or history: skip the sample
            print(f"skip {clip[:8]} t0={t0 / 1e6:.2f}s: {type(error).__name__}: {str(error)[:100]}")
            continue
        index = len(records)
        banner(f"[{index + 1}/{args.n_samples}] {clip}  t0 {t0 / 1e6:.2f} s  route {navs[(clip, t0)]!r}  "
               f"({time.time() - start:.0f} s)")
        record = {"clip_id": clip, "t0_us": t0, "nav": navs[(clip, t0)], "variants": {},
                  "front_camera_xyz": [float(x) for x in ego_to_cam[1].inv().translation]}
        runs = [(v, args.model_seed) for v in args.variants] + [(NOISE, args.model_seed + 1)]
        for variant, seed in runs:
            source = "raw" if variant == NOISE else variant
            rendered, coverage = renderer.apply(data, clip, models, source)
            inputs = prepare(model, rendered)
            xyz, _, extra = predict(model, inputs, num_traj_sets=K, seed=seed)
            cands = xyz[0].reshape(K, 64, 3).float().cpu().numpy()
            cots = [str(c) for c in extra["cot"].reshape(-1)]
            plans[f"{index}/{variant}"] = cands.astype(np.float32)
            record["variants"][variant] = {
                "cots": cots, "coverage_front": coverage.get(1, 1.0),
                "ade": ade(cands, logged).tolist(), "ade3": ade(cands, logged, 30).tolist(),
                "ade5": ade(cands, logged, 50).tolist(), "fde": fde(cands, logged).tolist(),
                "distance_m": path_length(cands).tolist(), "end_y": cands[:, -1, 1].tolist(),
                "end_speed": end_speed(cands).tolist()}
        base = plans[f"{index}/raw"]
        for variant in record["variants"]:
            other = plans[f"{index}/{variant}"]
            v = record["variants"][variant]
            v["shift_m"] = float(np.linalg.norm(other[..., :2] - base[..., :2], axis=-1).mean())
            v["cot_changed"] = float(np.mean([a != b for a, b in zip(v["cots"], record["variants"]["raw"]["cots"],
                                                                         strict=True)]))
        r = record["variants"]
        print("  " + "  ".join(f"{name}: dist {np.mean(r[name]['distance_m']):5.1f} m shift {r[name]['shift_m']:4.2f}"
                               for name in ("raw", "focal_0.80", "focal_1.25", "pinhole", NOISE) if name in r))
        records.append(record)
        torch.cuda.empty_cache()


def summarize(records: list[dict], variants: list[str]) -> dict:
    def per_sample(variant, key, reduce=np.mean):
        return np.array([reduce(r["variants"][variant][key]) for r in records])

    raw_dist = per_sample("raw", "distance_m")
    raw_y = per_sample("raw", "end_y")
    out = {}
    for v in variants:
        dist = per_sample(v, "distance_m")
        out[v] = {
            "label": label(v),
            "kind": VARIANTS[v].kind if v in VARIANTS else "control",
            "n": len(records),
            "ade_6.4": bootstrap(per_sample(v, "ade")),
            "ade_3": bootstrap(per_sample(v, "ade3")),
            "min_ade_5": bootstrap(per_sample(v, "ade5", np.min)),
            "shift_m": bootstrap(per_sample(v, "shift_m")),
            "distance_change_pct": bootstrap(100 * (dist - raw_dist) / np.maximum(raw_dist, 1.0)),
            "distance_change_m": bootstrap(dist - raw_dist),
            "end_y_change_m": bootstrap(per_sample(v, "end_y") - raw_y),
            "stopped_frac": bootstrap(np.array([np.mean(np.array(r["variants"][v]["end_speed"]) < 0.5)
                                                for r in records])),
            "cot_changed": bootstrap(per_sample(v, "cot_changed")),
            "nominal_frac": bootstrap(np.array([np.mean([c.strip() == "<NOMINAL>" for c in r["variants"][v]["cots"]])
                                                for r in records])),
            "coverage_front": float(np.mean(per_sample(v, "coverage_front"))),
        }
    return out


def print_summary(summary: dict) -> None:
    banner("Summary (mean over samples [95 % bootstrap CI]; changes are vs the recorded frames, same seed)")
    print(f"  {'variant':22s} {'minADE@5s':>10s} {'ADE@6.4s':>9s} {'shift':>6s} {'distance change':>24s} "
          f"{'end-y change':>22s} {'CoT changed':>11s}")
    for v, s in summary.items():
        d, y = s["distance_change_pct"], s["end_y_change_m"]
        print(f"  {v:22s} {s['min_ade_5'][0]:10.2f} {s['ade_6.4'][0]:9.2f} {s['shift_m'][0]:6.2f} "
              f"{d[0]:+7.1f}% [{d[1]:+6.1f}, {d[2]:+6.1f}] {y[0]:+6.2f} m [{y[1]:+5.2f}, {y[2]:+5.2f}] "
              f"{100 * s['cot_changed'][0]:10.0f}%")
    print(f"  model card: minADE_6 at 5 s = {MODEL_CARD_MIN_ADE_5S} m on 1,392 samples of the same evaluation set")


def plot_effects(summary: dict, tag: str = "sweep") -> None:
    names = list(summary)
    kind_color = {"control": "#52514e", "intrinsics": "#2a78d6", "extrinsics": "#eb6834", "layout": "#8a4fbf"}
    colors = [kind_color[summary[n]["kind"]] for n in names]
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    panels = [("shift_m", "plan shift vs the recorded-frames plan (m, same seed)", axes[0, 0]),
              ("distance_change_pct", "planned distance in 6.4 s, change (%)", axes[0, 1]),
              ("end_y_change_m", "end-point lateral offset, change (m, + = left)", axes[1, 0]),
              ("min_ade_5", "minADE over candidates at 5 s vs the logged path (m)", axes[1, 1])]
    y = np.arange(len(names))
    for key, title, ax in panels:
        mean = np.array([summary[n][key][0] for n in names])
        lo = mean - np.array([summary[n][key][1] for n in names])
        hi = np.array([summary[n][key][2] for n in names]) - mean
        ax.barh(y, mean, xerr=[lo, hi], color=colors, capsize=3)
        ax.set_yticks(y, [summary[n]["label"] for n in names], fontsize=8)
        ax.invert_yaxis()
        ax.axvline(0, color="k", lw=0.8)
        if key == "shift_m":
            ax.axvline(summary[NOISE][key][0], color="#d62728", ls="--", lw=1.2,
                       label="noise floor: same frames, another seed")
            ax.legend(fontsize=8)
        if key == "min_ade_5":
            ax.axvline(MODEL_CARD_MIN_ADE_5S, color="#d62728", ls=":", lw=1.2, label="model card (1,392 samples)")
            ax.legend(fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(color="#e1e0d9", axis="x")
    n = summary["raw"]["n"]
    fig.suptitle(f"Same scenes, other cameras: {n} held-out challenging samples, cameras re-rendered per variant "
                 "(mean, 95 % bootstrap CI over samples)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUTDIR / f"{tag}_effects.png", dpi=100)
    plt.close(fig)

    scales = [("focal_0.80", 0.8), ("focal_0.90", 0.9), ("raw", 1.0), ("focal_1.10", 1.1), ("focal_1.25", 1.25)]
    scales = [(n, s) for n, s in scales if n in summary]
    if len(scales) < 3:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, key, title in ((axes[0], "distance_change_pct", "planned distance in 6.4 s, change (%)"),
                           (axes[1], "end_y_change_m", "end-point lateral offset, change (m)")):
        m = [summary[n][key][0] for n, _ in scales]
        lo = [summary[n][key][1] for n, _ in scales]
        hi = [summary[n][key][2] for n, _ in scales]
        x = [s for _, s in scales]
        ax.fill_between(x, lo, hi, color="#2a78d6", alpha=0.2)
        ax.plot(x, m, "o-", color="#2a78d6")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xlabel("focal length scale (1.0 = the recorded lens; > 1 = zoomed in)")
        ax.set_title(title, fontsize=10)
        ax.grid(color="#e1e0d9")
    fig.suptitle("Zooming every camera in or out", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUTDIR / "focal_curve.png", dpi=100)
    plt.close(fig)


def plot_validation(records: list[dict], plans: dict) -> None:
    """BEV of the recorded-frames predictions on the held-out samples (first 16)."""
    shown = records[:16]
    cols = 4
    rows = -(-len(shown) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.3 * cols, 4.6 * rows), squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    for i, (ax, r) in enumerate(zip(axes.flat, shown)):
        ax.set_axis_on()
        cands = plans[f"{i}/raw"]
        logged = load_logged_future(r["clip_id"], r["t0_us"])
        for k in range(len(cands) - 1, -1, -1):
            ax.plot(cands[k, :, 1], cands[k, :, 0], lw=2.2 if k == 0 else 1, color="#2a78d6",
                    alpha=1 if k == 0 else 0.4)
        ax.plot(logged[:, 1], logged[:, 0], "k--", lw=1.6)
        pts = np.concatenate([cands[..., :2].reshape(-1, 2), logged[:, :2], [[0, 0]]])
        lo, hi = pts.min(0) - 3, pts.max(0) + 3
        half = max(hi - lo) / 2
        c = (lo + hi) / 2
        ax.set_xlim(c[1] + half, c[1] - half)
        ax.set_ylim(c[0] - half, c[0] + half)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(color="#e1e0d9")
        ax.tick_params(labelsize=7)
        v = r["variants"]["raw"]
        cot = v["cots"][0]
        ax.set_title(f"{r['clip_id'][:8]} t0={r['t0_us'] / 1e6:.1f}s  {r['nav']}\nminADE@5s {min(v['ade5']):.2f} m  "
                     f"{cot[:42]}{'...' if len(cot) > 42 else ''}", fontsize=7.5, loc="left")
    fig.suptitle("Edge on held-out challenging scenarios: 6 candidates (blue, bold = candidate 1), logged future "
                 "(dashed)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUTDIR / "validation_bev.png", dpi=90)
    plt.close(fig)


CONTROLS = ("raw", "identity", "half_res", NOISE)


def plot_gallery(records: list[dict], plans: dict, renderer: Rerenderer, tag: str = "sweep",
                 index: int | None = None) -> None:
    """What the model saw (front camera) and what it planned, per variant, for one sample."""
    if index is None:  # the sample whose plan reacts most to the camera changes
        swing = [np.mean([v["shift_m"] for name, v in r["variants"].items() if name not in CONTROLS]) for r in records]
        index = int(np.argmax(swing))
    r = records[index]
    data, logged, models, ego_to_cam = fetch(r["clip_id"], r["t0_us"], r["nav"])
    variants = [v for v in r["variants"] if v != NOISE]
    front = int(np.nonzero(data["camera_indices"].numpy() == 1)[0][-1])
    cols = 4
    rows = -(-len(variants) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.3 * rows), squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, v in zip(axes.flat, variants):
        rendered, _ = renderer.apply(data, r["clip_id"], models, v)
        target, transform = renderer.views(models, ego_to_cam, v)[1]
        image = rendered["image_frames"][front, 0].permute(1, 2, 0).numpy()
        ax.imshow(image, extent=(0, target.width, target.height, 0))
        cands = plans[f"{index}/{v}"]
        for k in range(len(cands) - 1, -1, -1):
            px, vis = project(target, transform, np.hstack([cands[k, :, :2], np.zeros((64, 1))]))
            if vis.sum() > 1:
                ax.plot(px[vis, 0], px[vis, 1], color="#00e5ff", lw=2.4 if k == 0 else 1, alpha=1 if k == 0 else 0.5)
        px, vis = project(target, transform, np.hstack([logged[:, :2], np.zeros((64, 1))]))
        if vis.sum() > 1:
            ax.plot(px[vis, 0], px[vis, 1], "w--", lw=1.5)
        ax.set_xlim(0, target.width)
        ax.set_ylim(target.height, 0)
        dist = np.mean(r["variants"][v]["distance_m"])
        cot = r["variants"][v]["cots"][0]
        ax.set_title(f"{label(v)}: plans {dist:.0f} m in 6.4 s\n{cot[:60]}{'...' if len(cot) > 60 else ''}",
                     fontsize=8, loc="left")
    fig.suptitle(f"What Edge saw (front camera, as re-rendered) and planned (cyan; dashed = logged): "
                 f"{r['clip_id'][:8]} t0={r['t0_us'] / 1e6:.1f}s, route {r['nav']!r}", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUTDIR / f"{tag}_gallery.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main()

"""Session 11 (doc 15): the camera mounting the fleet already varies, and Edge's error across it.

    python study/scripts/21_fleet_camera_variation.py        # after 19_intrinsics_sweep.py

A natural experiment, no re-rendering: the 48 held-out samples of the lens sweep come from
different vehicles of one camera family. For each sample, read the recorded calibration
(front-wide camera position in the rear-axle frame, principal point) and set it against
Edge's error on the recorded frames (minADE over 6 candidates at 5 s, and the signed error in
distance travelled). Observational: vehicle, place and scene vary together, so a correlation
here is a hint, not a cause. CPU only.
Writes study/outputs/intrinsics/fleet_camera_variation.{png,json}.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _camera import calibration  # noqa: E402
from _common import OUT, load_logged_future  # noqa: E402

OUTDIR = OUT / "intrinsics"
records = json.loads((OUTDIR / "sweep.json").read_text())["records"]
rows = []
for r in records:
    models, ego_to_cam = calibration(r["clip_id"])
    x, y, z = (float(v) for v in ego_to_cam[1].inv().translation)
    raw = r["variants"]["raw"]
    logged = load_logged_future(r["clip_id"], r["t0_us"])
    steps = np.diff(np.vstack([[0, 0], logged[:, :2]]), axis=0)
    logged_dist = float(np.linalg.norm(steps, axis=1).sum())
    rows.append({"clip_id": r["clip_id"], "height_m": z, "forward_m": x, "lateral_m": y,
                 "cy_px": float(models[1].principal_point[1]),
                 "min_ade5": float(min(raw["ade5"])), "ade": float(np.mean(raw["ade"])),
                 "distance_error_m": float(np.mean(raw["distance_m"]) - logged_dist),
                 "logged_distance_m": logged_dist})

h = np.array([r["height_m"] for r in rows])
err = np.array([r["min_ade5"] for r in rows])
derr = np.array([r["distance_error_m"] for r in rows])
cy = np.array([r["cy_px"] for r in rows])


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


low, high = h <= np.median(h), h > np.median(h)
group_b = cy > 650  # two front-lens variants in the fleet: principal point y ~550 px or ~755 px
rng = np.random.default_rng(0)
observed = err[group_b].mean() - err[~group_b].mean()
null = np.array([err[q].mean() - err[~q].mean() for q in (rng.permutation(group_b) for _ in range(20_000))])
summary = {
    "n": len(rows),
    "front_camera_height_m": [float(h.min()), float(np.median(h)), float(h.max())],
    "front_camera_forward_m": [float(min(r["forward_m"] for r in rows)), float(max(r["forward_m"] for r in rows))],
    "principal_point_y_px": sorted({round(v) for v in cy}),
    "spearman_height_vs_minADE5": spearman(h, err),
    "spearman_height_vs_distance_error": spearman(h, derr),
    "minADE5_low_half": float(err[low].mean()), "minADE5_high_half": float(err[high].mean()),
    "distance_error_low_half": float(derr[low].mean()), "distance_error_high_half": float(derr[high].mean()),
    "lens_group_A_cy_550": {"n": int((~group_b).sum()), "minADE5_mean": float(err[~group_b].mean()),
                            "minADE5_median": float(np.median(err[~group_b])),
                            "height_m": [float(h[~group_b].min()), float(h[~group_b].max())]},
    "lens_group_B_cy_755": {"n": int(group_b.sum()), "minADE5_mean": float(err[group_b].mean()),
                            "minADE5_median": float(np.median(err[group_b])),
                            "height_m": [float(h[group_b].min()), float(h[group_b].max())]},
    "lens_group_difference_m": float(observed),
    "lens_group_permutation_p": float((np.abs(null) >= abs(observed)).mean()),
}
print(json.dumps(summary, indent=1))
(OUTDIR / "fleet_camera_variation.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
axes[0].hist(h, bins=12, color="#2a78d6")
axes[0].set_xlabel("front-wide camera height, z in the vehicle frame (m)")
axes[0].set_title(f"{len(rows)} held-out samples: mounting heights in the fleet", fontsize=10)
axes[1].scatter(h[~group_b], err[~group_b], color="#2a78d6", edgecolor="k", lw=0.4, label="lens A (cy ~550 px)")
axes[1].scatter(h[group_b], err[group_b], color="#eb6834", edgecolor="k", lw=0.4, label="lens B (cy ~755 px)")
axes[1].legend(fontsize=8)
axes[1].set_xlabel("front camera height (m)")
axes[1].set_ylabel("minADE at 5 s, 6 candidates (m)")
axes[1].set_title(f"error vs height (Spearman {summary['spearman_height_vs_minADE5']:+.2f}); lens B - A "
                  f"{observed:+.2f} m, p = {summary['lens_group_permutation_p']:.2f}", fontsize=9)
axes[2].scatter(h[~group_b], derr[~group_b], color="#2a78d6", edgecolor="k", lw=0.4)
axes[2].scatter(h[group_b], derr[group_b], color="#eb6834", edgecolor="k", lw=0.4)
axes[2].axhline(0, color="k", lw=0.8)
axes[2].set_xlabel("front camera height (m)")
axes[2].set_ylabel("planned minus driven distance in 6.4 s (m)")
axes[2].set_title(f"speed bias vs height (Spearman {summary['spearman_height_vs_distance_error']:+.2f})", fontsize=10)
for ax in axes:
    ax.grid(color="#e1e0d9")
fig.suptitle("The fleet's natural camera variation (observational: vehicle, place and scene vary together)", fontsize=11)
fig.tight_layout()
fig.savefig(OUTDIR / "fleet_camera_variation.png", dpi=100)
print("wrote", OUTDIR / "fleet_camera_variation.png")

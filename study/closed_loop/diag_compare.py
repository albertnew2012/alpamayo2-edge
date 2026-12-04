"""Compare closed-loop runs drive by drive: off-road, lateral drift from the human path, reasoning.

    python study/closed_loop/diag_compare.py diag_base diag_official [--scene 39973d65] [--json out.json]

For every eval tag under study/outputs/closed_loop/<tag>/sim, one line per rollout:
  offroad      any off-road timestep (AlpaSim's own per-timestep metric)
  t_off        seconds from the rollout's first timestamp to the first off-road timestep
  lat@t        signed lateral distance to the recorded human path at 4.0 / 5.2 / 6.0 s
               (AlpaSim's lateral_dist_to_gt_trajectory)
  max|lat|     largest lateral distance before the 4 m cut-off of the scoring
  cot          the reasoning texts the driver returned, most common first (from rollout.asl)
Run with AlpaSim's virtualenv (PYTHONPATH=src:study), like run_closed_loop.py.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import pickle
from pathlib import Path

import numpy as np
import polars as pl

OUT_ROOT = Path(__file__).resolve().parents[2] / "study" / "outputs" / "closed_loop"
TIMES_S = (4.0, 5.2, 6.0)


async def _reasoning(asl: Path) -> list[str]:
    from alpasim_utils.logs import async_read_pb_log

    texts = []
    async for m in async_read_pb_log(str(asl)):
        if m.WhichOneof("log_entry") == "driver_return":
            raw = m.driver_return.debug_info.unstructured_debug_info
            if raw:
                texts.append(str(pickle.loads(raw).get("reasoning_text")))
    return texts


def series(df: pl.DataFrame, name: str) -> tuple[np.ndarray, np.ndarray]:
    d = df.filter((pl.col("name") == name) & pl.col("valid")).sort("timestamps_us")
    return d["timestamps_us"].to_numpy().astype(np.int64), d["values"].to_numpy()


def rollout_row(rollout_dir: Path) -> dict:
    df = pl.read_parquet(rollout_dir / "metrics.parquet").with_columns(pl.col("timestamps_us").cast(pl.Int64))
    t_all = df["timestamps_us"].to_numpy().astype(np.int64)
    t0 = int(t_all.min())
    t_off, off = series(df, "offroad")
    t_lat, lat = series(df, "lateral_dist_to_gt_trajectory")
    t_dist, dist = series(df, "dist_to_gt_trajectory")
    first_off = (t_off[off > 0][0] - t0) / 1e6 if (off > 0).any() else None
    cut = t_dist[dist >= 4.0][0] if (dist >= 4.0).any() else np.iinfo(np.int64).max
    keep = t_lat < cut
    row = {"rollout": rollout_dir.name, "offroad": first_off is not None, "t_off_s": first_off,
           "max_abs_lat_m": float(np.abs(lat[keep]).max()) if keep.any() else float("nan")}
    for s in TIMES_S:
        i = np.searchsorted(t_lat - t0, int(s * 1e6))
        row[f"lat@{s}"] = float(lat[i]) if i < len(lat) else float("nan")
    asl = rollout_dir / "rollout.asl"
    texts = asyncio.run(_reasoning(asl)) if asl.exists() else []
    row["n_steps"] = len(texts)
    row["cot"] = collections.Counter(texts).most_common(3)
    videos = sorted(rollout_dir.glob("*.mp4"))
    row["video"] = str(videos[0]) if videos else None
    return row


def compare(tags: list[str], scene: str | None) -> dict:
    result = {}
    for tag in tags:
        dirs = sorted(d for d in (OUT_ROOT / tag / "sim" / "rollouts").glob("*/*")
                      if (d / "metrics.parquet").exists() and (scene is None or scene in d.parent.name))
        rows = [rollout_row(d) for d in dirs]
        result[tag] = rows
        n_off = sum(r["offroad"] for r in rows)
        print(f"\n== {tag}: {len(rows)} drives, off-road {n_off}/{len(rows)}")
        print(f"  {'rollout':10} {'off':>4} {'t_off':>6} " + " ".join(f"{'lat@' + str(s):>8}" for s in TIMES_S)
              + f" {'max|lat|':>8} {'steps':>5}  reasoning (count)")
        for r in rows:
            cot = "; ".join(f"{t[:70]!r} x{c}" for t, c in r["cot"][:2])
            t_off = f"{r['t_off_s']:.1f}" if r["t_off_s"] is not None else "-"
            print(f"  {r['rollout'][:8]:10} {'yes' if r['offroad'] else 'no':>4} {t_off:>6} "
                  + " ".join(f"{r[f'lat@{s}']:+8.2f}" for s in TIMES_S)
                  + f" {r['max_abs_lat_m']:8.2f} {r['n_steps']:5d}  {cot}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("tags", nargs="+")
    parser.add_argument("--scene", default=None, help="substring of the scene key, e.g. 39973d65")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    result = compare(args.tags, args.scene)
    if args.json:
        args.json.write_text(json.dumps(result, indent=1, default=str))


if __name__ == "__main__":
    main()

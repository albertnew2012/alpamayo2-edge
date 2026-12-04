"""Closed-loop evaluation and closed-loop GRPO for Alpamayo 2 Edge in AlpaSim.

    # evaluation (ODE sampling, the model as released or a checkpoint)
    python study/closed_loop/run_closed_loop.py eval  --tag baseline --scenes-file S.txt --rollouts 4
    # training (SDE exploration, GRPO on the flow-matching expert)
    python study/closed_loop/run_closed_loop.py train --tag grpo --scenes-file T.txt --iterations 30

Run with AlpaSim's virtualenv and this repo first on the path (see study/12_CLOSED_LOOP_RL.md):
    PYTHONPATH=src:study ~/Desktop/alpasim/.venv/bin/python study/closed_loop/run_closed_loop.py ...

One process does everything:
  1. loads Edge and serves it as an external AlpaSim driver on localhost:<port>
     (``edge_rl_driver.py``; the HF processor is cached, eval mode is bit-exact with the library);
  2. per iteration launches ``alpasim_wizard`` with ``driver_source=external_static`` and
     ``wizard.debug_flags.use_localhost=true``, N scenes x G rollouts, videos off for training;
  3. reads each rollout's metrics with AlpaSim's own aggregation and computes the AlpaGym
     ``progress_safety`` reward (``rewards.py``);
  4. train: group-normalised advantages per scene, one GRPO step on the expert
     (``EdgeRLPolicy.grpo_update``), checkpoint, JSONL log.

Episode shape follows AlpaGym's Alpamayo 1.5 recipe: 5 Hz control (0.2 s), poses reported
at 10 Hz, ground-truth warmup (2.2 s for Edge's 2 s camera/pose history), then P policy steps.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "study"))
sys.path.insert(0, str(REPO / "src"))

ALPASIM = Path(os.environ.get("ALPASIM_ROOT", Path.home() / "Desktop" / "alpasim"))
OUT_ROOT = REPO / "study" / "outputs" / "closed_loop"
DRIVER_CONFIG = REPO / "study" / "closed_loop" / "edge_driver_config.yaml"
CHECKPOINT = Path(os.environ.get("EDGE_MODEL", REPO / ".work" / "Alpamayo2-Edge"))
WARMUP_US = 2_200_000
CONCURRENT_EVAL: int | None = None
CONTROL_US = 200_000  # --control-hz; AlpaSim's own default (and the Edge preset) is 100_000
SIM_EXTRA: list[str] = []  # extra wizard overrides from --official-nav, --hood, --gpu

logger = logging.getLogger("closed_loop")


def wizard_command(log_dir: Path, clip_ids: list[str], rollouts: int, policy_steps: int,
                   port: int, render_video: bool, concurrent: int | None = None) -> list[str]:
    n_sim_steps = WARMUP_US // CONTROL_US + policy_steps
    return [
        "uv", "run", "alpasim_wizard", "deploy=local", "topology=1gpu",
        "driver=alpamayo2_edge", "driver_source=external_static",
        f"hydra.searchpath=[file://{REPO / 'study/closed_loop/alpasim_configs'}]",
        "+edge_rl=external_driver",  # wizard.external_services.driver = [localhost:6789]
        "wizard.debug_flags.use_localhost=true",
        f"wizard.log_dir={log_dir}",
        f"scenes.clip_ids=[{','.join(clip_ids)}]",
        f"runtime.simulation_config.n_rollouts={rollouts}",
        f"runtime.simulation_config.control_timestep_us={CONTROL_US}",
        "runtime.simulation_config.pose_reporting_interval_us=100000",
        f"runtime.simulation_config.force_gt_duration_us={WARMUP_US}",
        f"runtime.simulation_config.n_sim_steps={n_sim_steps}",
        f"eval.video.render_video={'true' if render_video else 'false'}",
        f"wizard.external_services.driver=[localhost:{port}]",
    ] + SIM_EXTRA + ([] if concurrent is None else [
        # The renderer needs one scene-cache slot per concurrent rollout (+1). Two concurrent
        # rollouts keep the driver busy (one renders while the other plans) and halve the
        # renderer's memory, leaving room for the gradients on a 24 GB card.
        f"runtime.endpoints.renderer.n_concurrent_rollouts={concurrent}",
        f"defines.nre_cache_size={concurrent + 1}"])


def run_wizard(command: list[str], log_file: Path, timeout_s: float, policy=None,
               stall_s: float = 900.0) -> int:
    """Run alpasim_wizard; kill it on timeout or when the driver gets no call for ``stall_s``."""
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", "VIRTUAL_ENV")}
    env["HF_TOKEN"] = env.get("HF_TOKEN") or (Path.home() / ".cache/huggingface/token").read_text().strip()
    log_file.parent.mkdir(parents=True, exist_ok=True)
    project = compose_project(Path(next(a for a in command if a.startswith("wizard.log_dir=")).split("=", 1)[1]))
    # docker compose names the project after the log directory ("sim" for every eval) and runs
    # with --remove-orphans, so two runs at once would delete each other's containers.
    env["COMPOSE_PROJECT_NAME"] = project
    start = time.time()
    with open(log_file, "w") as fh:
        proc = subprocess.Popen(command, cwd=ALPASIM, env=env, stdout=fh, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            time.sleep(10)
            now = time.time()
            last = max(start, getattr(policy, "last_act", 0.0))
            if now - start > timeout_s or now - last > stall_s:
                logger.error("killing wizard (%s): %.0f s since start, %.0f s since the last planning call",
                             project, now - start, now - last)
                proc.kill()
                proc.wait()
                subprocess.run(f"docker ps -aq -f name=^{project}- | xargs -r docker rm -f",
                               shell=True, check=False)
                return -9
        return proc.returncode


def compose_project(log_dir: Path) -> str:
    """Docker compose project name of one AlpaSim run, e.g. ``grpo-iter_003`` or ``eval_before-sim``."""
    return re.sub(r"[^a-z0-9_-]", "_", f"{log_dir.parent.name}-{log_dir.name}".lower())


def leftover_alpasim_projects(gpu: int) -> list[str]:
    """Compose projects of running AlpaSim renderers on ``gpu`` (containers <project>-renderer-0-1).

    A renderer on the other GPU is a parallel run, not a leftover, and is ignored."""
    out = subprocess.run(["docker", "ps", "--format", "{{.Names}}"], capture_output=True, text=True).stdout
    stale = []
    for name in out.split():
        if not name.endswith("-renderer-0-1"):
            continue
        devices = subprocess.run(["docker", "inspect", "-f", "{{json .HostConfig.DeviceRequests}}", name],
                                 capture_output=True, text=True).stdout
        ids = [d for r in (json.loads(devices or "null") or []) for d in (r.get("DeviceIDs") or [])]
        if not ids or str(gpu) in ids:
            stale.append(name[: -len("-renderer-0-1")])
    return sorted(set(stale))


def read_scenes(path: Path) -> list[str]:
    return [line.split(",")[0].strip() for line in path.read_text().splitlines()
            if line.strip() and not line.startswith("#")]


def simulate(policy, mode: str, log_dir: Path, clips: list[str], rollouts: int, steps: int,
             port: int, video: bool, timeout_s: float, dist_weight: float = 0.01, stall_s: float = 900.0):
    """One AlpaSim run; returns the per-rollout metrics dataframe (or None on failure)."""
    from closed_loop.rewards import rollout_metrics

    policy.mode = mode
    if log_dir.exists():
        shutil.rmtree(log_dir)
    t = time.time()
    concurrent = 2 if mode == "train" else CONCURRENT_EVAL  # eval: AlpaSim's 1gpu default (4) unless set
    code = run_wizard(wizard_command(log_dir, clips, rollouts, steps, port, video, concurrent),
                      log_dir.parent / f"{log_dir.name}.wizard.log", timeout_s, policy, stall_s)
    wall = time.time() - t
    if code != 0 or not (log_dir / "aggregate" / "metrics_unprocessed.parquet").exists():
        logger.error("wizard exited %s after %.0f s (log %s)", code, wall, log_dir.parent / f"{log_dir.name}.wizard.log")
        return None, wall
    return rollout_metrics(log_dir, dist_weight=dist_weight), wall


def write_eval_summary(args, out: Path, df, wall: float, clips: list[str], note: str = "") -> None:
    from closed_loop.rewards import summarize

    df.write_csv(out / "rollouts.csv")
    summary = {"tag": args.tag, "checkpoint": str(args.checkpoint), "wall_s": wall, "note": note,
               "scenes": clips, "rollouts_per_scene": args.rollouts, "policy_steps": args.policy_steps,
               "overall": summarize(df),
               "per_scene": {k[0]: summarize(g) for k, g in df.group_by("scene_key")}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("eval %s: %s", args.tag, json.dumps(summary["overall"]))


def cmd_summarize(args) -> None:
    """Rebuild rollouts.csv/summary.json from the per-rollout metrics of a run whose final
    AlpaSim aggregation did not happen (e.g. the wizard died after most rollouts finished)."""
    import polars as pl
    from closed_loop.rewards import rollout_metrics

    out = OUT_ROOT / args.tag
    files = sorted((out / "sim" / "rollouts").glob("*/*/metrics.parquet"))
    (out / "sim" / "aggregate").mkdir(parents=True, exist_ok=True)
    pl.concat([pl.read_parquet(f) for f in files]).write_parquet(out / "sim" / "aggregate" / "metrics_unprocessed.parquet")
    df = rollout_metrics(out / "sim")
    write_eval_summary(args, out, df, float("nan"), read_scenes(args.scenes_file),
                       note=f"rebuilt from {len(files)} per-rollout metric files")


def cmd_eval(args, policy, port: int) -> None:

    out = OUT_ROOT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    clips = read_scenes(args.scenes_file)
    df, wall = simulate(policy, "sde" if args.sde_eval else "eval", out / "sim", clips, args.rollouts,
                        args.policy_steps, port, args.video, args.timeout, stall_s=args.stall_s)
    if df is None:
        raise SystemExit(1)
    write_eval_summary(args, out, df, wall, clips)
    # per planning call: reasoning, course offset, own lateral motion, planned lateral offset
    (out / "policy_log.json").write_text(json.dumps(
        {sid: {"cot": policy.cots.get(sid, []), "t0": policy.t0_log.get(sid, [])}
         for sid in sorted(set(policy.cots) | set(policy.t0_log))}))
    policy.drop_sessions()


def cmd_train(args, policy, port: int) -> None:
    import numpy as np
    from closed_loop.rewards import group_advantages, summarize

    out = OUT_ROOT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    scenes = read_scenes(args.scenes_file)
    log_path = out / "train_log.jsonl"
    start = 0
    if not args.resume and log_path.exists():  # a fresh run starts a fresh log
        log_path.unlink()
    policy.probe_at = args.probe_at
    release_plan = None
    if args.resume and (out / "latest.pt").exists():
        start = policy.load(out / "latest.pt").get("iteration", -1) + 1
        for group in policy.optimizer.param_groups:  # the command line's lr wins over the checkpoint's
            group["lr"] = args.lr
        logger.info("resumed at iteration %d with lr %g", start, args.lr)
    deadline = time.time() + args.max_hours * 3600
    for it in range(start, args.iterations):
        if time.time() > deadline:
            logger.info("time budget reached before iteration %d", it)
            break
        k = args.scenes_per_iter
        if args.anchor_first:  # the first scene every iteration, the others in rotation
            rest = scenes[1:]
            clips = [scenes[0]] + [rest[(it * (k - 1) + j) % len(rest)] for j in range(min(k - 1, len(rest)))]
        else:
            clips = [scenes[(it * k + j) % len(scenes)] for j in range(min(k, len(scenes)))]
        sim_dir = out / "sims" / f"iter_{it:03d}"
        df, wall = simulate(policy, "train", sim_dir, clips, args.rollouts, args.policy_steps, port,
                            args.video, args.timeout, args.dist_weight, args.stall_s)
        if df is None:
            policy.drop_sessions()
            with open(log_path, "a") as fh:
                fh.write(json.dumps({"iteration": it, "failed": True, "wall_s": wall}) + "\n")
            continue
        advantages = group_advantages(df)
        missing = [r for r in advantages if r not in policy.grad_sum]
        rollouts = []
        for row in df.sort("scene_key", "rollout_id").iter_rows(named=True):
            videos = sorted((sim_dir / "rollouts" / row["scene_key"] / row["rollout_id"]).glob("*.mp4"))
            rollouts.append({"scene": row["scene_key"].split("@")[0], "rollout_id": row["rollout_id"],
                             "reward": round(float(row["reward"]), 4),
                             "advantage": round(advantages.get(row["rollout_id"], 0.0), 3),
                             "offroad_or_collision": float(row.get("offroad_or_collision") or 0.0),
                             "video": str(videos[0].relative_to(REPO)) if videos else None})
            r = rollouts[-1]
            logger.info("  %s rollout %s: %s  reward %+.3f  advantage %+.2f%s", r["scene"][7:15],
                        r["rollout_id"][:8], "OFF-ROAD/COLLISION" if r["offroad_or_collision"] else "on the road",
                        r["reward"], r["advantage"], f"  video {r['video']}" if r["video"] else "")
        probe_before = policy.probe_plan() if args.probe_at else None
        if probe_before is not None and release_plan is None and it == 0:
            release_plan = probe_before[0]
        info = policy.grpo_update(advantages)
        probe = None
        if probe_before is not None:
            after = policy.probe_plan()[0]
            before = probe_before[0]
            step = np.linalg.norm(after - before, axis=1)
            probe = {"reasoning": probe_before[1],
                     "end_before": before[-1].round(3).tolist(), "end_after": after[-1].round(3).tolist(),
                     "this_update_max_shift_m": float(step.max()),
                     "this_update_lateral_shift_at_3s_m": float(after[29, 1] - before[29, 1])}
            if release_plan is not None:
                probe["since_release_max_shift_m"] = float(np.linalg.norm(after - release_plan, axis=1).max())
                probe["since_release_lateral_shift_at_3s_m"] = float(after[29, 1] - release_plan[29, 1])
            logger.info("  probe (same input, same seed, reasoning %r): this update moved the plan by up to "
                        "%.3f m (lateral at 3 s %+.3f m, + = left)%s", probe_before[1][:60],
                        probe["this_update_max_shift_m"], probe["this_update_lateral_shift_at_3s_m"],
                        "" if "since_release_max_shift_m" not in probe else
                        "; since the release: up to %.3f m (lateral at 3 s %+.3f m)" % (
                            probe["since_release_max_shift_m"], probe["since_release_lateral_shift_at_3s_m"]))
        record = {"iteration": it, "scenes": clips, "wall_s": wall, "update": info, "lr": args.lr,
                  "rollouts": rollouts,
                  "dist_weight": args.dist_weight, "anchor_first": args.anchor_first, "kl_beta": args.kl_beta,
                  "missing_grad": len(missing), "train_rollouts": summarize(df), "probe": probe,
                  "per_scene_reward": {k_[0]: [round(float(x), 4) for x in g["reward"].to_list()]
                                       for k_, g in df.group_by("scene_key")},
                  "mean_logp_per_step": float(np.mean([policy.logp_sum[s] / policy.steps[s]
                                                       for s in policy.steps])) if policy.steps else None}
        with open(log_path, "a") as fh:
            fh.write(json.dumps(record) + "\n")
        df.write_csv(sim_dir.parent / f"iter_{it:03d}_rollouts.csv")
        logger.info("iter %d: reward %.3f  collisions %.2f  offroad %.2f  update %s  (%.0f s)", it,
                    record["train_rollouts"]["reward"], record["train_rollouts"].get("collision_any", float("nan")),
                    record["train_rollouts"].get("offroad", float("nan")), info, wall)
        policy.drop_sessions()
        policy.save(out / "latest.pt", {"iteration": it})
        if (it + 1) % args.save_every == 0 or it + 1 == args.iterations:
            shutil.copy(out / "latest.pt", out / f"iter_{it:03d}.pt")
        if not args.keep_sims:
            for rollout_dir in (sim_dir / "rollouts").glob("*/*"):
                for f in rollout_dir.glob("*.asl"):
                    f.unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["eval", "train", "summarize"])
    parser.add_argument("--tag", required=True)
    parser.add_argument("--scenes-file", type=Path, required=True)
    parser.add_argument("--rollouts", type=int, default=4, help="rollouts per scene (GRPO group size)")
    parser.add_argument("--policy-steps", type=int, default=30, help="closed-loop policy steps at 5 Hz")
    parser.add_argument("--checkpoint", type=Path, default=None, help="EdgeRLPolicy .pt to load")
    parser.add_argument("--video", action="store_true",
                        help="render one front-camera video per rollout (eval and train; adds ~10-20 s "
                             "per rollout). Saved as sims/iter_XXX/rollouts/<scene>/<rollout>/*.mp4 in "
                             "training, sim/rollouts/... in eval")
    parser.add_argument("--sde-eval", action="store_true",
                        help="eval with the training-time SDE sampler (no gradients) instead of the ODE")
    parser.add_argument("--timeout", type=float, default=3 * 3600)
    parser.add_argument("--stall-s", type=float, default=900.0,
                        help="kill AlpaSim after this many seconds without a planning call "
                             "(raise it when pausing in the debugger)")
    parser.add_argument("--concurrent", type=int, default=None,
                        help="eval: concurrent rollouts (AlpaSim 1gpu default 4; 2 needs less GPU memory)")
    parser.add_argument("--port", type=int, default=6789, help="port of the Edge driver this script serves")
    # simulation setup (defaults: the AlpaGym-style setup used for the GRPO runs)
    parser.add_argument("--control-hz", type=int, default=5, choices=[5, 10],
                        help="planning rate; 10 is AlpaSim's default and its Edge preset. "
                             "--policy-steps counts planning steps at this rate")
    parser.add_argument("--candidates", type=int, default=1,
                        help="eval: trajectory samples per planning call; >1 picks the one closest "
                             "laterally to the previous plan (AlpaSim's Edge preset uses 6)")
    parser.add_argument("--official-nav", action="store_true",
                        help="recorded V5 turn-by-turn text and the RECORDED route instead of text "
                             "classified from the map route (the Edge preset's navigation)")
    parser.add_argument("--hood", action="store_true",
                        help="render the public carline ego hoods into the cameras (Edge preset)")
    parser.add_argument("--official", action="store_true",
                        help="shorthand for --control-hz 10 --candidates 6 --official-nav --hood")
    parser.add_argument("--force-cot", default=None,
                        help="eval: replace Edge's own reasoning with this text every step, "
                             "e.g. '<NOMINAL>' (teacher forcing; the trajectory is still sampled)")
    parser.add_argument("--history-tokens", default=None, choices=["straight"],
                        help="eval: show the model a straight constant-speed ego history in its "
                             "prompt; the plan is still decoded from the true history (copycat test)")
    parser.add_argument("--gpu", type=int, default=0, choices=[0, 1],
                        help="GPU for AlpaSim's containers; run this script with CUDA_VISIBLE_DEVICES "
                             "on the same GPU. GPU 1 uses wizard ports 7000+ so two runs can overlap")
    # training
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--scenes-per-iter", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--noise-level", type=float, default=1.5)
    parser.add_argument("--sde-steps", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--max-hours", type=float, default=100.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dist-weight", type=float, default=0.01,
                        help="training reward: weight of the distance-to-logged-path penalty (AlpaGym 0.01)")
    parser.add_argument("--kl-beta", type=float, default=0.0,
                        help="train: weight of KL(policy || released expert) per SDE step "
                             "(Flow-GRPO style; AlpaGym's recipe uses 0)")
    parser.add_argument("--anchor-first", action="store_true",
                        help="train on the first scene of --scenes-file in every iteration")
    parser.add_argument("--keep-sims", action="store_true")
    parser.add_argument("--probe-at", type=int, default=None,
                        help="capture the N-th planning call of the first rollout and, after each "
                             "update, re-plan it (same seed) to show how far the update moved the plan")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    if args.command == "summarize":
        cmd_summarize(args)
        return
    stale = leftover_alpasim_projects(args.gpu)
    if stale:
        # A stopped debug session kills this process but not AlpaSim's containers; a leftover
        # renderer holds ~11 GB of GPU 0 and makes every rollout of the new run fail (CUDA OOM).
        names = " ".join(f"$(docker ps -aq -f name=^{p}-)" for p in stale)
        raise SystemExit(f"AlpaSim containers from an earlier run are still running: {stale}. "
                         f"Remove them first:\n    docker rm -f {names}")
    global CONCURRENT_EVAL, CONTROL_US
    CONCURRENT_EVAL = args.concurrent
    if args.official:
        args.control_hz, args.candidates, args.official_nav, args.hood = 10, 6, True, True
    CONTROL_US = 1_000_000 // args.control_hz
    if args.official_nav:
        SIM_EXTRA.extend(["nav_instruction=v5_anonymized", "runtime.simulation_config.route_generator_type=RECORDED",
                          "runtime.simulation_config.nav_instruction.source=recorded",
                          "runtime.simulation_config.nav_instruction.route_index_dir=/mnt/route"])
    if args.hood:
        SIM_EXTRA.append("+ego_textures=public_carline_transformed")
    if args.gpu != 0:
        SIM_EXTRA.extend([f"wizard.baseport={6000 + 1000 * args.gpu}"] + [
            f"services.{s}.gpus=[{args.gpu}]" for s in ("renderer", "physics", "trafficsim", "driver")])
    driver_overrides = [] if args.candidates == 1 else [
        f"model.num_trajectory_samples={args.candidates}",
        "model.trajectory_selection.strategy=CLOSEST_LATERAL"]
    from closed_loop.edge_rl_driver import start_driver, stop_driver

    out = OUT_ROOT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))
    server, policy = start_driver(DRIVER_CONFIG, CHECKPOINT, args.port, out / "driver",
                                  {"sde_steps": args.sde_steps, "noise_level": args.noise_level,
                                   "lr": args.lr, "trainable": args.command == "train"
                                   or args.checkpoint is not None}, driver_overrides)
    policy.force_cot = args.force_cot
    if args.command == "train" and args.kl_beta > 0:
        policy.enable_kl(args.kl_beta)
    policy.history_tokens = args.history_tokens
    if args.checkpoint is not None:
        policy.load(args.checkpoint, with_optimizer=False)
        logger.info("loaded expert weights from %s", args.checkpoint)
    try:
        (cmd_eval if args.command == "eval" else cmd_train)(args, policy, args.port)
    finally:
        stop_driver(server)


if __name__ == "__main__":
    main()

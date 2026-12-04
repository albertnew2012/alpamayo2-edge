# 12 — Closed-loop evaluation and closed-loop GRPO for Alpamayo 2 Edge

This document covers the key steps: how Edge is driven in a simulator, how its plans are
scored, and how the flow-matching expert was trained with GRPO from those scores. The
results and the before/after comparison are in
[13_CLOSED_LOOP_RL_REPORT.md](13_CLOSED_LOOP_RL_REPORT.md).

**Outcome in one line:** the pipeline works end to end (closed-loop evaluation, exact
Flow-GRPO log-probs, GRPO updates that move behaviour in the rewarded direction). The first
training run, with 4 scenes and no KL anchor, fixed its target scene in training but learned
a global left bias that made closed-loop evaluation worse. The report quantifies it and
section 5 there lists the fixes. The concepts (what RL and GRPO
are, and why an advantage times a log-prob moves a policy) are in
[11_RL_EXPLAINED.md](11_RL_EXPLAINED.md).

| | |
|---|---|
| simulator | [AlpaSim](https://github.com/NVlabs/alpasim) at `~/Desktop/alpasim` (neural-reconstruction scenes, physics, MPC controller, AlpaSim's own scoring) |
| recipe followed | [AlpaGym](https://github.com/NVlabs/alpagym) (NVIDIA's closed-loop RL on AlpaSim for Alpamayo 1.5): reward, episode shape, group size, no KL; Flow-GRPO SDE log-probs; Qwen-Drive's low-frequency noise |
| code (this repo) | [`closed_loop/edge_rl_policy.py`](closed_loop/edge_rl_policy.py), [`closed_loop/edge_rl_driver.py`](closed_loop/edge_rl_driver.py), [`closed_loop/rewards.py`](closed_loop/rewards.py), [`closed_loop/run_closed_loop.py`](closed_loop/run_closed_loop.py), [`closed_loop/make_report.py`](closed_loop/make_report.py), [`closed_loop/check_policy.py`](closed_loop/check_policy.py) |
| debug configs | **5a**–**5f** in `.vscode/launch.json` (all `justMyCode` + `stopOnEntry`) |
| outputs | `study/outputs/closed_loop/<tag>/` (per-rollout CSV, summaries, AlpaSim logs and videos, checkpoints) and `study/outputs/closed_loop/report/` |
| hardware | one RTX 3090 (GPU 0) for the renderer, physics and the Edge driver together; GPU 1 left to the desktop |

---

## 1. Install AlpaSim once

```bash
sudo apt-get install -y git-lfs && git lfs install
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y   # Rust, for utils_rs
cd ~/Desktop && git clone https://github.com/NVlabs/alpasim.git && cd alpasim
git lfs pull
source setup_local_env.sh          # uv workspace, gRPC stubs, Rust extension
bash data/download_vavam_assets.sh --model vavam-b   # weights of AlpaSim's default driver
```

Two things on this machine needed fixing:

- **`~/.bashrc` exports `CUDA_VISIBLE_DEVICES`** (both GPU UUIDs, desktop GPU first). The
  wizard refuses to start with it set, because it assigns GPUs to its containers itself, so
  every wizard command runs as `env -u CUDA_VISIBLE_DEVICES …`. The driver process in
  this repo pins GPU 0 by UUID (`GPU-21a560c3-…`), because the `.bashrc` order makes
  `cuda:0` the desktop GPU.
- **Scene access:** the NuRec dataset is gated. Click "Agree" once on
  [its page](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec)
  (it is auto-approved). Each scene is about 1.5 GB.

The first run pulls about 14 GB of renderer image and builds the simulator base image
(about 80 GB on disk in total).

## 2. Edge as an external AlpaSim driver

AlpaSim normally launches its own Edge driver container (`driver=alpamayo2_edge`). Here the
driver runs on the host, in this repo, because RL needs access to the expert's gradients:

```
alpasim_wizard … driver=alpamayo2_edge driver_source=external_static \
    wizard.debug_flags.use_localhost=true \                       # containers on the host network
    hydra.searchpath=[file://<repo>/study/closed_loop/alpasim_configs] +edge_rl=external_driver
```

- `driver=alpamayo2_edge` still selects Edge's runtime settings: 6 cameras at 1080p,
  10 Hz frames, and 2.2 s of logged driving before Edge takes over, which fills its
  2 s history.
- `driver_source=external_static` skips the driver container.
- `+edge_rl=external_driver` is a 5-line YAML that points the runtime at `localhost:6789`.
  Hydra cannot set the null default `wizard.external_services` from the command line, so a
  config file is required.

[`edge_rl_driver.py`](closed_loop/edge_rl_driver.py) reuses AlpaSim's gRPC service and its
Edge adapter (camera buffering, frame selection, ego history, plan selection), and swaps
the model call for the RL policy. It also tags every prediction with its session uuid. An
AlpaSim session is one rollout, and the uuid is the rollout's directory name, which is how
gradients are matched to rewards.

**A 1.4 s speed-up.** `alpamayo2_edge.helper.prepare_model_inputs` reloads the Hugging
Face processor from disk on every call: 1.5 s of its 1.6 s (cProfile). AlpaSim's own Edge
driver pays this every planning step (2.3 s per step, of which the renderer is 0.16 s). The
policy caches the processor at runtime, with no change to the library source, so a step
costs about 1.0 s (eval) or 1.2 s (train).

**Eval mode is the library.** `EdgeRLPolicy.act` in `eval` mode calls
`sample_trajectories_from_data` itself, with the same seed handling as AlpaSim's adapter.
`check_policy.py` (config 5a) confirms an identical trajectory (max difference 0.0 m) and
identical reasoning.

## 3. Episodes and reward (AlpaGym's recipe)

| | AlpaGym (Alpamayo 1.5) | here (Edge) |
|---|---|---|
| control rate | 5 Hz (`control_timestep_us: 200000`) | same |
| pose reporting | 10 Hz | same (Edge needs 20 poses at 0.1 s) |
| logged-driving warm-up | 1.6 s | 2.2 s (Edge's 2 s history) |
| closed-loop policy steps per episode | 22 | 24 in training, 40 (8 s) in evaluation |
| rollouts per scene (GRPO group) | 6 | 6 |
| scenes per update | 6 prompts | 2. Phase A (iterations 0–24): the scene that fails at baseline every time, plus one of three others in rotation. Phase B (25+): all four in equal rotation, after phase A taught a global left bias (see the report) |
| reward | `progress − 10·collision − 5·offroad − 0.01·dist_to_gt` | same |
| optimisation | GRPO, 1 iteration per batch, `kl_beta: 0`, lr 1e-4 | same structure, lr 5e-5 |

Per-rollout metrics come from AlpaSim's own eval code
([`rewards.py`](closed_loop/rewards.py)): `aggregate_and_write_metrics_results_txt` with
AlpaSim's default modifiers, plus "stop scoring once 4 m off the logged path". These are
the numbers its `results-summary.json` averages.

## 4. What is trained, and how the log-probs work

Only the **flow-matching expert** (198.8 M parameters) is trained. The VLM, which reads the
cameras, history and route and writes the reasoning, is frozen. This follows Qwen-Drive's
RL stage and AlpaGym's diffusion-policy setting, and it fits a 24 GB card: weights plus fp32
master copy plus Adam states come to about 9 GB next to the renderer.

**Stochastic sampler** ([`edge_rl_policy.py`](closed_loop/edge_rl_policy.py)). Edge's flow
runs from t = 0 (noise) to t = 1 (plan), with x_t = t·x₁ + (1−t)·ε and v = x₁ − ε. Flow-GRPO
turns the ODE into an SDE with the same marginals:

```
dx = [v − σ_t² (x − t v) / (2 (1 − t))] dt + σ_t dW,      σ_t = a · sqrt((1 − t) / t)
```

- **Which steps are stochastic:** the first 6 of the 10 Euler steps stay deterministic. The
  last 4 (t = 0.6 … 0.9) are Euler–Maruyama draws.
- **Noise shape:** following Qwen-Drive, the noise lies in the span Φ of the first 6
  cosine modes over the 64 waypoints, per channel (acceleration, curvature).
- **Log-prob:** the Gaussian density of Φᵀ(x′ − mean) / std, a 12-dimensional draw per
  step, 48 per planning call.
- **Why low-frequency:** isotropic per-waypoint noise did almost nothing. Measured with the
  reasoning and starting noise fixed, the end-point spread went 1.45 → 1.50 m. A few smooth
  modes give coherent manoeuvre changes instead (config 5a, section 3):

| noise level a | end-point spread from the SDE alone |
|---|---|
| 0.5 | 0.35 m |
| 1.0 | 0.63 m |
| **1.5** (used) | 0.83 m |
| 2.0 | 0.98 m |

**Gradient bookkeeping.** In `train` mode every planning call backpropagates its log-prob
through the expert (the VLM's KV cache is a constant) and adds the gradient to a buffer for
its session. When the episodes of an iteration end, AlpaSim scores them. Then:

```
A_e = (R_e − mean_group(R)) / std_group(R)          (group = the 6 rollouts of one scene)
∇J  = Σ_e A_e · Σ_t ∇ log π(a_t | s_t)  /  Σ_e T_e    (mean over policy steps, as AlpaGym)
```

One AdamW step on the fp32 master weights follows (gradient clipped at norm 1), and the
weights are copied back to the bf16 model. This is exact on-policy GRPO: the importance
ratio is 1 and the PPO clip never activates, which is what AlpaGym's
`grpo_optimization_iterations: 1` gives on fresh data.

**Sign check** (config 5a, section 4): with the reward "end further left", 4 iterations
move the mean end point from −4.81 m to −2.51 m.

## 4b. Fitting it on one 24 GB card (what failed first)

- **The renderer takes most of the card.** With AlpaSim's `1gpu` defaults (4 concurrent
  rollouts, 5 scene-cache slots) NuRec held 15 GB, next to 6.4 GB for Edge. The fp32 master
  weights, the Adam state and the per-episode gradient sums therefore live in CPU RAM
  (9.6 GB for 12 episodes). The optimizer step runs on the CPU once per iteration (~2 s), and
  each planning call copies its bf16 gradient to the CPU (~0.3 s).
- **The cache needs one slot per concurrent rollout, not per scene.** Capping it at
  "scenes + 1" made every rollout fail with `RESOURCE_EXHAUSTED: all 3 cache slots are
  in-use`. Training runs now use 2 concurrent rollouts with 3 slots. Two are enough to keep
  the driver busy, because one renders while the other plans. Measured: renderer 10.4 GB +
  driver 10.9 GB.
- **A broken artifact can stall a run forever.** `clipgt-0fa7060f` (26.04 artifact) fails to
  load in NRE 26.04 (`UnpicklingError`), and the runtime retried its rollouts without
  moving on. Scenes are now drawn from clips whose newest artifact is 26.01, matching the
  suite NVIDIA pins. The orchestrator also kills a run after 15 minutes with no planning call.
- **Measured cost per planning call** in training: about 0.20 s input preparation + 1.42 s
  policy (VLM, reasoning, expert with 4 SDE steps, backward, gradient copy) = 1.63 s.
  One iteration (12 episodes × 24 steps + ~2.5 min of AlpaSim start-up) takes 12.3 min.

## 5. Run it

```bash
cd ~/Desktop/alpamayo2-edge
export PY=~/Desktop/alpasim/.venv/bin/python
export RUN="env CUDA_VISIBLE_DEVICES=GPU-21a560c3-0d65-b2ac-0e12-0a1b0a21f944 PYTHONPATH=src:study"

$RUN $PY study/closed_loop/check_policy.py                                    # 5a, ~3 min
$RUN $PY study/closed_loop/run_closed_loop.py train --tag smoke --scenes-file \
     study/closed_loop/scenes/smoke.txt --rollouts 4 --policy-steps 20 --scenes-per-iter 1 \
     --iterations 3 --lr 1e-4 --dist-weight 0.1 --probe-at 10 --stall-s 7200      # 5b, ~14 min
$RUN $PY study/closed_loop/run_closed_loop.py eval --tag eval_before \
     --scenes-file study/closed_loop/scenes/screen12.txt --rollouts 4 --policy-steps 40 --video      # 5c
$RUN $PY study/closed_loop/run_closed_loop.py train --tag grpo \
     --scenes-file study/closed_loop/scenes/train.txt --rollouts 6 --policy-steps 24 \
     --scenes-per-iter 2 --iterations 60 --lr 1e-4 --noise-level 1.5 --anchor-first --max-hours 9 --resume                   # 5d
$RUN $PY study/closed_loop/run_closed_loop.py eval --tag eval_after --checkpoint \
     study/outputs/closed_loop/grpo/final.pt --concurrent 2 --scenes-file study/closed_loop/scenes/screen12.txt \
     --rollouts 4 --policy-steps 40 --video                                                    # 5e
$PY study/closed_loop/make_report.py --before eval_before --after eval_after --train grpo \
     --train-scenes study/closed_loop/scenes/train.txt --noise-baseline screen_baseline        # 5f
```

Further runs used in the report: `eval --tag eval_iter014 --checkpoint …/iter_014.pt --concurrent 2`
(5g), `checkpoint_curve.py` (5h), `select_train_scenes.py` (5i), `summarize --tag eval_after`
(5j: rebuilds a summary from per-rollout metrics when AlpaSim died late in a run) and
`eval --sde-eval` (5k: the training-time sampler, no gradients).

`run_closed_loop.py` starts the driver, launches one AlpaSim run per iteration, reads the
metrics, updates and checkpoints. `--resume` continues from `grpo/latest.pt`. If a run
crashes and leaves containers behind: `docker ps -a`, then `docker rm -f <names>`.

## 6. Where to put breakpoints

| file : function | what to inspect |
|---|---|
| `edge_rl_policy.py : EdgeRLPolicy._sde_sample_actions` | `sigma`, `std`, `mean`, `coeff` (the 12 standard-normal draws), `logp` at each of the 4 stochastic steps |
| `edge_rl_policy.py : EdgeRLPolicy._accumulate` | `flat` (one planning call's gradient), `self.grad_sum[session]` growing during an episode |
| `edge_rl_driver.py : EdgeRLModel._predict_one` | `prepared["sample"]` (what AlpaSim's cameras became), `extra["cot"]` (the reasoning) |
| `rewards.py : rollout_metrics` | `df`: one row per rollout with progress, collision, offroad, distance, reward |
| `rewards.py : group_advantages` | per-scene reward lists and the advantages |
| `edge_rl_policy.py : EdgeRLPolicy.grpo_update` | `g` (the GRPO gradient), `grad_norm`, the weight drift |

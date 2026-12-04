# 13 — Report: closed-loop evaluation and closed-loop GRPO of Alpamayo 2 Edge

How the pipeline is built and run: [12_CLOSED_LOOP_RL.md](12_CLOSED_LOOP_RL.md).
What RL and GRPO are: [11_RL_EXPLAINED.md](11_RL_EXPLAINED.md).
All numbers below come from runs on this machine (one RTX 3090), 2026-11-21/22.

## Summary

**What was built.** A working closed-loop pipeline for Alpamayo 2 Edge on one RTX 3090:

- **Simulator:** AlpaSim (NVIDIA's simulator).
- **Driver:** Edge plugged in as an external driver from this repo, bit-exact with the
  library.
- **RL method:** GRPO on the flow-matching expert, following NVIDIA's AlpaGym recipe for
  Alpamayo 1.5:
  - its reward (progress − 10·collision − 5·off-road − 0.01·distance to the logged path);
  - its episode shape (5 Hz, short episodes);
  - groups of 6 rollouts, no KL term;
  - Flow-GRPO SDE log-probs, with Qwen-Drive's low-frequency noise.

**Baseline.** On 12 random scenes from Edge's own closed-loop suite, 48 rollouts of 8 s:
4–6 % off-road, no collisions, ~1.2 m from the logged path. Every failure was in one scene: a
straight road just after an intersection, where Edge drifts ~1–1.5 m left of the human's path
and clips the road edge.

**Training.** 37 GRPO iterations, 444 rollouts, about 7.5 h:

- **In training it worked:** the failing scene went from ~1/6 to 5–6/6 rollouts on the road.
- **But it overfit:** the expert learned a global leftward bias.
- **Rebalancing came too late:** equal scene rotation plus a stronger distance term
  reduced the bias but did not remove it.

**Before vs after** (same 12 scenes, 4 rollouts each, deterministic sampling as deployed):

| | release | after GRPO | |
|---|---|---|---|
| off-road or collision | 4.2 % | **21.3 %** | worse |
| distance to the logged path, held-out scenes | 0.94 m | **2.16 m** | worse |
| progress | 0.46 | 0.47 | same |
| the failing scene: off-road | 2 / 4 | 2 / 4 | not fixed |
| best intermediate checkpoint (iteration 14) | | 4.2 %, reward 0.235 vs 0.237 | neutral |

**Bottom line:**

- This first run of closed-loop RL made Edge worse, not better.
- The most likely cause is the setup rather than the method: 4 training scenes, one of
  them in half the updates, no anchor to the original policy, and training episodes
  shorter than the evaluation's. (That's my reading; a second run with those fixed would
  test it.)
- Held-out drift grows steadily with training, which shows the evaluation is sensitive
  enough to catch it.
- Section 5 lists what to change.
- The pipeline, the logs and the checkpoints are ready for a second run.

---

## 1. Setup

| | |
|---|---|
| simulator | AlpaSim (NVlabs, main at 2026-11-21): NuRec neural reconstructions of real drives (renderer NRE 26.04), physics, an MPC controller that follows the plan, and AlpaSim's own scoring |
| model | Alpamayo 2 Edge (`.work/Alpamayo2-Edge`, HF revision f8951d09), this repo's code, served as an external AlpaSim driver ([`edge_rl_driver.py`](closed_loop/edge_rl_driver.py)); bit-exact with the library in eval mode |
| scenes | 12 drawn at random (seed 0) from `public_2601_eval_filtered`, the suite of Edge's model card, keeping clips whose newest artifact is 26.01 ([`scenes/screen12.txt`](closed_loop/scenes/screen12.txt)) |
| evaluation protocol | per scene 4 rollouts, 2.2 s of logged driving, then 40 Edge planning steps at 5 Hz (8 s closed loop), poses at 10 Hz, ODE sampling (the released inference) |
| reward (AlpaGym `progress_safety`) | progress − 10·collision − 5·off-road − 0.01·distance to the logged path |
| trained part | the flow-matching expert only (198.8 M of 2.65 B parameters); the VLM, which writes the reasoning, is frozen |

AlpaSim metrics used throughout:
- **off-road / collision:** 1 if it happened in the rollout. Scoring stops at the first
  incident, or once the car is 4 m from the logged path.
- **progress:** fraction of the logged route covered.
- **distance to the logged path:** in metres, averaged over the scored part.
- **wrong lane:** 1 if the car was ever in a lane AlpaSim considers wrong.

## 2. Baseline: the released Edge in closed loop

48 rollouts (12 scenes × 4), screening run `screen_baseline`:

| metric | value |
|---|---|
| off-road | **6.3 %** (3 of 48), all in one scene |
| collisions | 0 % |
| progress | 0.46 |
| distance to the logged path | 1.05 m |
| wrong lane | 33 % (5 scenes, mostly every rollout) |
| reward | 0.139 |

Per scene (mean of 4 rollouts):

| scene | off-road | progress | dist. to log (m) | wrong lane | driven (m) |
|---|---|---|---|---|---|
| 04749bb9 | 0 | 0.53 | 0.75 | 0 | 242 |
| **39973d65** | **0.75** | 0.25 | 1.19 | 0.25 | 68 |
| 49d7436d | 0 | 0.60 | 0.73 | 0 | 118 |
| 4ce9f18b | 0 | 0.25 | 1.57 | 0 | 35 |
| 6fb661c5 | 0 | 0.55 | 0.51 | 1 | 109 |
| 70e1ccff | 0 | 0.92 | 2.55 | 0 | 82 |
| 7cccce33 | 0 | 0.51 | 0.63 | 1 | 138 |
| 82b313db | 0 | 0.12 | 0.06 | 0 | 8 |
| 97a2e621 | 0 | 0.57 | 3.09 | 0 | 63 |
| c4a47034 | 0 | 0.44 | 0.40 | 0 | 63 |
| c7c58600 | 0 | 0.32 | 0.58 | 0.75 | 20 |
| d7a656c2 | 0 | 0.49 | 0.50 | 1 | 83 |

**Edge rarely fails, and repeatably when it does:** 3 incidents in 4.1 km, all in one
scene; the other 11 scenes had none. The model card reports ~15 km per at-fault incident
over 875 scenes. Our 12-scene sample is too small to compare rates, but it shows the same
picture: failures are rare and concentrated.

**The failure** (`39973d65`, figure below; top row off-road, bottom row on the road):

- **The situation:** a straight, flat road just after an intersection. The margin is small
  even for the human's own path: 0.1–0.5 m between the car's outline and the lane boundary
  (AlpaSim's `min_distance_to_lane_boundary_m`).
- **The off-road rollouts:** Edge's reasoning says *"Change lanes to the left to continue
  straight along our route, as the right lane is designated for right turns only"*. From
  ~3.6 s the car drifts steadily **left** of the human's path, about 1 m per second
  sideways. By +5.2 s it is 0.8–1.6 m off and its outline touches a mapped road edge.
  AlpaSim then counts off-road: the car is in no lane fully and touches a road edge.
  All failures in all runs happen at +5.2 s.
- **The on-road rollouts:** they stay within 0.4 m of the human's path, with the plan
  following the route.

*(Corrected 2026-11-26: an earlier version of this report said the failing car stayed "0.5 m
too far right". The per-timestep metrics and the map view of the 5b videos show the drift
is to the left.)*

The outcome hinges on about a metre of lateral position, which the expert's curvature
output controls directly.

![baseline failure](outputs/closed_loop/report/hard_scene_baseline_frames.png)

**Sanity check against AlpaSim's own Edge driver.** On the tutorial scene, the managed
`driver=alpamayo2_edge` (10 Hz control) drove 78 m with no incident and 4.4 m from the log.
Our driver is the same model code, the same adapter and the same seed handling (checked
bit-exact on a dataset clip), with the processor cached.

## 3. Training run

Training scenes, chosen by baseline failure, then reward spread ([`select_train_scenes.py`](closed_loop/select_train_scenes.py)):

- `39973d65` (the failure);
- `97a2e621` (3.1 m from the log);
- `c7c58600`;
- `04749bb9`.

The other 8 scenes are **held out**. Each iteration runs 2 scenes × 6 rollouts × 24 policy
steps with SDE exploration, then takes one GRPO step. That is about 12 minutes on the 3090.

| phase | iterations | schedule | lr | distance weight in the reward |
|---|---|---|---|---|
| A | 0–7 | the failing scene every iteration + one other in rotation | 5e-5 | 0.01 |
| A | 8–24 | same | 1e-4 (AlpaGym's value; the weights had moved only 0.36 % in 8 steps) | 0.01 |
| B | 25–26 | all 4 scenes in equal rotation | 5e-5 | 0.01 |
| B | 27–end | all 4 scenes in equal rotation | 5e-5 | 0.1 |

![training curves](outputs/closed_loop/report/training_curves.png)

What happened:

1. **The failure got fixed in training.** On `39973d65`, the share of the 6 exploration
   rollouts that stayed on the road averaged **1.3/6 in iterations 0–8** and **2.7/6 in
   iterations 9–15**. It reached 5/6 and then **6/6** at iterations 19–20. `c7c58600`
   improved too (mean reward 0.086 → 0.15).
2. **Then it overfit.** From iteration ~17 every rollout on `04749bb9`, a fast road that
   never failed at baseline, ran ~4 m from the logged path (baseline 0.75 m), and one went
   off-road. The failing scene supplied half of every update, and "steer a bit left" is
   what fixes it, so the expert learned a global leftward bias. This is the classic way
   RL on a small scene set goes wrong.
3. **Rebalancing (phase B).** Equal rotation over the 4 scenes cut the failing scene to a
   quarter of the updates. A stronger distance-to-log term (0.1 instead of 0.01, AlpaGym's
   `distance_to_gt` term) gave groups whose rollouts all deviate alike a signal to come
   back.
   - **Why it was needed:** on `04749bb9` all 6 rollouts deviated by ~3.7 m, so with the
     weak term the group was nearly flat and GRPO had nothing to push against.

## 4. Before vs after (closed-loop evaluation)

Same protocol for every policy: 12 scenes × 4 rollouts × 8 s closed loop, deterministic
(ODE) sampling, as Edge is deployed. `eval_before` is a fresh run of the release, separate
from the screening run that chose the training scenes. That removes the
regression-to-the-mean bias of re-testing scenes picked for being bad. The screening run
serves as a second baseline, which measures run-to-run noise.

| | release | final GRPO policy (iteration 36) | difference [95 % CI] |
|---|---|---|---|
| **off-road or collision** | 4.2 % | **21.3 %** | +16.7 pp [0.0, +37.5] |
| off-road | 4.2 % | 19.1 % | +14.6 pp [−2.1, +35.4] |
| collision | 0 % | 2.1 % (1 rollout) | +2.1 pp [0, +8.3] |
| progress | 0.459 | 0.469 | +0.004 [−0.07, +0.08] |
| distance to the logged path | 1.32 m | **2.16 m** | +0.79 m [−0.17, +1.75] |
| reward (AlpaGym `progress_safety`) | 0.237 | **−0.723** | −0.94 [−2.07, −0.00] |
| km per at-fault incident | 2.1 | 0.38 | |

- **Rollouts:** 48 before, 47 after. One rollout was lost to a renderer out-of-memory
  error; the other 47 were aggregated with AlpaSim's own code.
- **Intervals:** bootstrap over scenes, resampling the rollouts within each scene.

Noise floor, the two runs of the release: off-road or collision 6.3 % vs 4.2 % (−2.1 pp
[−10.4, +2.1]); distance 1.05 vs 1.32 m (+0.28 [−0.02, +0.66]); reward 0.139 vs 0.237.

**Split by scene type:**

| | training scenes (4) | held-out scenes (8) |
|---|---|---|
| off-road or collision | 12.5 % → 31.3 % | **0 % → 16.1 %** |
| distance to the logged path | 2.10 → 2.15 m | **0.94 → 2.16 m** (+1.16 [−0.05, +2.33]) |
| progress | 0.40 → 0.45 | 0.49 → 0.48 |

**Per scene** (mean of the rollouts; ★ = training scene):

| scene | incidents before → after | progress before → after | distance (m) before → after |
|---|---|---|---|
| ★ 39973d65 (the failure) | 0.50 → 0.50 | 0.31 → 0.32 | 1.48 → 0.87 |
| ★ 97a2e621 | 0 → 0.25 (1 collision) | **0.47 → 0.70** | 4.05 → 2.59 |
| ★ c7c58600 | 0 → 0 | **0.29 → 0.43** | 0.82 → 1.15 |
| ★ 04749bb9 | 0 → **0.50** | 0.55 → 0.34 | 2.03 → 4.01 |
| 7cccce33 | 0 → **1.00** | 0.51 → 0.47 | 0.73 → 2.90 |
| 70e1ccff | 0 → 0.25 | 0.91 → 0.92 | 2.80 → 0.87 |
| 49d7436d | 0 → 0 | 0.61 → 0.34 | 0.74 → **4.08** |
| c4a47034 | 0 → 0 | 0.43 → 0.52 | 0.46 → **3.72** |
| 4ce9f18b | 0 → 0 | 0.25 → 0.24 | 1.81 → **3.73** |
| 6fb661c5 | 0 → 0 | 0.56 → 0.59 | 0.37 → 0.90 |
| 82b313db | 0 → 0 | 0.12 → 0.16 | 0.02 → 0.13 |
| d7a656c2 | 0 → 0 | 0.51 → 0.51 | 0.56 → 0.41 |

![per scene](outputs/closed_loop/report/per_scene.png)

**What the trained policy does** (held-out `7cccce33`, figure below; top row the release,
bottom row after GRPO):

- **The scene:** the road bends right.
- **The release** follows the bend.
- **The trained expert** keeps going nearly straight, too little right curvature, and
  leaves the road. All 4 rollouts do this. By 9 s its reasoning reads *"Steer left across
  the centerline into the adjacent lane…"*.

It is the left bias learned in phase A, now on a scene that was never trained.

![held-out failure after RL](outputs/closed_loop/report/heldout_7cccce33_before_after.png)

Videos (front camera with AlpaSim's overlay: map, plan, reasoning, live metrics):

| scene | release | after GRPO |
|---|---|---|
| 7cccce33 (held out) | [no incident](outputs/closed_loop/report/videos/7cccce33_before.mp4) | [off-road on the bend](outputs/closed_loop/report/videos/7cccce33_after.mp4) |
| 39973d65 (the failure) | [off-road at the lane jog](outputs/closed_loop/report/videos/39973d65_before.mp4) | [on the road](outputs/closed_loop/report/videos/39973d65_after.mp4) |
| 04749bb9 (training) | [no incident](outputs/closed_loop/report/videos/04749bb9_before.mp4) | [drifts left, off-road](outputs/closed_loop/report/videos/04749bb9_after.mp4) |

### Along the run: was any checkpoint better?

The same evaluation for two intermediate checkpoints
([`checkpoint_curve.py`](closed_loop/checkpoint_curve.py), config 5h):

| policy | expert weight change | incidents, all 12 | incidents, training | incidents, held-out | distance to log, held-out | reward |
|---|---|---|---|---|---|---|
| release | 0 % | 4.2 % | 12.5 % | 0 % | 0.94 m | 0.237 |
| iteration 4 (phase A, lr 5e-5) | 0.28 % | 8.3 % | 25 % (failing scene 4/4) | 0 % | 1.28 m | 0.027 |
| iteration 14 (phase A, lr 1e-4) | 0.68 % | 4.2 % | 12.5 % | 0 % | 1.54 m | 0.235 |
| final, iteration 36 | 1.27 % | 21.3 % | 31.3 % | 16.1 % | 2.16 m | −0.723 |

![checkpoints](outputs/closed_loop/report/checkpoints.png)

**What the checkpoints show:**

- **No checkpoint beats the release.** Iteration 14 comes closest: the same incident rate,
  the same reward, and better path-following on the training scenes (2.10 → 1.67 m,
  progress 0.40 → 0.44).
- **Held-out drift grows with training:** 0.94 → 1.28 → 1.54 → 2.16 m from the logged path,
  starting at the first checkpoint. It is the one clean trend in the data. Incidents follow
  only once the drift is large.
- **The failing scene never improved in evaluation:** off-road in 2/4 (release), 4/4,
  2/4 and 2/4 rollouts.

### Does the sampler matter? The final policy with the training-time SDE

Evaluated again on the 4 training scenes with the SDE sampler GRPO optimised (no gradients,
`--sde-eval`; 16 rollouts, `eval_after_sde`):

| training scene | incidents: release / final ODE / final SDE | distance to log (m): release / final ODE / final SDE |
|---|---|---|
| 04749bb9 | 0 / **0.50** / 0 | 2.03 / 4.01 / 3.25 |
| 39973d65 (the failure) | 0.50 / 0.50 / 0.50 | 1.48 / 0.87 / 0.77 |
| 97a2e621 | 0 / 0.25 / 0 | 4.05 / 2.59 / 2.35 |
| c7c58600 | 0 / 0 / 0 | 0.82 / 1.15 / 1.76 |
| **all four** | 12.5 % / **31.3 %** / 12.5 % | 2.10 / 2.15 / 2.03 |

**What the sampler explains:**

- **Part of the incidents:** with the sampler it was trained under, the final policy's
  incident rate on its training scenes equals the release's (12.5 %). With the deployed
  ODE sampler it is 31.3 %.
- **Not the drift:** the drift from the logged path is the same in both modes, so the left
  bias is real either way.
- **Not the failing scene:** it stays at 2 of 4 off-road in every mode, against 5–6 of 6
  on the road in the last training iterations. Across the 8 evaluation rollouts of the
  final policy that gap is unlikely to be chance (p ≈ 0.02 if the true rate were 85 %).
- **One more difference stays:** training episodes stop at 4.8 s, and the evaluation keeps
  driving to 8 s.

## 5. Why it went wrong, and what would fix it

1. **The training scenes were too few, and one dominated.** With 4 scenes, and one of them
   in every update during phase A, the cheapest way to raise the reward was a global "steer
   a bit left". GRPO found it. AlpaGym's recipes and the RL stages in the papers use
   hundreds to thousands of scenes per epoch (Qwen-Drive: 15 K NAVSIM + 15 K PhysicalAI-AV
   + 479 Waymo). **Fix:** many scenes per update, none repeated more than the others.
2. **Training measured a shorter horizon than evaluation.** Training episodes had 4.8 s of
   closed loop, evaluation 8 s. A small lateral bias stays within the 4 m scoring limit for
   5 s and crosses it by 8 s: `04749bb9` sat ~2.6 m from the log at the end of training but
   reached 4 m and left the road in evaluation. **Fix:** train on the evaluation horizon, or
   evaluate on the training horizon and report both.
3. **There was no anchor to the original policy.** AlpaGym's Alpamayo 1.5 test run uses
   `kl_beta: 0`, and so did this run; the weights moved 1.3 %. With a tiny scene set a KL
   or proximal term toward the release is what stops the policy drifting where the reward
   doesn't look. **Fix:** `kl_beta` > 0, a trust-region step, or LoRA on the expert.
4. **The exploration policy is not the deployed policy.** GRPO optimised the SDE sampler.
   The evaluation uses the ODE, as Edge runs in deployment. In theory both share the same
   final distribution, but only with a perfect model and infinitesimal steps. Measured:
   on the training scenes the final policy has 12.5 % incidents with the SDE and 31.3 % with
   the ODE. **Fix:** anneal the noise toward 0 over training, or keep a fraction of
   deterministic rollouts in every group, so the deployed mode is what gets optimised.
5. **The reward misses what went wrong.** `progress_safety` charges 0.01 per metre off the
   logged path and nothing for lane-keeping. "Leave the logged path by 3 m" costs 0.03, much
   less than the progress it can buy. **Fix:** a heavier distance or lane term, which phase B
   started but too late and with too small a share of scenes.

**What did work:**

- **The pipeline itself:** Edge in AlpaSim as an external driver, Flow-GRPO log-probs on the
  expert, per-episode gradient accumulation, AlpaSim's own scoring. Bit-exact in eval mode,
  with a sign check and an end-to-end smoke test.
- **The learning signal:** GRPO moved behaviour in the rewarded direction during training.
  The failing scene went from ~1/6 to 5–6/6 on-road rollouts, and progress rose on
  `97a2e621` (0.47 → 0.70) and `c7c58600` (0.29 → 0.43) in evaluation.
- **The diagnosis:** the closed-loop evaluation caught the regression that training metrics
  hid. That is exactly what it is for.

## 6. Files

| what | where |
|---|---|
| per-rollout metrics of every run | `study/outputs/closed_loop/<tag>/rollouts.csv` (`screen_baseline`, `eval_before`, `eval_after`, `eval_iter014`, `eval_iter004`, `eval_after_sde`) |
| summaries | `study/outputs/closed_loop/<tag>/summary.json`; `report/comparison.json` (release vs final), `report_iter014/comparison.json` (release vs iteration 14), `report/checkpoints.json` |
| training log (per iteration: scenes, rewards, update size) | `study/outputs/closed_loop/grpo/train_log.jsonl`, `grpo/sims/iter_*_rollouts.csv` |
| checkpoints (fp32 expert + Adam state, 2.4 GB each) | `study/outputs/closed_loop/grpo/{iter_004,iter_009,iter_014,iter_019,iter_024,iter_029,iter_034,final}.pt` |
| AlpaSim logs and all rollout videos | `study/outputs/closed_loop/<tag>/sim/` and `<tag>/sim.wizard.log` |
| figures | `study/outputs/closed_loop/report/*.png`, curated videos in `report/videos/` |
| run logs | `tmp/cl_*.log` |


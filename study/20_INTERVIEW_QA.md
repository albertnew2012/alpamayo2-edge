# 20 — Interview questions on driving VLAs and closed-loop RL, answered with this repo's numbers

Each answer has three parts: a short answer you can say in 30 seconds, the number from this
study that backs it, and a link to the doc that has the full story. Numbers are measured on
this machine (RTX 3090) unless marked "published".

---

## A. The model

**A1. What is a driving VLA, concretely?**
A vision-language model that reads camera video, the car's recent motion and a route
instruction, optionally writes a short reasoning, and outputs a trajectory.

Alpamayo 2 Edge has 2.65 B parameters, in two parts:
- a VLM, Cosmos3-Edge, 2.45 B, which reads 6 cameras (22 frames), 20 past poses and one
  route sentence: 3,261 prompt tokens;
- a flow-matching action expert, 199 M, which outputs 64 × (acceleration, curvature)
  = 6.4 s at 10 Hz.

→ [01](01_MODEL_STRUCTURE.md), [00 numbers](00_START_HERE.md)

**A2. Why a separate action expert instead of writing waypoints as text tokens?**
- **Speed.** 64 × 2 numbers as tokens is over 100 autoregressive steps. The expert denoises
  all 64 steps in parallel, in 10 Euler steps.
- **No quantisation, smooth output.** The output is continuous.
- **Multimodal outputs.** Different noise gives different plans (diversity
  measured in [FIGURES](FIGURES.md)).

Edge still has discrete trajectory tokens, but only as a training target for the VLM. At
inference only the expert produces the plan.
→ [04 §4](04_ACTION_SPACE_AND_FLOW.md)

**A3. How does the expert see the scene?**
It attends to the VLM's KV cache: prompt plus reasoning, 112 KiB per token. The expert is a
28-layer, 512-wide transformer using the VLM's attention geometry (16/8 heads × 128). It
attends non-causally over its 64 action tokens, and nothing flows back into the VLM.
Measured: it attends mostly to the image tokens and the history tokens.
→ [08](08_EXPERT_ATTENTION.md), [16 §1b](16_FINE_TUNING_THE_EXPERT.md)

**A4. Why predict controls (acceleration, curvature) instead of x, y?**
- Every output is kinematically feasible once integrated with a unicycle model.
- The output is smooth, and the two channels normalise well.

Edge's release integrates along the *course* (the direction of travel, estimated from the
last poses) rather than the body yaw. Decoded paths are then not pulled inside the driven
one by the rear-axle sideslip.
→ [04 §1–3](04_ACTION_SPACE_AND_FLOW.md)

**A5. Flow matching in one breath: training vs inference?**
- **Training:** draw `t` from a beta distribution and noise `ε`. Form
  `x_t = t·x1 + (1−t)·ε`, predict the velocity `v = x1 − ε` with an MSE loss. One forward
  pass per sample, no simulation.
- **Inference:** start from noise and take 10 Euler steps along the predicted `v`.
- **Versus DDPM:** straighter paths, so fewer steps.

→ [04 §6](04_ACTION_SPACE_AND_FLOW.md), [03](03_INFERENCE_WALKTHROUGH.md)

**A6. Does the chain-of-thought help the trajectory?**
Very little in open loop:
- over 21 clips, mean ADE is 1.770 m with reasoning vs 1.776 m with it removed;
- on the 8 clips where Edge actually reasons, the gain is 2–5 %;
- on 13 of 21 clips Edge writes only `<NOMINAL>` ("nothing to explain").

The action does *follow* the reasoning: tampered reasoning steers the plan. So the
reasoning is a control channel, not decoration.
→ [09](09_REASONING_ACTION_STUDY.md), [02](02_VS_ALPAMAYO_1_5_AND_QWEN_DRIVE.md)

**A7. Latency budget?**
- One eager model call: 934 ms on a 3090; 420 ms with `--accel tuned` (fused kernels).
- CPU preprocessing: about 1.6 s, of which about 1.4 s is the HF processor being reloaded
  on every call; caching it removes that.
- A 10 Hz planner needs under 100 ms. Real stacks get there with a TensorRT build, a
  smaller model, asynchronous planning (plan at 2–5 Hz, track with a controller at 50 Hz+),
  and by reusing the encoder across frames.

→ [05](05_ACCELERATION.md)

**A8. How does Edge compare with Alpamayo 1.5?**
On the same 21 clips, the two are statistically indistinguishable: Edge is better on
12/21, p = 0.89. The real difference is how strongly each follows the route. A wrong route
costs Edge +1.43 m median ADE and A1.5 −0.02 m: Edge obeys the navigation text, A1.5
mostly ignores it.
→ [07](07_HEAD_TO_HEAD_VS_A15.md)

---

## B. Evaluation

**B1. Open loop looks great, closed loop is bad. Why?**
An open-loop metric restarts every prediction from the human's state. In closed loop the
car's own errors move it, and the next input is a state the data never showed: covariate
shift and compounding error, O(εT²) for behaviour cloning (Ross & Bagnell 2010).

Human logs also almost never show how to recover from an offset, so a cloned policy can
have no "come back to the centre" gain at all. The toy in doc 17 measures this exactly:
- plain BC has the best open-loop error and goes off-road in 100 % of drives;
- DAgger and closed-loop RL have worse open-loop error and go off-road in 0 %.

→ [17](17_OPEN_VS_CLOSED_LOOP.md)

**B2. What are NAVSIM's PDMS and the closed-loop benchmarks?**
- **PDMS** (Dauner et al. 2024) is pseudo-closed-loop: the plan is scored once, with
  non-reactive agents, and the score is multiplicative,
  `PDMS = NC × DAC × (5·TTC + 2·Comfort + 5·EP) / 12`:
  - NC: no collision;
  - DAC: drivable-area compliance;
  - TTC: time to collision;
  - EP: ego progress.
- **Fully closed loop:**
  - CARLA / Bench2Drive (Jia et al. 2024), in game-engine graphics;
  - neural-reconstruction simulators (NVIDIA NuRec in AlpaSim, 3DGS-based simulators),
    which re-render real logs from new viewpoints.
- **Published Qwen-Drive numbers:** PDMS 87.8 (SFT, no reasoning) → 88.2 (SFT with
  reasoning) → 90.7 (RL).

→ [11](11_RL_EXPLAINED.md), [02](02_VS_ALPAMAYO_1_5_AND_QWEN_DRIVE.md)

**B3. What are the limits of a neural-reconstruction simulator?**
- Rendering degrades the further the car deviates from the recorded path.
- Agents are usually replayed, not reactive.
- The sensor model must match training, including the ego hood, camera models and frame
  timing.
- Metrics have hard thresholds: off-road means touching a road edge, and the human path on
  clipgt-39973d65 has only 0.1–0.5 m of margin.
- One rollout is an anecdote. The same scene and model went off-road in 2 of 4 drives,
  depending on the seed.

→ [13](13_CLOSED_LOOP_RL_REPORT.md), [18](18_HARD_SCENE_DIAGNOSIS.md)

**B4. A model fails in your closed-loop sim. How do you tell model bugs from harness bugs?**
1. Reproduce with 8+ drives.
2. Match the model card's evaluation configuration.
3. Ablate one factor at a time.
4. Log what the model saw and planned at every step.
5. Intervene on the suspected input: forced reasoning, straight history.

Doc 18 does exactly this on the left-drifting scene.
→ [18](18_HARD_SCENE_DIAGNOSIS.md), [17 §4](17_OPEN_VS_CLOSED_LOOP.md)

---

## C. RL fine-tuning

**C1. Why RL after SFT, if SFT already copies good drivers?**
- SFT minimises distance to one logged path. It cannot use a non-differentiable outcome
  ("did we collide / leave the road?").
- SFT never sees the states its own mistakes lead to.
- RL samples the policy's own behaviour, scores whole outcomes, and moves probability
  toward the better ones.

In the doc 11 toy: SFT score 0.723 → RL 0.985, collisions 6 % → 0 %. Published Qwen-Drive:
PDMS 88.2 → 90.7, mostly from drivable-area compliance (96.6 → 98.2) and progress
(82.4 → 84.8).
→ [11](11_RL_EXPLAINED.md)

**C2. GRPO vs PPO?**
- **PPO:** a learned value function (critic) gives per-step advantages (GAE); a clipped
  importance ratio keeps the update close to the behaviour policy.
- **GRPO** (DeepSeekMath, 2024) drops the critic:
  - roll out G samples from the same start;
  - advantage `A = (r − mean_group) / std_group`, the same for every step of a rollout;
  - keep the clipped ratio and a KL to a reference model.

GRPO is cheaper and suits sparse episodic rewards. For driving, the "same start" is the
same scene with different seeds. In our pipeline: G = 4–6 drives per scene, 2 scenes per
update.
→ [11 §6](11_RL_EXPLAINED.md), [12](12_CLOSED_LOOP_RL.md)

**C3. A flow-matching policy is a deterministic ODE. How do you get log π for policy gradients?**
Replace the ODE with an SDE that has the same marginals (Flow-GRPO, Liu et al. 2025):
`dx = [v − σ²(x − t·v)/(2(1−t))]dt + σ dW`. Each Euler–Maruyama step is then Gaussian, with
a closed-form log-density that is differentiable in the expert's weights.

Our implementation:
- deterministic for the first 6 of 10 steps, stochastic for the last 4;
- noise only in 6 low-frequency cosine modes per channel, which is Qwen-Drive's trick;
  white noise on 64 waypoints integrates to almost nothing (endpoint spread 1.45 → 1.50 m);
- per-episode gradients summed on the CPU.

→ [12 §4](12_CLOSED_LOOP_RL.md), [`edge_rl_policy.py`](closed_loop/edge_rl_policy.py)

**C4. Why a KL term to the reference model?**
Without it, the policy can wander far from the pretrained behaviour to exploit the reward
on the training scenes. Our first run had no KL, like AlpaGym's recipe (`kl_beta: 0`):
- it learned a global left bias from one anchored scene;
- off-road + collision incidents went 4.2 % → 21.3 % on evaluation;
- held-out distance from the human path went 0.94 → 2.16 m.

For a flow policy the per-step KL is closed-form: both steps are Gaussians with the same
std, so `KL = |Φᵀ(μ_θ − μ_ref)|² / (2σ²dt)`.
→ [13 §5](13_CLOSED_LOOP_RL_REPORT.md); run 2 with KL: [19](19_GRPO_RUN_2.md)

**C5. What reward?**
AlpaGym's `progress_safety`:
`progress − 10·collision − 5·offroad − dist_weight·distance_to_logged_path`.
- The progress term stops "stand still" from being safe.
- The distance term is dense shaping toward human-like driving. Too large a weight turns
  RL back into imitation; we used 0.01 and 0.1.
- Rewards are per episode, so every step of a drive shares one advantage. That is the
  credit-assignment weakness, and the reason for many rollouts per group.

→ [12 §3](12_CLOSED_LOOP_RL.md)

**C6. Why train only the expert and freeze the VLM?**
- It is cheap: 199 M parameters, with master weights and Adam fitting in CPU RAM next to a
  15 GB renderer.
- It cannot damage reasoning or VQA: measured, the VLM weights are bit-identical after
  training and the reasoning is identical in 36/36 candidates.

The cost: RL cannot fix a wrong reasoning or a perception error, only the mapping from
features to motion. Qwen-Drive's RL stage does the same. Alpamayo's own recipes instead
run RL on the VLM with discrete trajectory tokens and reasoning-consistency rewards.
→ [16](16_FINE_TUNING_THE_EXPERT.md)

**C7. What goes wrong in closed-loop RL in practice?**
- **Overfitting to the few training scenes.** Run 1: the training scene got better, held-out
  scenes got worse.
- **Global biases** learned from one scene.
- **Exploiting simulator artefacts:** a renderer glitch the policy learns to avoid or use.
- **Noisy advantages from few rollouts.** With G = 4, a 1-in-4 success is a coin flip.
- **Training/eval mismatch:** run 1 trained on 4.8 s episodes and was evaluated on 8 s.
- **Harness mismatch:** training at a control rate or with a sensor setup the model wasn't
  built for, so RL learns to compensate for your bug.

→ [13 §5](13_CLOSED_LOOP_RL_REPORT.md), [18](18_HARD_SCENE_DIAGNOSIS.md)

**C8. DPO or RL for driving?**
DPO learns from fixed preference pairs: cheap, offline, no simulator. It cannot explore,
and it never sees the policy's own closed-loop states. Online RL in a simulator can do
both, at the cost of a simulator.

---

## D. Systems

**D1. How did the whole closed-loop RL loop fit on one 24 GB card?**
- The renderer takes about 15 GB at 4 concurrent drives; we ran 2.
- Edge in bf16 takes about 6 GB.
- The fp32 master weights, the Adam state and the per-episode gradient sums live in CPU
  RAM; bf16 gradients are copied out after every step.
- The HF processor is cached, which saves 1.4 s per step.

→ [12 §4b](12_CLOSED_LOOP_RL.md)

**D2. Where does the time go in one training iteration?**
About 12 minutes for 2 scenes × 6 drives × 24 steps. Planning (VLM + reasoning + expert +
backward) and rendering six 1080p cameras dominate. Scene loading in the renderer is the
fixed cost per scene.
→ [13](13_CLOSED_LOOP_RL_REPORT.md)

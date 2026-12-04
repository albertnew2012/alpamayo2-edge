# 17 — Open loop vs closed loop: why a good imitation policy drifts off the road

The question this answers, in the form an interviewer asks it: *"Your driving model has
excellent open-loop numbers (L2 / ADE against the logged path) but leaves the road in
closed-loop simulation. How can both be true, how do you find the cause, and how do you fix
it?"*

Part 1 is a 150-line toy where every number can be checked in seconds
([`scripts/24_closed_loop_gap_toy.py`](scripts/24_closed_loop_gap_toy.py), launch config
**6a**). Part 2 is the same story on the real model, Alpamayo 2 Edge in AlpaSim on
clipgt-39973d65, the straight road where Edge drifted left (doc
[18](18_HARD_SCENE_DIAGNOSIS.md)).

## 1. The two evaluations measure different things

| | open loop (logged data) | closed loop (simulation) |
|---|---|---|
| where each prediction starts | the **human's** state at that moment | the state **the policy itself** produced |
| what an error does | nothing: the next sample starts from the log again | moves the car; the next input is different |
| what it measures | one-step imitation error | where the car ends up after T steps of its own decisions |
| typical metrics | L2 / ADE / FDE, minADE over K samples | collision, off-road, progress, PDMS / EPDMS, driving score |

An open-loop metric resets the car to the log at every step. A closed-loop error is never
reset, so it can integrate. A constant 1 mrad heading bias costs 1 mm per metre in open
loop, but over 8 s at 12 m/s it puts the car about 10 cm off line, and the next decision
then starts from that wrong place.

Ross & Bagnell (2010) made this precise. A behaviour-cloned policy with per-step error ε on
the expert's state distribution can suffer O(ε T²) cost over T steps, because one mistake
takes it into states the data never showed. A policy trained on its own state distribution
(DAgger) gets O(ε T).

## 2. The toy

A car keeps a lane that bends gently right at 12 m/s, 10 Hz, 8 s. The expert steers
`kappa = c - 0.01 y - 0.25 psi`:
- `c`: road curvature;
- `y`: offset from the lane centre, + = left;
- `psi`: heading error.

It never strays more than 6.6 cm from the centre (std 0.9 cm).

The learner is linear: `kappa = w · [y_obs, psi_obs, c_seen, 1]`. It sees `y` and `psi`
through perception noise of 5 cm and 3 mrad, and it is fitted by least squares on 256
expert drives (behaviour cloning = SFT on logs). At test time the learner sees the bend
20 % too weakly: a perception or rendering gap of the kind a neural simulator introduces.

Measured (`python study/scripts/24_closed_loop_gap_toy.py`):

| policy | open-loop \|Δκ\| | closed-loop final \|y\| | off-road (\|y\| > 1 m) | learned gain on y (expert 0.010) |
|---|---|---|---|---|
| expert | 0 | 0.00 m | 0 % | — |
| BC, no perception gap | 1.8e-4 | 0.12 m | 0 % | 0.0001 |
| **BC, with the gap** | **1.8e-4** | **2.83 m** | **100 %** | **0.0001** |
| DAgger (5 rounds), with the gap | 8.1e-4 | 0.01 m | 0 % | 0.0113 |
| GRPO (80 iterations × 16 drives), with the gap | 1.6e-3 | 0.01 m | 0 % | 0.0237 |

![toy](outputs/closed_loop_gap_toy.png)

Four things to take from this table:

1. **The open-loop metric ranks the policies backwards.** BC has the smallest open-loop error
   of all the learners: it copies the average human action best. It is also the only
   learner that leaves the road, 100 % of the time, crossing the edge at about 4.5 s.
2. **Why BC has no restoring force: regression dilution.** In the logs, `y` varies by about
   1 cm and the learner's view of `y` is noisy by 5 cm. With an input that noisy, least
   squares shrinks its coefficient toward zero: the factor is var(y) / (var(y) + noise²),
   about 0.03 here. BC learned `κ ≈ c`, "follow the road", and not `-0.01 y`, "come back to
   the centre". It looks perfect while nothing goes wrong. When the bend is under-perceived,
   nothing pulls the car back, so it drifts outward like a car with no lane-keeping.
3. **DAgger fixes the data.** The learner drives, the expert labels the states the learner
   actually visited, and the policy is refitted. Off-centre states appear in the data, `y`
   now varies by much more than the noise, and the gain comes back (0.0113 vs 0.010).
4. **Closed-loop RL fixes the objective.** GRPO never sees an expert label. It drives 16
   noisy versions of itself per group, scores each drive (`1 - 10·offroad - 0.1·mean|y|`)
   and moves toward the better ones. The mean reward goes from -5.5 at iteration 0 to
   +1.00. It learns a stronger restoring gain than the expert's (0.024) and a curvature
   weight of 1.22, close to 1/0.8 = 1.25: it learned to undo the perception gap. Its
   open-loop error is the *worst* of the three, because it no longer imitates. It drives.

The RL loop here is the same algorithm as [doc 11](11_RL_EXPLAINED.md) and the AlpaSim runs
of [doc 12](12_CLOSED_LOOP_RL.md): group-relative advantage
`(r - mean) / std` × ∇ log π of what was tried. The only shortcut is that the toy explores
by perturbing the 4 weights once per drive (evolution-strategies style). Edge explores in
action space with SDE noise on the flow, which needs per-step log-probs.

## 3. The named failure modes (what to say in an interview)

| name | what happens | classic reference | the fix people use |
|---|---|---|---|
| covariate shift / compounding error | small errors put the policy in states the data never covered | Ross & Bagnell 2010; Ross, Gordon & Bagnell 2011 (DAgger) | DAgger; noise injection while collecting (DART, Laskey et al. 2017); synthetic perturbations of the logged path (ChauffeurNet, Bansal et al. 2018) |
| missing recovery data | human drivers almost never show how to come back to the lane | Bojarski et al. 2016 (NVIDIA PilotNet) | PilotNet added left/right cameras and shifted views with corrective steering labels; today: neural re-rendering of shifted viewpoints |
| causal confusion / copycat | the model predicts the future from the car's own past motion (it usually continues), so in closed loop it copies its own mistakes | de Haan et al. 2019; Wen et al. 2020; Codevilla et al. 2019 ("inertia") | drop out the past motion while training (ChauffeurNet), history-free heads, closed-loop training |
| open-loop metric shortcut | on nuScenes an MLP using only ego status matches perception-heavy planners on L2 | Zhai et al. 2023 (AD-MLP); Li et al. 2024 ("Is ego status all you need?") | evaluate closed loop, or at least pseudo-closed-loop (NAVSIM's PDMS, Dauner et al. 2024); Bench2Drive (Jia et al. 2024) |
| sim-to-real / perception gap | the simulator's images differ from training images (rendering artefacts, missing ego hood, wrong camera model) | — | match the sensor model (the hood, intrinsics: docs [14](14_CAMERA_INTRINSICS.md), [15](15_CAMERA_PLACEMENT_AND_CONFIGS.md)); evaluate with the configuration the model card used |

Edge's inputs include exactly the ingredients for the copycat effect: 20 past ego poses are
turned into 57 history tokens in the prompt ([doc 01](01_MODEL_STRUCTURE.md)). Its action
space also starts every plan from the course at t0, estimated from those same poses
([doc 04](04_ACTION_SPACE_AND_FLOW.md) §3). Doc 18 tests both on the failing scene.

## 4. How to find the cause in a real closed-loop failure (the checklist used in doc 18)

1. **Reproduce with enough drives.** One video is an anecdote. Run 8 or more drives of the
   same scene and count failures. Seeds change the outcome: Edge failed in about half the
   drives on this scene, not all.
2. **Match the reference configuration first.** Use the control rate, sensors, ego hood,
   navigation text and candidate selection from the model card's evaluation, before
   blaming the model. Otherwise you are debugging your harness.
3. **Ablate one factor at a time.** Change one setting per run and keep everything else
   fixed.
4. **Log the inputs the model reasoned from at every step:**
   - its reasoning text;
   - its own past motion;
   - the plan it produced.

   Correlate them with where the car went: does the plan follow the road, or extrapolate
   the drift?
5. **Intervene on the suspected input.** Force the reasoning (doc [09](09_REASONING_ACTION_STUDY.md)),
   replace the history with a straight one, and look at whether the failure disappears.
   Correlation in logs is a hint; an intervention is evidence.
6. **Only then train.** RL on a harness bug teaches the model to compensate for the bug;
   that is what the first GRPO run did here ([doc 13](13_CLOSED_LOOP_RL_REPORT.md) §5).

## 5. Run and debug

- Run it: `python study/scripts/24_closed_loop_gap_toy.py` (or launch config **6a**). It
  writes [`outputs/closed_loop_gap_toy.png`](outputs/closed_loop_gap_toy.png) and `.json`.
- Breakpoints worth setting:
  - `fit(...)` for BC: look at `w_bc[0]` (gain on y) next to `K_Y`;
  - the DAgger loop: watch `Xd` grow with off-centre states;
  - the GRPO loop: `adv` and `rewards` of one group.
- Try it:
  - `OBS_NOISE = (0.0, 0.0)` makes BC fine. The perception noise is what removes the gain.
  - `SCALE = 1.0` removes the perception gap. BC then wanders by only about 0.1 m, because
    nothing pushes it.
  - A larger expert noise during data collection is DART: it widens the state coverage.

# Figures

Open this file with **Ctrl+Shift+V** (VS Code markdown preview) to see every figure inline.
Each figure names the launch config that regenerates it.

## Demo videos (4a–4c, `study/outputs/videos/`)

All 1920×1080 H.264. The drive-alongs run one inference every 0.1 s of the clip (10 fps =
real time), six candidates each, `--accel tuned`; inputs at every tick are built by the
repository's own loader and `prepare_model_inputs`. The route is an oracle sentence
re-derived at each tick from the logged path.

| video | what it shows |
|---|---|
| [`drive_ea7bbd31.mp4`](outputs/videos/drive_ea7bbd31.mp4) | the README intersection at night: `<NOMINAL>` on the approach → "slow down and turn right" → "yield to the crossing vehicle from the right" → the turn → `<NOMINAL>` again |
| [`drive_030c760c.mp4`](outputs/videos/drive_030c760c.mp4) | Alpamayo 1.5's test clip in daylight: "shift left within our lane … passing the construction equipment and workers on the right", following a braking lead car, "steer right to return to our lane after clearing the parked truck" |
| [`drive_8d82d3c7.mp4`](outputs/videos/drive_8d82d3c7.mp4) | a roundabout: note the CoT flipping between "second exit" and "third exit" from one 0.1 s tick to the next |
| [`route_ea7bbd31.mp4`](outputs/videos/route_ea7bbd31.mp4) | the same ticks with the oracle route and with left/right swapped, side by side; once the car is committed to the right turn (t0 ≥ 10 s) the swapped run says "turn right" too |
| [`flow_ea7bbd31.mp4`](outputs/videos/flow_ea7bbd31.mp4) | six candidates denoised from noise to plans over the 10 Euler steps |

VS Code's preview plays the `<video>` tags below; the stills are frames from each video.

<video src="outputs/videos/drive_ea7bbd31.mp4" controls width="960"></video>

![drive ea7bbd31, t0 = 8.0 s](outputs/videos/drive_ea7bbd31_poster.jpg)

<video src="outputs/videos/drive_030c760c.mp4" controls width="960"></video>

![drive 030c760c, t0 = 4.0 s](outputs/videos/drive_030c760c_poster.jpg)

<video src="outputs/videos/drive_8d82d3c7.mp4" controls width="960"></video>

![drive 8d82d3c7, t0 = 7.0 s](outputs/videos/drive_8d82d3c7_poster.jpg)

<video src="outputs/videos/route_ea7bbd31.mp4" controls width="960"></video>

![route ea7bbd31, t0 = 6.0 s](outputs/videos/route_ea7bbd31_poster.jpg)

<video src="outputs/videos/flow_ea7bbd31.mp4" controls width="960"></video>

![flow ea7bbd31, final step](outputs/videos/flow_ea7bbd31_poster.jpg)

## Architecture (3-9, from `outputs/anatomy.json`)

![architecture](diagrams/alpamayo2_edge_architecture.svg)

## The 22 camera inputs (3-1)

![cameras](outputs/demo_cameras.png)

## Six candidates vs the logged path, and where diversity comes from (3-1)

Left: six independent CoTs. Right: one fixed CoT, six diffusion noise seeds.

![demo](outputs/demo_bev.png)

## Action space: round trip of the logged right turn, and the controls (3-5a)

![action space](outputs/action_space.png)

## Flow matching: noise → plan in 10 Euler steps (3-5b)

![flow](outputs/flow_matching.png)

## Route ablation: same scene, four route sentences (3-6a)

![nav](outputs/nav_ablation.png)

## 21-clip evaluation, oracle route (3-7a)

![eval oracle](outputs/eval_oracle_k6.png)

## Same clips, wrong route "Turn right in 30m" everywhere (3-7b)

![eval fixed](outputs/eval_fixed_k6.png)

## Reasoning-tampering study (3-5c … 3-5f, [09](09_REASONING_ACTION_STUDY.md))

Forced reasoning, everything else fixed (route "Turn right in 30m"):

![tamper A](outputs/cot_intervention.png)

Route sentence (panels) × forced reasoning (colours):

![tamper B](outputs/cot_intervention_grid.png)
![tamper C](outputs/cot_intervention_grid_route_style.png)

Speed words and the stop split, planned speed over 6.4 s:

![tamper D](outputs/cot_intervention_speed_slow_down.png)
![tamper E](outputs/cot_intervention_speed_stop_split.png)

## How much the reasoning helps: 21 clips, reasoning removed (3-5h, [09 §7](09_REASONING_ACTION_STUDY.md))

Paired per clip (below the diagonal = the model's own reasoning beat the forced one), and the
8 clips where the model reasoned:

![reasoning ablation](outputs/reasoning_ablation.png)
![reasoning ablation bev](outputs/reasoning_ablation_bev.png)

## Where the flow-matching expert looks (3-5g, [08](08_EXPERT_ATTENTION.md))

![expert attention](outputs/expert_attention.png)

## RL in miniature: imitation vs reward training (3-10, [11](11_RL_EXPLAINED.md))

![rl toy](outputs/rl_toy.png)

## Held-out validation and camera intrinsics (3-11a … 3-11c, [14](14_CAMERA_INTRINSICS.md))

Edge on 48 held-out samples of NVIDIA's challenging-scenarios set:

![validation](outputs/intrinsics/validation_bev.png)

The same scene through other lenses (front camera as the model saw it, with its plan):

![lens gallery](outputs/intrinsics/variants_gallery.png)
![lens effects](outputs/intrinsics/sweep_effects.png)
![focal curve](outputs/intrinsics/focal_curve.png)

<video src="outputs/intrinsics/videos/lens_70422b70_074.mp4" controls width="960"></video>

![lens video](outputs/intrinsics/videos/lens_70422b70_074_poster.jpg)

## Camera placement and layout (3-12a … 3-12c, [15](15_CAMERA_PLACEMENT_AND_CONFIGS.md))

![placement gallery](outputs/intrinsics/placement_gallery.png)
![placement effects](outputs/intrinsics/placement_effects.png)
![fleet variation](outputs/intrinsics/fleet_camera_variation.png)

<video src="outputs/intrinsics/videos/placement_abc6f82b_108.mp4" controls width="960"></video>

![placement video](outputs/intrinsics/videos/placement_abc6f82b_108_poster.jpg)

## Closed loop in AlpaSim: baseline, GRPO training, before vs after (5a–5j, [12](12_CLOSED_LOOP_RL.md), [13](13_CLOSED_LOOP_RL_REPORT.md))

The baseline failure: off-road at a lane that becomes a right-turn lane (top), on the road (bottom).

![baseline failure](outputs/closed_loop/report/hard_scene_baseline_frames.png)

GRPO training (exploration rollouts): the failing scene's on-road share rises; a training
scene drifts from the logged path (the learned left bias).

![training](outputs/closed_loop/report/training_curves.png)

Closed-loop evaluation along the run, against the expert's weight change:

![checkpoints](outputs/closed_loop/report/checkpoints.png)

Release vs final policy, per scene, and a held-out scene the trained policy now leaves the road on:

![per scene](outputs/closed_loop/report/per_scene.png)
![held-out after RL](outputs/closed_loop/report/heldout_7cccce33_before_after.png)

## Edge vs Alpamayo 1.5 on the same clips (3-7c)

Paired scatter (below the diagonal = Edge better on that clip) and route sensitivity.

![compare](outputs/compare_a15.png)

Per clip, oracle route: Edge blue, Alpamayo 1.5 orange, logged future dashed.

![compare bev](outputs/compare_a15_bev.png)

## The upstream notebook, executed (2a)

![nb cameras](outputs/notebook_fig1_cell6.png)
![nb bev](outputs/notebook_fig2_cell11.png)
![nb accel](outputs/notebook_fig3_cell13.png)
![nb vqa](outputs/notebook_fig4_cell17.png)

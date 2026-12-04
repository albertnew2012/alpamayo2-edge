# 18 — Why Edge drove off a straight road in AlpaSim, and what fixed it

**The complaint:**
- **Scene:** clipgt-39973d65, a flat, straight road just after an intersection.
- **What happened:** in our closed-loop runs, Edge drifted steadily left from about 3.5 s
  and touched the road edge at 5.2 s in about half the drives.
- **Videos:** the mini-GRPO videos (config 5b) looked terrible.
- **Why it matters:** a 2.65 B driving model should not fail on this road.

This doc is the overnight investigation. It follows the checklist of
[17 §4](17_OPEN_VS_CLOSED_LOOP.md):
1. reproduce;
2. match the reference setup;
3. ablate one factor at a time;
4. log;
5. intervene.

<!-- RESULTS -->

## 1. My harness was not the model card's harness

AlpaSim ships a preset for exactly these scenes:
`src/wizard/configs/exp/presets/alpamayo2_edge_public_2601.yaml`. The header says it
reproduces Edge's model-card evaluation. My closed-loop runs (docs 12, 13) were built from
AlpaGym's Alpamayo 1.5 RL recipe instead. They differ in five ways:

| setting | Edge preset (model card) | my runs (AlpaGym-style) |
|---|---|---|
| planning rate | 10 Hz (`control_timestep_us` 100000, AlpaSim's default) | **5 Hz** (200000) |
| trajectory candidates | 6 per call; the one closest laterally to the previous plan is driven (`CLOSEST_LATERAL`) | **1** (`ALWAYS_FIRST`) |
| ego hood in the cameras | the public carline hoods re-rendered into each scene's camera (`ego_textures=public_carline_transformed`) | a generic mask bank (`hyperion_8_1`) |
| navigation text | recorded V5 turn-by-turn text (`nav_instruction=v5_anonymized`), route `RECORDED` | text classified from the map route (`geometry`), route `MAP` |
| rollout length | 199 steps | 11 + 40 steps at 5 Hz (8 s) |

On this scene the navigation text turned out to be the same: "Continue straight" at every
step, with the last right turn 18.7 m before the clip and the next one 1.6 km after it. So
navigation cannot explain the failure. The other three can.

All five are now switches of the orchestrator:
- `--control-hz`;
- `--candidates`;
- `--hood`;
- `--official-nav`;
- `--official` for all four together.

Two diagnostic switches were added too:
- `--force-cot TEXT`: teacher-force the reasoning;
- `--history-tokens straight`: show the model a straight ego history.

`--gpu 1` runs a second simulator on the other card, with its own compose project and
ports.

## 2. Method

- **Drives:** 8 per configuration, on clipgt-39973d65, over the same 8 s horizon. Each
  drive uses a different seed, and the outcome depends on the seed.
- **Model and code:** the same model and the same driver code. In eval mode the driver is
  bit-exact with the library ([12 §2](12_CLOSED_LOOP_RL.md)).
- **What is measured, per drive** ([`closed_loop/diag_compare.py`](closed_loop/diag_compare.py)):
  - off-road, AlpaSim's per-timestep metric;
  - time of the first off-road step;
  - signed lateral distance to the human path at 4.0, 5.2 and 6.0 s (+ = left);
  - the reasoning texts.
- **What the driver logs at every planning call** (`policy_log.json`):
  - the course offset at t0: direction of travel minus body yaw, estimated from the last
    poses exactly as the action space decodes it;
  - the car's own lateral motion over the last 1 s;
  - the plan's lateral offset at 3 s.

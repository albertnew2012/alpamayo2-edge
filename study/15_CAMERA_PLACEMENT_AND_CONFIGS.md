# 15 — Camera placement and camera configurations: can Edge handle a different rig?

**Question.** Edge never reads where its cameras are mounted. Can it handle another camera
configuration, and if so, how?

**Answer:**

- **No camera position or orientation enters the model.** The extrinsics are in the dataset
  but never read. Each camera is a named slot ("Front camera:") at a fixed place in the
  prompt, and the code accepts exactly the six slots of the training fleet.
- **Placement is learned, like the lens.** Measured on 48 held-out samples:
  - pitch (2° up, 2° down, even 5° down), a missing rear pair and a left/right swap of the
    cross cameras change nothing;
  - a 2° yaw of the front cameras is read as the car's heading: it steers 0.7 m the other way.
    The whole effect comes through the 30° telephoto camera, which also carries the distance
    cue ([14](14_CAMERA_INTRINSICS.md)): it is Edge's far-field reference;
  - losing the front wide camera costs +0.20 m of minADE;
  - swapping the front wide and tele cameras breaks it (minADE ×3.4).
- **The fleet itself varies:** camera heights 1.21–1.62 m, two front-lens variants. Error shows
  no relation to height.
- **So a different rig can work, if it is made to look like the fleet's:** map cameras to the
  six slots by field of view, then re-render each to the fleet's lens and orientation. That is
  exact for intrinsics and rotation, using your calibration. Fine-tune for what remains:
  mounting position outside the fleet's range, other camera counts, other vehicles.

| | |
|---|---|
| scripts | [`scripts/_camera.py`](scripts/_camera.py) (rotations, blank and swapped slots: `PLACEMENT_SWEEP`), [`scripts/19_intrinsics_sweep.py`](scripts/19_intrinsics_sweep.py) `--set placement`, [`scripts/21_fleet_camera_variation.py`](scripts/21_fleet_camera_variation.py), [`scripts/20_intrinsics_video.py`](scripts/20_intrinsics_video.py) |
| debug configs | **3-12a** (placement sweep), **3-12b** (fleet variation), **3-12c** (videos) |
| data | the same 48 held-out `challenging_scenarios` samples as [14](14_CAMERA_INTRINSICS.md) |
| outputs | `study/outputs/intrinsics/placement*.{json,png}`, `fleet_camera_variation.*`, `videos/placement_*.mp4` |

---

## 1. What Edge knows about where its cameras are

**Nothing numeric.** The dataset ships `sensor_extrinsics` (each camera's position and
orientation on the vehicle) and the loader never requests them ([load_physical_aiavdataset.py](../src/alpamayo2_edge/load_physical_aiavdataset.py));
`src/` contains no extrinsics, sensor poses or camera-to-vehicle transforms. What the model
gets about placement is indirect:

| signal | form | where |
|---|---|---|
| **which slot** a frame belongs to | text before the slot's frames: "Front left camera:", "Front camera:", "Front right camera:", "Rear left camera:", "Rear right camera:", "Front telephoto camera:" | [chat_template.py:10-17](../src/alpamayo2_edge/chat_template.py#L10-L17) |
| **order** | frames sorted by camera id (0, 1, 2, 3, 5, 6), then time, so slots always appear in the same sequence | [sample.py `canonical_frame_order`](../src/alpamayo2_edge/sample.py) |
| **frame schedule per slot** | front wide and tele: 5 frames (−2, −1, −0.5, −0.1, 0 s); the other four: 3 frames (−1, −0.1, 0 s) | [sample.py:14](../src/alpamayo2_edge/sample.py#L14) |
| **pixel budget per slot** | front wide and tele ~576×320, the others ~416×224 | [sample.py:15-17](../src/alpamayo2_edge/sample.py#L15-L17) |
| **the vehicle frame** | ego history and the predicted trajectory are in the rear-axle frame (x forward, y left); this is the *vehicle's* pose, not a camera's | [load_physical_aiavdataset.py:178-180](../src/alpamayo2_edge/load_physical_aiavdataset.py#L178-L180) |

So the mapping "this slot looks forward from about 1.5 m up, 2 m ahead of the rear axle" is
learned, the same way as the lens geometry ([14 §1](14_CAMERA_INTRINSICS.md)).

## 2. What is fixed in code: the camera contract

| fixed | value | what happens otherwise |
|---|---|---|
| camera ids | exactly {0, 1, 2, 3, 5, 6}; id 4 (rear tele, present in the dataset) is unused | `ValueError: Edge camera-major profile requires IDs 0/1/2/3/5/6 with frame counts 3/5/3/3/3/5` |
| frames per camera | 3/5/3/3/3/5, 22 in total | same error |
| one image shape for all 22 frames | a single `[22, 1, 3, H, W]` tensor | cameras of different resolution must be resized to one shape first (AlpaSim's Edge adapter does this) |
| names, order, pixel budgets | as in §1 | not configurable without code changes |

**The vehicle side is fixed too, and is not about cameras.** These belong to the training
fleet and would need checking for a different vehicle:

- the ego frame is the rear axle;
- the action space decodes heading with the fleet's rear-axle sideslip (`slip_gradient`
  0.0025 rad per m/s², logged as "the training rig's");
- acceleration and curvature are normalised with the fleet's statistics.

## 3. The fleet already varies its cameras: a natural experiment

The 48 held-out samples come from different vehicles of one camera family
([`21_fleet_camera_variation.py`](scripts/21_fleet_camera_variation.py), config 3-12b):

| | across the 48 samples |
|---|---|
| front-wide camera height (z in the vehicle frame) | 1.21 – 1.62 m (median 1.34 m) |
| front-wide camera distance ahead of the rear axle | 1.70 – 2.16 m |
| front-wide lens | **two variants**: principal point y ≈ 550 px (lens A, 28 samples) or ≈ 755 px (lens B, 20 samples) |

| | result | |
|---|---|---|
| error vs camera height | Spearman **0.00** | no relation |
| planned-minus-driven distance vs height | Spearman −0.13 | weak |
| minADE₆ at 5 s, lens A vs lens B | **0.34 m vs 0.61 m** (medians 0.25 vs 0.41), difference +0.27 m, permutation p = 0.02 | lens B samples are harder for Edge |

![fleet variation](outputs/intrinsics/fleet_camera_variation.png)

**Observational, so not a cause.** The lens-B vehicles differ in more than the lens: other
vehicles, places and events. The synthetic tests point away from the principal point itself.
Lens B's optical centre sits ~205 px lower than lens A's, and the 80 px vertical shift in
[14](14_CAMERA_INTRINSICS.md) changed nothing measurable. The height range seen in training
(about 40 cm) shows no effect on these samples.


## 4. Experiments: other mountings and other layouts

**Rotations can be simulated exactly; translations cannot.** Turning a camera about its own
centre changes only which ray each pixel sees. The re-rendering of [14 §3](14_CAMERA_INTRINSICS.md)
handles it by rotating the target rays before looking them up in the recorded frame, with no
depth needed.

Moving a camera (another height, or further forward) is different. It changes the
**parallax**: near objects shift more than far ones. Re-rendering that needs per-pixel depth,
which this dataset has only through LiDAR, and it leaves holes where the new viewpoint sees
behind objects. Mounting **position** is therefore covered only by the fleet's natural
variation (§3), not by simulation.

| variant | change | cameras |
|---|---|---|
| `pitch_up_2`, `pitch_down_2`, `pitch_down_5` | tilted 2° up / 2° down / 5° down (a mounting tolerance is ~1°; hard braking pitches the body ~1–2°) | all six, each about its own centre |
| `front_yaw_left_2` | turned 2° left | front wide and tele |
| `roll_3` | rolled 3° about the optical axis | all six |
| `front_black` | the front wide camera delivers black frames (a failed camera) | 1 |
| `rear_black` | both rear cameras deliver black frames (a rig without rear cameras) | 3, 5 |
| `swap_cross_lr` | the left and right cross cameras plugged into each other's slots | 0 ↔ 2 |
| `swap_front_tele` | the 120° front wide and the 30° tele plugged into each other's slots | 1 ↔ 6 |

A principal-point shift ([14](14_CAMERA_INTRINSICS.md), `pp_down_80`) is close to a pitch:
80 px at ~925 px/rad is about 5° at the image centre, and the f-theta lens makes it uneven
toward the edges.

**Results.** The same 48 held-out samples and the same seed as the recorded-frames run, so
every difference is paired per sample (bootstrap 95 % intervals). The recorded-frames plans
are bit-identical to the lens sweep's.

| change | minADE₆ at 5 s (recorded: 0.45 m) | planned distance in 6.4 s | end-point lateral (+ = left) | reasoning text changed |
|---|---|---|---|---|
| pitch up 2° | +0.03 m [−0.02, +0.07] | 0.00 m | +0.07 m | 28 % |
| pitch down 2° | +0.00 m [−0.06, +0.07] | −0.20 m | −0.04 m | 29 % |
| pitch down 5° | +0.05 m [−0.07, +0.17] | +0.01 m | +0.05 m | 30 % |
| **front cameras yaw left 2°** | +0.07 m [+0.00, +0.14] | −0.20 m | **−0.70 m** [−0.92, −0.50] | 24 % |
| roll 3° | +0.04 m [−0.01, +0.09] | −0.01 m | +0.20 m [+0.04, +0.42] | 23 % |
| rear cameras missing | +0.01 m [−0.02, +0.05] | −0.24 m | +0.01 m | 14 % |
| cross cameras swapped left ↔ right | +0.00 m [−0.02, +0.02] | +0.04 m | −0.02 m | 12 % |
| **front wide camera missing** | **+0.20 m** [+0.04, +0.38] | +0.53 m | −0.07 m | 42 % |
| **front wide ↔ tele swapped** | **+1.09 m** [+0.65, +1.60] (×3.4) | +1.27 m | +0.63 m | 51 % |
| *recorded frames, another seed* | *+0.10 m [−0.03, +0.26]* | *+0.94 m* | *−0.01 m* | *72 %* |

![placement effects](outputs/intrinsics/placement_effects.png)
![placement variants on one sample](outputs/intrinsics/placement_gallery.png)

*The sample whose plan moved most (`abc6f82b`, "Continue straight", `<NOMINAL>` in every
variant). Pitch and roll tilt the image, yet the plan stays on the road. With the front camera
black the model still plans along the road, from the tele and side views. With the tele view
in the front slot (bottom) the candidates scatter.*

**What it means:**

1. **Pitch is free, within these angles.** Up to 5° changes neither accuracy nor speed, even
   though 5° moves the horizon ~80 px. Braking pitch and mounting tolerance are not a concern.
2. **Yaw is read as heading, as predicted from the principal-point test.** Turning the two
   front cameras 2° left makes Edge steer 0.70 m right. It treats the camera direction as the
   car's direction and corrects. A yawed camera would make the car drift. **The telephoto camera
   sets the heading** (attribution sweep, same samples and seed):

   | 2° yaw left on | end-point lateral | minADE₆ at 5 s |
   |---|---|---|
   | front wide only | −0.12 m [−0.21, −0.04] | +0.02 m |
   | **telephoto only** | **−0.71 m** [−0.96, −0.49] | +0.03 m |
   | both | −0.70 m [−0.92, −0.50] | +0.07 m |

   The same holds for distance ([14 §4.2](14_CAMERA_INTRINSICS.md)). The 30° tele is Edge's
   far-field reference, for both how far and which way. Its calibration matters most on a new
   rig.
3. **Roll matters a little:** 0.20 m lateral at 3°.
4. **The rear cameras contribute nothing measurable** on these samples. Blanking them changes
   the reasoning in 14 % of the candidates and the plan by 0.23 m on average, close to the
   controls.
5. **The cross cameras' identity is not used:** swapping left and right changes nothing (0.12 m
   shift, 12 % of the reasoning). Either the side views carry little planning information in
   these scenes, or the model does not distinguish them. Their *content* may still matter in
   other scenes (merges, cross traffic), which this sample does not isolate.
6. **The forward cameras carry the plan.** Without the front wide camera, Edge still drives
   (the tele and side views remain), but minADE rises by 0.20 m (+44 %). Putting the 30° tele
   view in the 120° slot, and the reverse, breaks it: minADE ×3.4. The model is tied to what
   each forward slot should look like.

## 5. So: can Edge handle a different camera configuration?

**Not through configuration. The code fixes six slots, and the weights fix what each slot
should look like. Within limits, it tolerates differences, and the limits are now measured:**

| what differs on your vehicle | handled by the code? | does the model cope? (48 held-out samples) | what to do |
|---|---|---|---|
| lens focal length ±10 % | yes (any image size) | **yes**: within noise | nothing, or re-render to the fleet lens |
| lens focal length ±20–25 % | yes | **no**: minADE +0.23–0.28 m; speed bias ∓1.3–1.7 m per 6.4 s | re-render to the fleet lens (exact) |
| lens model (fisheye vs pinhole) | yes | **yes**, with the same centre magnification | match the centre focal length |
| principal point, vertical | yes | yes (80 px: no effect) | nothing |
| principal point, horizontal / camera yaw | yes | **no**: read as a heading error, 0.7–0.8 m lateral per 2° or 80 px, almost all of it through the telephoto camera | calibrate and re-render (exact); the tele first |
| camera pitch (tested 2° up, 2° and 5° down) | yes | **yes** | nothing |
| camera roll 3° | yes | mostly: 0.2 m lateral | re-render (exact) |
| mounting height or position | yes | **yes within the fleet's range** (1.2–1.6 m, 1.7–2.2 m forward): no relation to error | outside it: untested; needs depth to re-render, or fine-tuning |
| no rear cameras | only as black frames | **yes** (no measurable effect here) | black frames |
| no front wide camera | only as black frames | degraded: minADE +0.20 m | fit one; or fine-tune |
| a camera in the wrong slot | — | cross L/R: yes; front wide ↔ tele: **no** (×3.4) | map slots by field of view |
| more cameras, or 4 instead of 6 | **no**: the validator rejects any other set | the weights never saw it | change the camera table and fine-tune |
| different vehicle dynamics or wheelbase | partly: rear-axle frame, fleet sideslip | untested | check `slip_gradient` and the action normalisation |

**How it copes, where it does:** by redundancy and by training on a varied fleet, not through
geometry. Six overlapping views, two lens variants and about 40 cm of mounting spread in
training make small differences look like ordinary variation. Differences that change what
the scene appears to be are taken at face value, and the plan follows them: magnification
looks like distance, a yaw looks like the car's heading, the tele view in the front slot looks
like a different road.

## 6. How to adapt Edge to a new rig

There is no switch for "another rig". These steps adapt one, starting with what needs no
training:

1. **Map your cameras onto the six slots.** Edge expects the front wide (~120°) and front
   tele (~30°), the left and right cross cameras (~120°) and the left and right rear cameras
   (~70°), with the frame schedule of §2. A camera in the wrong slot is the worst error measured
   here (§4).
2. **Make virtual cameras that match the fleet's.** Re-render every camera to the fleet's
   typical lens and orientation, as [`_camera.py`](scripts/_camera.py) does: target pixel →
   ray → your calibrated camera → pixel. This is exact for **intrinsics** (focal length,
   distortion model, principal point) and for **orientation** (pitch, yaw, roll), and needs only
   your calibration. Use a lens close to the fleet's: §4 of [14](14_CAMERA_INTRINSICS.md) shows
   that ±10 % focal length and a pinhole are tolerated, ±25 % is not. Where your camera sees
   less than the virtual one, the image goes black, as in the zoom-out tests.
   **Get the telephoto camera right first:** it carries both the distance and the heading
   cues, while the front wide camera's lens and yaw matter little (§4).
3. **Mounting position cannot be fixed that way.** A different height or forward offset
   changes the parallax, and correcting it needs depth (LiDAR, stereo or a depth model). It
   leaves holes. Inside the fleet's range (about 1.2–1.6 m high, 1.7–2.2 m ahead of the rear
   axle) no effect was seen (§3). Outside it, for example a truck cab or a low sports car, it
   is untested.
4. **Use your vehicle's frame for the ego history**, origin at the rear axle, and check the
   action space's `slip_gradient` and normalisation against your vehicle's dynamics (§2).
5. **Measure before trusting it.** Open-loop on your own logs (the scripts here take any
   `(clip, t0)` with images, calibration and egomotion), then closed loop
   ([12](12_CLOSED_LOOP_RL.md)).
6. **Fine-tune on data from the new rig** if the residual error matters. This repo has no
   training loop; see [11](11_RL_EXPLAINED.md) and [12](12_CLOSED_LOOP_RL.md) for what exists
   and what is missing.
7. **Long term: make the model calibration-aware.** This is a research change, not a
   configuration: add the geometry to the input, as text ("Front camera, 120°, 1.4 m high")
   or as per-patch ray directions computed from intrinsics and extrinsics, then train on
   several rigs. Edge has neither.

**Different number of cameras.** Change `CAMERA_FRAME_COUNTS`, `CAMERA_DISPLAY_NAMES` and the
pixel budgets ([sample.py](../src/alpamayo2_edge/sample.py),
[chat_template.py](../src/alpamayo2_edge/chat_template.py)), then fine-tune. The weights have
never seen another layout. A missing camera can also be fed as black frames without code
changes; §4 measures what that costs.

## 7. Videos

Same layout as [14 §5](14_CAMERA_INTRINSICS.md): four camera setups side by side, with the
front slot as Edge saw it and each setup's plan drawn through that slot's real geometry
(rotated, swapped, or blank). The bird's-eye view compares the plans. The two scenes are the
ones whose plans moved most in the placement sweep (config 3-12c).

| video | variants | what to watch |
|---|---|---|
| [`placement_abc6f82b_108.mp4`](outputs/intrinsics/videos/placement_abc6f82b_108.mp4) | recorded, pitch down 5°, front ↔ tele swapped, front camera missing | at the pedestrian crossing every change makes Edge less cautious: 19 m planned with the recorded cameras, 33 m with pitch down 5°, 36 m without the front camera, 48 m (veering left) with the swap. This is the most sensitive scene of the 48; on average pitch costs nothing (§4) |
| [`placement_7ea71387_020.mp4`](outputs/intrinsics/videos/placement_7ea71387_020.mp4) | same | a fast highway curve. All four plans agree at the anchor: in this scene even the swap and the missing camera are absorbed |

<video src="outputs/intrinsics/videos/placement_abc6f82b_108.mp4" controls width="960"></video>

![placement variants, street](outputs/intrinsics/videos/placement_abc6f82b_108_poster.jpg)

<video src="outputs/intrinsics/videos/placement_7ea71387_020.mp4" controls width="960"></video>

![placement variants, highway curve](outputs/intrinsics/videos/placement_7ea71387_020_poster.jpg)

## 8. How to run

```bash
# mounting and layout sweep on the 48 held-out samples (config 3-12a, ~20 min once cached)
python study/scripts/19_intrinsics_sweep.py --set placement --tag placement --n-samples 48
# the fleet's own camera variation vs error (config 3-12b, CPU, seconds; needs the lens sweep)
python study/scripts/21_fleet_camera_variation.py
# videos (config 3-12c)
python study/scripts/20_intrinsics_video.py --n 2 --sweep-tag placement --prefix placement \
    --variants raw pitch_down_5 swap_front_tele front_black
```

To add a mounting or layout change, add a `Variant` to `VARIANTS` in [`_camera.py`](scripts/_camera.py):
`rotation=(pitch_down, yaw_left, roll)` in degrees, `blank=True`, or `swap=(a, b)`, with
`cameras=(...)` to limit it to some slots.

| file : function | inspect |
|---|---|
| `_camera.py : camera_rotation` | `R`: rays of the rotated camera into the recorded camera frame |
| `_camera.py : warp_grid` | `rays` before and after `@ R.T` |
| `_camera.py : Rerenderer.apply` | `slots` (frame indices per camera), `source_index` for swaps, the black frames for `blank` |
| `_camera.py : Rerenderer.views` | which lens and transform each slot's image now follows (used to draw plans) |

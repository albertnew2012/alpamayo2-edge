# 14 — Camera intrinsics: does Edge care which lens took the picture?

**Question.** Edge never reads camera calibration. What happens when the same scene arrives
through a different lens?

**Answer, on 48 held-out samples of NVIDIA's own evaluation set:**

- **Edge reads the scene through the lens it was trained on.** A different lens is read as a
  different scene:
  - **magnification is read as distance.** Zoom out and things look farther, so it plans to
    drive further. Zoom in, and it plans to drive less far. The effect is monotonic across
    five focal lengths.
  - **a sideways image shift is read as a heading error.** Content shifted 80 px to the right
    makes it steer right: the plan ends 0.82 m to the right after 6.4 s.
- **The 30° telephoto camera carries the distance cue.** Zooming it alone reproduces the whole
  effect, while zooming the front wide camera or the four side and rear cameras changes
  nothing.
- **Moderate changes are tolerated:** ±10 % focal length, a vertical principal-point shift,
  even a distortion-free pinhole lens with the same centre magnification. None changes the
  error measurably.
- **Large changes hurt:** ±20–25 % focal length raises minADE by 0.23–0.28 m (+50–60 %).
- **Validation:** on the recorded frames, minADE₆ at 5 s is **0.45 m** [0.34, 0.57]. The model
  card reports 0.52 m on 1,392 samples of the same set.

| | |
|---|---|
| scripts | [`scripts/_camera.py`](scripts/_camera.py) (camera models, re-rendering), [`scripts/19_intrinsics_sweep.py`](scripts/19_intrinsics_sweep.py) (validation + lens sweep), [`scripts/20_intrinsics_video.py`](scripts/20_intrinsics_video.py) (videos) |
| debug configs | **3-11a** (full sweep), **3-11b** (2-sample quick look), **3-11c** (videos), all `justMyCode` + `stopOnEntry` |
| outputs | `study/outputs/intrinsics/`: `sweep.json`, `sweep_plans.npz`, figures, `videos/` |

---

## 1. How Edge uses camera calibration: it doesn't

`src/` never reads camera intrinsics or extrinsics. Per camera, the model receives:

| what | where |
|---|---|
| the camera's **name** as text before its frames ("Front camera:", "Rear left camera:") | [chat_template.py:10-17](../src/alpamayo2_edge/chat_template.py#L10-L17) |
| each frame's **capture time** (`<t=-0.5s>`) | same file |
| the **raw pixels**: f-theta fisheye frames, 1920×1080, resized to a per-camera pixel budget (front and tele ~576×320, the others ~416×224), aspect kept, **no undistortion** | [helper.py:111-117](../src/alpamayo2_edge/helper.py#L111-L117), [sample.py:14-17](../src/alpamayo2_edge/sample.py#L14-L17) |

**Outputs are metric, in the car frame.** The trajectory comes out in metres in the ego frame
(rear axle, x forward, y left): 64 × (acceleration, curvature) integrated by a unicycle model.
The training targets are logged ego poses in the same frame. No step projects anything into an
image.

**So "pixel → metres" is learned end to end.** The lens geometry and the camera mounting are
baked into the weights. The model card's dataset is one camera family on several vehicles:

| front-wide camera across 10 PhysicalAI-AV clips | range |
|---|---|
| height (z in the vehicle frame) | 1.28 – 1.61 m |
| distance ahead of the rear axle | 1.70 – 2.13 m |
| principal point, vertical | ~540 px or ~755 px (two lens/crop variants) |
| model and resolution | f-theta, 1920×1080, same 7 camera names on every clip |

The re-rendering below tests what happens outside that family.

## 2. The held-out validation data

PhysicalAI-AV's `splits/` folder (dataset version 26.10/26.11) holds the Alpamayo train/test
partition:

| file | contents |
|---|---|
| `splits/alpamayo_aligned.parquet` | `train` 276,284 / `test` 28,317 / `alpasim` 1,550 clips: the partition of NVIDIA's Alpamayo models |
| `splits/challenging_scenarios.parquet` | **the Alpamayo open-loop evaluation set**: 1,156 `test` clips with safety-critical or challenging events, 1,434 critical-event anchors `t0` (one sample = one clip and one `t0`) |
| `navigation/navigation.parquet` | the route instruction the Alpamayo models receive at every moment ("Turn right in 42m", "Continue straight") |

**A finding about the earlier evaluation.** 19 of the 21 clips in our earlier open-loop
evaluation (config 3-7a, docs 06 and 07) are in the `train` split. Only `ea7bbd31` (the README
clip) and `030c760c` are `test`. Those numbers measured fit to training data. Docs 06 and 07
now say so.

**This study uses only `challenging_scenarios`:**

- **Samples:** 48 `(clip, t0)` pairs, drawn in a seeded random order (seed 0); a sample is
  skipped if its clip lacks a camera, calibration or 6.4 s of future.
- **Route:** the instruction at `t0` from `navigation.parquet`, not our derived oracle.
- **Comparison:** Edge's model card reports minADE₆ at 5 s = 0.52 m on 1,392 samples of this
  set. That number is the reference for the recorded-frames run.

## 3. Changing the intrinsics without a new camera

To see what another lens would do, each frame is **re-rendered as if a camera with other
intrinsics had captured it, from the same position and orientation**
([`_camera.py`](scripts/_camera.py)):

```
target pixel ──(target lens: pixel → ray)──> ray ──(recorded lens: ray → pixel)──> source pixel
                                                                        └─> bilinear sample of the recorded frame
```

- **No depth needed:** at a fixed camera centre, a change of intrinsics is a pure per-pixel
  warp.
- **Areas the recorded lens never saw come out black:** for example, the corners when zooming
  out past its field of view.
- **The recorded lens** is the clip's own calibration, an f-theta model: radius
  r = fw(θ) (a 4th-order polynomial in the angle θ from the optical axis) with principal
  point (cx, cy), and the fitted inverse θ = bw(r).
- **Done on the GPU:** warps are computed in float64 and applied to all 22 frames of all 6
  cameras with `grid_sample`. That takes about 0.1 s per variant per clip.

| variant | target lens | what it simulates |
|---|---|---|
| `raw` | none | the frames as recorded |
| `identity` | the recorded model itself | **control**: the warp round trip. Mean pixel change 0.002 (of 255), because bw is a fitted, not exact, inverse of fw |
| `focal_0.80`, `focal_0.90` | f-theta with fw × 0.80 / 0.90 | a wider lens; zooming out leaves 36 % / 19 % of the front image black (outside what the recorded lens saw) |
| `focal_1.10`, `focal_1.25` | fw × 1.10 / 1.25 | a narrower lens; objects look 10 % / 25 % larger |
| `front_focal_1.25` | fw × 1.25 on the front wide camera only | isolates the main camera |
| `pp_down_80`, `pp_right_80` | principal point moved 80 px | the image content shifted down or right (like a different sensor crop) |
| `pinhole` | rectilinear r = f·tan θ with f = fw′(0) | a distortion-free lens with the same centre magnification. The 120° cameras become ~92° horizontal, the 70° ones ~63°, and the tele ~34° |
| `half_res` | same lens, 960×540 sensor (2×2 area average) | **control**: Edge downsamples to ~576×320 anyway |

![lens variants on one held-out sample](outputs/intrinsics/variants_gallery.png)

*What Edge saw (front camera, re-rendered) and planned (cyan; dashed white = logged), for the
sample whose plan reacts most. The car approaches a stop line, and every variant reasons
"Decelerate to come to a stop at the stop line…", yet the planned distance follows the
magnification: 60 m at ×0.80, 57 m at ×0.90, 52 m recorded, 51 m at ×1.10, 45 m at ×1.25.*

## 4. Results

### 4.1 Held-out validation: the recorded frames

48 samples, 6 candidates each (each with its own reasoning), seed 43:

| metric | Edge | note |
|---|---|---|
| **minADE₆ at 5 s** | **0.45 m** [0.34, 0.57] | model card: 0.52 m on 1,392 samples of this set |
| same, another seed (44) | 0.54 m [0.40, 0.72] | the run-to-run spread of sampling |
| ADE at 3 s, mean over candidates | 0.36 m | |
| ADE at 6.4 s, mean over candidates | 1.48 m | |
| candidates answering `<NOMINAL>` | 25 % | lower than on the random clips of doc 06 (62 %): these are selected for events |
| candidates planning to stop | 11.5 % | end speed < 0.5 m/s |

On 48 samples the reproduced number agrees with the model card within the noise.

![held-out validation](outputs/intrinsics/validation_bev.png)

### 4.2 What each lens change does

**How the comparison works:** every variant runs with the **same seed** as the recorded
frames, and the per-sample differences are averaged with bootstrap 95 % intervals over the 48
samples. The seed matters because sampling alone is noisy: another seed changes 72 % of the
reasoning texts and minADE by ~0.1 m. Only paired comparisons separate the lens from the
sampling.

| change | planned distance in 6.4 s | end-point lateral (+ = left) | minADE₆ at 5 s | reasoning text changed |
|---|---|---|---|---|
| identity warp (control) | +0.01 m | 0.00 m | −0.005 m | 3 % |
| half resolution (control) | +0.11 m | 0.00 m | +0.003 m | 6 % |
| **focal ×0.80** (zoom out; 36 % of the front image black) | **+1.70 m** [+1.04, +2.38] | −0.22 m | **+0.28 m** [+0.16, +0.41] | 31 % |
| focal ×0.90 | +0.79 m [+0.23, +1.44] | −0.09 m | +0.09 m [−0.01, +0.19] | 26 % |
| focal ×1.10 | −0.83 m [−1.42, −0.29] | +0.21 m | +0.05 m [−0.01, +0.11] | 29 % |
| **focal ×1.25** (zoom in) | **−1.29 m** [−2.38, −0.21] | +0.45 m | **+0.23 m** [+0.11, +0.38] | 36 % |
| focal ×1.25, front wide camera only | +0.05 m | −0.03 m | 0.00 m [−0.07, +0.07] | 23 % |
| principal point 80 px down | +0.23 m | +0.09 m | +0.06 m [−0.01, +0.13] | 23 % |
| **principal point 80 px right** | −0.15 m | **−0.82 m** [−1.05, −0.62] | **+0.13 m** [+0.05, +0.21] | 29 % |
| pinhole (no distortion, ~92° instead of 120°) | +0.47 m [+0.05, +0.96] | −0.07 m | +0.03 m [−0.03, +0.09] | 22 % |

![effects of each lens change](outputs/intrinsics/sweep_effects.png)
![focal length curve](outputs/intrinsics/focal_curve.png)

**Which camera carries the effect?** Zooming the front wide camera alone did nothing, so a
second sweep zoomed each camera group separately (`--tag attribution`, same 48 samples and
seed; the all-camera ×1.25 repeat reproduced the first run exactly):

| zoom ×1.25 on | minADE₆ at 5 s | planned distance in 6.4 s | end-point lateral |
|---|---|---|---|
| front wide (120°) only | +0.00 m [−0.07, +0.07] | +0.05 m | −0.03 m |
| **front telephoto (30°) only** | **+0.26 m** [+0.08, +0.52] | −0.94 m | +0.42 m |
| front wide + tele | +0.24 m [+0.12, +0.38] | −1.26 m [−2.34, −0.16] | +0.42 m |
| the four cross and rear cameras | −0.01 m [−0.03, +0.02] | +0.11 m | 0.00 m |
| all six | +0.23 m [+0.10, +0.38] | −1.29 m [−2.35, −0.23] | +0.45 m |

![which camera carries the zoom effect](outputs/intrinsics/attribution_effects.png)

**The telephoto camera is where Edge reads distance.** Zooming it alone reproduces the whole
effect; zooming the other five does nothing. Doc 15 finds the same for heading: a 2° yaw of
the tele camera alone moves the plan as much as yawing both front cameras. The 30° tele sees
far ahead with ~4× the magnification of the wide camera, so it is the natural far-field
reference.

### 4.3 What it means

1. **Lens geometry is part of the weights.** Edge has no idea a lens changed; it sees a
   different scene. Magnification is its distance cue: per sample, planned distance falls
   about 1–2 % for every 10 % of focal length (elasticity median −0.10, mean −0.17; negative
   on 76 % of the 45 samples that move). Zooming in makes a stop line or a lead car look closer, so it plans to
   stop sooner.
2. **A horizontal image shift is read as the car pointing the wrong way.** Content shifted
   right is what a camera yawed left would see. Edge corrects as if the car were heading left
   of the road, and steers right. Doc 15 tests a real yaw of the front cameras.
3. **The vertical shift and the lens model matter little.** Moving the image 80 px down (about
   a 5° pitch at the centre) and replacing the fisheye with a pinhole of the same centre focal
   length leave the error unchanged. The fisheye's periphery is not what the model relies on.
4. **It is the telephoto camera.** The whole effect comes through the 30° tele, the far-field
   view (table above). The 120° front wide camera's lens can change by 25 % without effect.
5. **Tolerance is real but limited.** ±10 % focal length is within noise. ±20–25 % costs about
   0.25 m of minADE at 5 s, a 50–60 % increase on these samples.
6. **The pipeline itself adds nothing.** The identity warp and half resolution change nothing
   measurable, so every effect above comes from the lens.

**Caveats.**
- **Sample size:** 48 samples.
- **One seed for the paired comparisons:** the direction of a single comparison could depend on
  it. The five focal lengths falling on one monotonic curve argues against chance.
- **Zooming out mixes two things:** a wider field of view, and missing content (black borders)
  where the recorded lens saw nothing.
- **Calibration accuracy:** the re-rendering assumes the recorded calibration is exact.

## 5. Videos

Each video drives a held-out scene from 1 s before to 4 s after its event anchor, one
prediction every 0.2 s (5 fps, real time). Every frame shows four lens variants: the front
camera exactly as Edge saw it, with that variant's plan projected through its own lens (dashed
white: the logged path), and the reasoning. A bird's-eye view on the right compares the four
plans with the logged future. The scenes are the three whose plans the lens moved most in the
sweep ([`20_intrinsics_video.py`](scripts/20_intrinsics_video.py), config 3-11c).

| video | scene | what to watch |
|---|---|---|
| [`lens_abc6f82b_108.mp4`](outputs/intrinsics/videos/lens_abc6f82b_108.mp4) | slow street, pedestrian crossing ahead | how far it creeps forward: 28 m zoomed out, 19 m recorded, 17 m zoomed in |
| [`lens_70422b70_074.mp4`](outputs/intrinsics/videos/lens_70422b70_074.mp4) | winding forest road at speed | **curvature**: zoomed in (orange) the plan bends harder than the road, zoomed out (green) less |
| [`lens_4cb3206d_114.mp4`](outputs/intrinsics/videos/lens_4cb3206d_114.mp4) | night, stop sign | every lens gives the same reasoning ("Decelerate to stop at the stop line for the stop sign…") and plans of 13–16 m: a scene where the lens barely matters |

<video src="outputs/intrinsics/videos/lens_70422b70_074.mp4" controls width="960"></video>

![winding road, four lenses](outputs/intrinsics/videos/lens_70422b70_074_poster.jpg)

<video src="outputs/intrinsics/videos/lens_abc6f82b_108.mp4" controls width="960"></video>

![pedestrian crossing, four lenses](outputs/intrinsics/videos/lens_abc6f82b_108_poster.jpg)

## 6. How to run, change and debug it

```bash
# full sweep: 48 held-out samples x 11 lens variants + a second seed (config 3-11a)
python study/scripts/19_intrinsics_sweep.py --n-samples 48 --candidates 6
# quick look: 2 samples, 4 variants (config 3-11b)
python study/scripts/19_intrinsics_sweep.py --n-samples 2 --candidates 2 --variants raw identity focal_0.80 focal_1.25
# which camera carries the effect: zoom and yaw per camera group (config 3-11d)
python study/scripts/19_intrinsics_sweep.py --tag attribution --n-samples 48 --variants raw front_focal_1.25 \
    tele_focal_1.25 front_tele_focal_1.25 sides_focal_1.25 focal_1.25 front_yaw_left_2 wide_yaw_left_2 tele_yaw_left_2
# videos of the 3 most lens-sensitive samples (config 3-11c), or any scene
python study/scripts/20_intrinsics_video.py --n 3
python study/scripts/20_intrinsics_video.py --clip-id <clip> --t0 4.5 --variants raw focal_1.25 pp_right_80 pinhole
```

To add a lens, add an entry to `VARIANTS` in [`_camera.py`](scripts/_camera.py): any function
from the recorded `FTheta` model to an `FTheta` or `Pinhole`, for example
`lambda s: Pinhole(s.width, s.height, 0.8 * s.focal, s.cx, s.cy)`.

| file : function | inspect |
|---|---|
| `_camera.py : warp_grid` | `rays` (unit rays of the target lens), `theta` (degrees off-axis), `src` (where each target pixel samples the recorded frame), `valid` (what the recorded lens saw) |
| `_camera.py : Rerenderer.apply` | `frames` before and `out` after: the 22 frames the model will see |
| `19_intrinsics_sweep.py : main`, in the variant loop | `rendered["image_frames"]`, `cands` (K × 64 × 3 plans), `cots` |
| `19_intrinsics_sweep.py : summarize` | per-sample arrays behind every number in section 4 |

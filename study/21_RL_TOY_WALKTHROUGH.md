# 21 — Pipeline 3-10, line by line: what RL adds to a planner trained by imitation

Launch config **3-10 - RL in miniature - imitation vs reward training (CPU)** runs
[`scripts/17_rl_toy.py`](scripts/17_rl_toy.py). It is the whole idea of RL fine-tuning
for a driving planner, shrunk until every number is visible:
- the plan is **one number**;
- the model has **3 weights**;
- the "simulator" is a **6-line function**.

The run takes about 5 s on the CPU and writes [`outputs/rl_toy.png`](outputs/rl_toy.png) and
[`outputs/rl_toy.json`](outputs/rl_toy.json).

This doc walks through the script section by section, with the code line, the shapes, the
measured numbers and what to type in the Debug Console. Related docs:
- [11_RL_EXPLAINED.md](11_RL_EXPLAINED.md): the same toy told as a story, and how it maps onto Qwen-Drive.
- Config 3-10b ([`scripts/18_advantage_math.py`](scripts/18_advantage_math.py)): the math of one update.
- [12_CLOSED_LOOP_RL.md](12_CLOSED_LOOP_RL.md): the real thing, GRPO on Edge in AlpaSim (configs 5b, 5d).
- [22_TRAINING_STEP_FAQ.md](22_TRAINING_STEP_FAQ.md): the mechanics of one update (loss, `backward()`, Adam), question by question.

All numbers below come from a clean run, `python study/scripts/17_rl_toy.py`, seeded with
`torch.manual_seed(0)`.

**Your numbers in the debugger will differ slightly.** Every Debug Console expression that
draws random numbers, such as `human(c)` or `model.dist(c).sample()`, consumes the global
random stream. Everything after it then draws different samples. Example: SFT score 0.711
and 296 crashed plans in a debug session, against 0.723 and 263 in a clean run. The
conclusions do not change.

---

## 1. The problem

### 1.1 The scene

A parked car sticks **c** metres into our lane. Every scene has its own c, drawn uniformly
from 0 to 0.8 m. The planner chooses **one number, y**: how far to the left we pass it,
measured from where the car would drive without the obstacle.

### 1.2 The judge ([lines 45-51](scripts/17_rl_toy.py#L45-L51))

```python
gap      = y - c - 1.0                         # clearance beyond the 1.0 m minimum
margin   = min(1, gap / 0.6)                   # wants 0.6 m of extra clearance (like PDMS's TTC)
progress = 1 - 0.4 * max(0, gap - 0.6)         # swerving wider than that costs progress
score    = 0.5 * margin + 0.5 * progress   if gap >= 0 and y <= 2.6   else 0
```

It is shaped like NAVSIM's PDMS:
- two **yes/no gates**: no collision (`gap >= 0`) and on the road (`y <= 2.6`);
- **times** a graded part: clearance and progress.

Fail a gate and the score is 0, however good the rest. For one scene, c = 0.4:

| y (m) | gap (m) | score | region |
|---|---|---|---|
| 1.30 | −0.10 | 0 | collision |
| 1.40 | 0 | 0.50 | the collision gate: the score jumps from 0 to 0.50 here |
| 1.70 | 0.30 | 0.75 | climbing, slope +0.83 per m |
| **2.00** | **0.60** | **1.00** | the best plan: exactly 0.6 m of extra clearance |
| 2.30 | 0.90 | 0.94 | slowly falling, slope −0.2 per m (lost progress) |
| 2.59 | 1.19 | 0.88 | the last plan on the road |
| 2.61 | — | 0 | off the road |

So the best plan is always **y = c + 1.6**.

### 1.3 The human drivers ([lines 54-55](scripts/17_rl_toy.py#L54-L55))

```python
def human(c):  return c + 1.3 + 0.2 * torch.randn_like(c)
```

Humans pass at **c + 1.3 ± 0.2**. They aim for only 0.3 m of extra clearance, and they vary.
About 6.7 % of them land under c + 1.0, the chance of being 1.5 standard deviations below the
mean, and crash. Section 0 of the script scores them:

```
human drivers   score 0.713   collisions 6.83 %   off-road 0.05 %   distance to the human's offset 0.227 m
```

These humans are the training data for SFT: good on average, with a tail of mistakes.

---

## 2. The planner ([lines 58-73](scripts/17_rl_toy.py#L58-L73))

```python
class Planner(torch.nn.Module):
    a, b, log_sigma                                  # the whole model: 3 numbers
    def dist(self, c):
        sigma = self.log_sigma.clamp(min=log(0.05)).exp()
        return Normal(self.a * c + self.b, sigma)   # p(y | c)
```

Given a scene c, the planner does **not** output one plan. It outputs a **distribution**
over plans, a Gaussian bell curve:
- the centre is `a·c + b`, the plan it prefers;
- the width is `σ`, how much its plans vary.

`model.dist(c)` returns a `torch.distributions.Normal` **object**, not a number. With
`c` of shape `[256]` it is a batch of 256 bell curves:

```
model.dist(c)  ->  Normal(loc: torch.Size([256]), scale: torch.Size([256]))
```

- `loc` is the 256 centres.
- `scale` is σ broadcast to 256: one value, repeated for every scene.

Two methods matter:
- `.sample()` draws plans;
- `.log_prob(y)` scores how likely a given y is (§3.2).

This is the same kind of model as Edge's flow-matching expert. Given the scene, it produces a
distribution of trajectories, and different noise gives different plans. The expert's
distribution is far richer (64 × 2 numbers, 199 M weights), but RL treats both the same way.

`MIN_SIGMA = 0.05` ([line 42](scripts/17_rl_toy.py#L42)) is an exploration floor: σ is
never allowed below 0.05, so RL always has some variety among its plans to compare. §9
shows what happens without it.

---

## 3. Section 1: SFT, imitate the humans ([lines 100-112](scripts/17_rl_toy.py#L100-L112))

```python
for _ in range(2000):
    c = torch.rand(256) * 0.8                                  # 256 random scenes
    loss = -model.dist(c).log_prob(human(c)).mean()            # line 105
    opt.zero_grad(); loss.backward(); opt.step()               # Adam, lr 0.05
```

### 3.1 Line 105, piece by piece

| expression | shape | what it is |
|---|---|---|
| `c` | `[256]` | 256 random scenes |
| `human(c)` | `[256]` | what a human did in each scene: the **training labels** |
| `model.dist(c)` | 256 bell curves | the model's current belief: centre `a·c + b`, width `σ` |
| `.log_prob(human(c))` | `[256]` | for each scene, how likely the model finds the human's choice |
| `-(…).mean()` | scalar | the negative average log-likelihood: the loss to minimise |

### 3.2 What `log_prob` is

`log_prob(y)` is the log of the bell curve's height at y:
- y near the centre: the curve is high, so `log_prob` is large;
- y far away: the curve is low, so `log_prob` is very negative.

For a Gaussian with centre μ and width σ:

```
log_prob(y) = -(y - μ)² / (2σ²)  -  log σ  -  0.919          (0.919 = ½·log 2π)
```

Worked example: c = 0.4, and the model currently says μ = 1.70, σ = 0.2.

| the human drove | log_prob | meaning |
|---|---|---|
| y = 1.75 (near μ) | −0.03 + 1.61 − 0.92 = **+0.66** | likely: low loss |
| y = 2.20 (far from μ) | −3.13 + 1.61 − 0.92 = **−2.43** | unlikely: high loss |

Two common questions:
- **Why the log?** Training uses 256 scenes, and their likelihoods multiply. Multiplying 256
  small numbers underflows; adding 256 logs doesn't. Logs also give simpler gradients.
- **Why can it be positive?** For a continuous y it is a *density* (the curve's height), not
  a probability. A narrow curve can be taller than 1: with σ = 0.2 the peak is about 2, so
  `log_prob` at the centre is about +0.69.

### 3.3 What minimising the loss does to the 3 weights

- **a, b:** the `(y − μ)²` term pulls the centre onto the human choices.
- **σ:** two terms pull in opposite directions.
  - `−log σ` wants σ small: a sharper curve is taller.
  - `(y − μ)²/σ²` punishes a small σ whenever humans land away from the centre.

  They balance when σ equals the humans' actual spread.

Measured:

```
learned y ~ N(1.03*c + 1.29, 0.20^2)   (humans: y = 1.00*c + 1.30 +- 0.20)
SFT planner   score 0.723   collisions 6.05 %   off-road 0.07 %   distance to the human's offset 0.224 m
```

SFT learned **where humans drive and how much they vary**, tail included. So it crashes about
as often as they do, 6 %. Imitation copies the mistakes too: it has no idea which human
examples were bad.

### 3.4 Check it in the Debug Console (breakpoint on line 105)

```python
import math
d, y = model.dist(c), human(c)
d.loc[:3], d.scale[:3], y[:3]       # the model's centres and width, the humans' choices
d.log_prob(y)[:3]                   # how likely the model finds each human choice
by_hand = -(y - d.loc)**2 / (2 * d.scale**2) - torch.log(d.scale) - 0.5 * math.log(2 * math.pi)
torch.allclose(by_hand, d.log_prob(y))          # True: log_prob is just the formula above
```

Continue a few iterations: `d.loc` moves toward `y` and `d.scale` settles near 0.2.

---

## 4. Section 2: why the judge cannot simply be a loss ([lines 114-124](scripts/17_rl_toy.py#L114-L124))

The tempting shortcut is `loss = −score`, letting backpropagation push y toward higher
scores. Backpropagation needs a **slope**: if y moves a little, how does the score change?
The judge from §1.2 has three kinds of region:

- **Collision zone, y < c + 1.0:** the score is 0 and stays 0 if y moves a little. **Slope 0.**
- **The two gates:** cliffs. For c = 0.4 the score jumps between 0 and 0.50 at the collision
  gate, and between 0.88 and 0 at the off-road gate. A jump has no usable slope.
- **Only the safe region has a slope:** +0.83 while climbing toward the best clearance,
  −0.2 beyond it.

The code samples 4096 plans, scores them, and asks `backward()` for `d score / d y`:

```
d score / d y over 263 crashed plans: max |grad| = 0.0
```

Every crashed plan gets gradient **exactly 0**. The plans that most need correcting get no
signal, so a crashed plan has no idea which way is out. In the real system it is worse:
AlpaSim's collision and off-road checks run inside a simulator, so there is no gradient at all.

**What RL does instead:** it never asks the judge for a slope, only for **score values**,
and compares them within a group (§5). The gradient flows through `log p(plan)`, which is
smooth in a, b and σ, never through the judge.

Debug Console after [line 118](scripts/17_rl_toy.py#L118):

```python
crashed.sum(), y.grad[crashed].abs().max()      # 263 crashed, max gradient 0.0
safe = ~crashed & (y <= 2.6)
y.grad[safe].unique()                           # only 0.833 and -0.2: the two slopes of the safe region
```

---

## 5. Section 3: one RL step in slow motion ([lines 126-146](scripts/17_rl_toy.py#L126-L146))

One scene (c = 0.40), with **G = 8** plans sampled from the SFT planner and scored by the judge:

| plan | y (m) | score | advantage |
|---|---|---|---|
| 3 | 1.30 | 0.00 (crash) | −1.19 |
| 4 | 1.34 | 0.00 (crash) | −1.19 |
| 5 | 1.37 | 0.00 (crash) | −1.19 |
| 1 | 1.66 | 0.72 | +0.45 |
| 7 | 1.75 | 0.79 | +0.63 |
| 2 | 1.79 | 0.82 | +0.70 |
| 8 | 1.85 | 0.87 | +0.82 |
| 6 | 1.94 | 0.95 | +0.98 |

### 5.1 The advantage ([line 131](scripts/17_rl_toy.py#L131))

```python
adv = (s8 - s8.mean()) / (s8.std() + 1e-6)      # group mean 0.52, group std 0.44
```

The advantage says **how much better than the group's average** each plan was, measured in
group standard deviations:
- **negative:** worse than this group's average, e.g. the crashes at −1.19;
- **positive:** better, e.g. +0.98 for the best plan.

The score alone isn't used, only the score *relative to the other tries in the same scene*.
That is the "group relative" in GRPO.

### 5.2 The update ([lines 139-143](scripts/17_rl_toy.py#L139-L143))

```python
loss = -(adv * model.dist(c1.expand(G)).log_prob(y8)).mean()    # line 140
loss.backward(); probe.step()                                    # plain SGD, lr 0.002
```

Minimising `−(adv · log p)` does two things:
- for **positive** advantages it **raises** `log p`: those plans become more likely;
- for **negative** ones it **lowers** it: the crashes become less likely.

Measured: the planner's mean offset for c = 0.40 moves **1.707 → 1.720 m** in this one step.

**Why both kinds of plan push the centre the same way.** The gradient of `log p` with
respect to the centre μ is `(y − μ) / σ²`. With μ = 1.707:
- the **crashes** lie **left** of μ, so `y − μ < 0`, and they have **negative** advantage.
  Lowering their probability pushes μ **right**.
- the **good plans** lie **right** of μ, so `y − μ > 0`, and they have **positive**
  advantage. Raising their probability also pushes μ **right**.

One step moves the centre only 1.3 cm. RL repeats it thousands of times (section 4).
[Line 146](scripts/17_rl_toy.py#L146) then restores the SFT weights, so the real RL loop
starts from SFT.

---

## 6. Section 4: the RL loop ([lines 148-166](scripts/17_rl_toy.py#L148-L166))

```python
for step in range(801):
    c = (torch.rand(64) * 0.8)[:, None].expand(-1, 8)       # line 152: 64 scenes, each repeated 8 times  [64, 8]
    dist = model.dist(c)                                      # 64 x 8 bell curves (8 identical per row)
    with torch.no_grad():
        plans = dist.sample()                                 # 8 different plans per scene              [64, 8]
        scores = judge(plans, c)                              # black box, no gradient                    [64, 8]
    adv = (scores - scores.mean(1, keepdim=True)) / (scores.std(1, keepdim=True) + 1e-6)   # line 157  [64, 8]
    loss = -(adv * dist.log_prob(plans)).mean()               # line 158: policy gradient
    opt.zero_grad(); loss.backward(); opt.step()              # Adam, lr 0.01
```

Line by line:
- **Line 152:** `[:, None].expand(-1, 8)` copies each scene into 8 columns. Row k is one
  scene, and its 8 columns are 8 tries at it: one **group**.
- **Sampling and judging** run under `no_grad`. The plans are treated as fixed data, and the
  judge is only evaluated, never differentiated.
- **Line 157** normalises **per row** (`mean(1)`, `std(1)`), so each plan is compared only with
  the 7 other plans **of the same scene**. A scene where the car sticks out 0.8 m is harder
  than one at 0 m. Comparing plans across scenes would punish them for being in a hard scene,
  not for being bad plans.
- **Line 158** is the policy-gradient loss of §5.2, averaged over all 64 × 8 plans.

Measured over training (each line evaluates 20000 fresh scenes):

| step | score | collisions | planner |
|---|---|---|---|
| 0 (one update after SFT) | 0.735 | 5.21 % | N(1.04·c + 1.30, 0.20²) |
| 100 | 0.982 | 0.00 % | N(0.98·c + 1.65, 0.06²) |
| 200 | 0.986 | 0.00 % | N(0.99·c + 1.64, 0.05²) |
| 800 | 0.985 | 0.00 % | N(1.00·c + 1.63, 0.05²) |

Almost all the gain comes in the first 100 steps. RL changed two things:
- **the centre moved** from c + 1.30 to **c + 1.63**, next to the judge's best plan at
  c + 1.6;
- **the width shrank** from 0.20 to **0.05**, the floor. A narrow distribution never reaches
  the collision zone.

Debug Console with a breakpoint on [line 158](scripts/17_rl_toy.py#L158):

```python
plans[0], scores[0], adv[0]         # one scene's 8 plans, their scores, their advantages
adv.mean(1)[:5], adv.std(1)[:5]     # ~0 and ~1 for every scene: the per-row normalisation
model.describe()                    # watch a, b and sigma change as you continue
```

---

## 7. Section 5: before vs after ([lines 169-175](scripts/17_rl_toy.py#L169-L175))

```
human drivers   score 0.713   collisions 6.83 %   off-road 0.05 %   distance to the human's offset 0.227 m
SFT planner     score 0.723   collisions 6.05 %   off-road 0.07 %   distance to the human's offset 0.224 m
after RL        score 0.985   collisions 0.00 %   off-road 0.00 %   distance to the human's offset 0.342 m
RL planner: y ~ N(1.00*c + 1.63, 0.05^2)
```

Each row drives 50000 fresh scenes, one plan each (`evaluate`,
[lines 76-87](scripts/17_rl_toy.py#L76-L87)).

### 7.1 The columns

| column | meaning |
|---|---|
| score | the judge's average, 0 to 1: how good the driving is |
| collisions | % of plans with y < c + 1.0 |
| off-road | % of plans with y > 2.6 |
| distance to the human's offset | average \|y − y_human\|, against what a human did in the **same** scene. The toy's version of ADE |

### 7.2 Reading the rows

**Humans are 0.227 m from "the human".** The comparison is against a *different* human in
the same scene. Two humans who each vary by ±0.2 m differ by 0.2 · √2 · √(2/π) ≈ 0.226 m on
average. So 0.227 is the natural spread between people, the floor for any human-like
planner.

**SFT, at 0.224 m, is indistinguishable from another human.** Imitation worked perfectly,
and that includes copying the 6 % crash rate.

**RL scores much better but is less human-like: 0.342 m.** It aims 0.33 m further left
than humans and hardly varies. The expected distance between N(c + 1.63, 0.05²) and
N(c + 1.30, 0.20²) is about 0.34 m, which matches.

For c = 0.4:

```
         crash zone |                                   | off the road
  ------------------+--------+--------+-----------------+-----------> y (m)
                    1.4      1.7      2.0 / 2.03        2.6
                    gate     human    best / RL         edge
                             (±0.2)          (±0.05)
```

### 7.3 The lesson

"Close to the human" and "good driving" are **different targets**:
- **SFT** optimises the first: it copies humans, flaws included.
- **RL** optimises the second: it maximises the judge, even if that means driving unlike a human.

After RL, an imitation metric (ADE, distance to the logged path) can get *worse* while the
driving gets *better*. Qwen-Drive's published RL stage shows the same trade:
- driving score: PDMS 88.2 → 90.7, better;
- ADE@3 s: 0.37 → 0.42 m, "worse".

---

## 8. SFT and RL side by side

Both losses are built from the same `log_prob`. Only what gets scored and how it is weighted
differ:

| | SFT ([line 105](scripts/17_rl_toy.py#L105)) | RL ([line 158](scripts/17_rl_toy.py#L158)) |
|---|---|---|
| plans scored by `log_prob` | the **humans'** choices | the model's **own** sampled plans |
| weight on each `log p` | +1 for every example | the **advantage**: +, − or about 0 |
| needs | demonstrations | a judge (reward) and the ability to try |
| learns | where humans drive, and their spread | where the judge is highest |
| copies human mistakes | yes | no: they get negative advantage |
| gets closer to humans | yes | not necessarily (§7) |

So SFT is the RL update with every plan coming from a human and every advantage set to +1.
RL lets the judge decide the weights.

---

## 9. Try it yourself: measured variants

Each row changes one line of the script and runs the full 800 steps (about 5 s each). Score
and planner are at step 800.

| variant | change | step 100 score | final score | final planner |
|---|---|---|---|---|
| the script as is | — | 0.982 | 0.985 | N(1.00·c + 1.63, 0.05²) |
| no exploration floor | `MIN_SIGMA = 1e-4` | 0.982 | **0.999** | N(1.01·c + 1.60, 0.00²) |
| 2 plans per group | `G = 2` | 0.979 | 0.985 | N(1.00·c + 1.63, 0.05²) |
| no division by the group std | `adv = scores - mean` | 0.973 | 0.986 | N(1.00·c + 1.64, 0.05²) |
| no baseline at all | `adv = scores` | 0.966 | 0.982 | N(**0.90**·c + 1.66, 0.05²) |
| RL from scratch, no SFT | skip `load_state_dict(sft_state)` | **0.300** (52 % collisions) | 0.985 | N(1.00·c + 1.63, 0.05²) |

What each row shows:

- **No exploration floor:** σ collapses to 0 and the planner sits exactly on the judge's
  peak, c + 1.60, scoring 0.999. Here that's harmless, because the peak is a single point and
  RL finds it before the spread vanishes. In bigger problems, a policy whose spread collapses
  early stops exploring and stops learning. That's why real RL keeps exploration noise or an
  entropy bonus. In our closed-loop runs the SDE noise level plays that role.
- **G = 2** works almost as well because the problem has a single dimension. With 64
  trajectory steps and rare failures, small groups give noisy advantages. Real runs use 6
  to 16.
- **Without the division by std,** learning is a little slower at first (0.973 vs 0.982 at
  step 100). Dividing by the std gives every group the same total push. Without it, groups
  whose plans score almost alike barely move the model.
- **Without any baseline,** every plan with a positive score is pushed *up*, the mediocre ones
  too. The signal is noisier: the slowest of the SFT-started variants at step 100, and the learned slope is slightly off
  (a = 0.90 instead of 1.0). Subtracting the group mean is what makes "better than the other
  tries" the signal.
- **From scratch,** the planner starts as N(0, 1²): score 0.064 with 91 % collisions. It needs
  about 300 steps to reach what SFT + RL reaches in 100. In a real planner with 64 × 2 outputs,
  random exploration would essentially never find a good trajectory. That is why every recipe
  does SFT first, and RL only refines.

To try one yourself: change the line, run config 3-10, and compare section 5.

---

## 10. From the toy to Edge in AlpaSim (configs 5b and 5d)

| toy (3-10) | closed-loop GRPO on Edge ([12](12_CLOSED_LOOP_RL.md), [`closed_loop/`](closed_loop/)) |
|---|---|
| scene c | an AlpaSim scene (NuRec reconstruction of a real drive) |
| plan y, one number | 64 × (acceleration, curvature), re-planned every 0.2 s, 20 to 40 times per drive |
| `Planner`, 3 weights | the flow-matching expert, 199 M weights; the VLM is frozen |
| `dist.sample()` | the SDE sampler: noise in the last 4 of 10 flow steps |
| `log_prob(y)` | the sum of Gaussian log-densities of those SDE steps (Flow-GRPO) |
| `judge(y, c)` | the AlpaSim reward: progress − 10·collision − 5·off-road − w·distance to the human path |
| 8 plans per scene | 6 rollouts (whole drives) per scene |
| line 157, `adv` per row | `group_advantages` in [`closed_loop/rewards.py`](closed_loop/rewards.py) |
| line 158, `loss.backward()` per step | per-episode gradient sums, then `grpo_update` in [`closed_loop/edge_rl_policy.py`](closed_loop/edge_rl_policy.py) |
| 800 steps in 5 s | about 12 min per iteration (rendering six 1080p cameras dominates) |

What the toy hides, and what made the real run hard
([13_CLOSED_LOOP_RL_REPORT.md](13_CLOSED_LOOP_RL_REPORT.md) §5):
- **One score for a whole drive.** Every planning step of a drive shares one advantage, so the
  model must work out which of its 20 to 40 decisions mattered. This is credit assignment.
- **Few, expensive tries.** 6 rollouts per scene, and only a handful of scenes per update.
- **Overfitting.** The first run improved its training scenes but learned a global left bias,
  which a KL penalty to the released model is meant to prevent.
- **The harness has to match the model.** Planning rate, cameras and the ego hood all had to
  match the evaluation setup Edge was built for ([18_HARD_SCENE_DIAGNOSIS.md](18_HARD_SCENE_DIAGNOSIS.md)).

---

## 11. Where to put breakpoints

| line | section | look at |
|---|---|---|
| [51](scripts/17_rl_toy.py#L51) | the judge | `gap`, `ok`: which plans pass the gates |
| [105](scripts/17_rl_toy.py#L105) | SFT | `model.dist(c).loc`, `.scale`, `human(c)`, `.log_prob(...)` (§3.4) |
| [118](scripts/17_rl_toy.py#L118) | judge as a loss | `y.grad[crashed]`: all zeros (§4) |
| [131](scripts/17_rl_toy.py#L131) | one RL step | `y8`, `s8`, `adv` for one group of 8 |
| [157](scripts/17_rl_toy.py#L157) | the RL loop | `scores[0]`, `adv[0]`, `adv.mean(1)`, `adv.std(1)` (§6) |
| [161](scripts/17_rl_toy.py#L161) | after the update | `model.describe()` before and after `opt.step()` |

Expressions that sample (`human(c)`, `.sample()`) change the random stream for the rest of
the run. Read tensors that already exist (`plans`, `scores`, `adv`) when you want the run to
stay comparable to a clean one.

---

## 12. Interview one-liners this toy backs up

- **Why RL after SFT?** SFT copies the demonstrations, mistakes included; it has no notion of
  a good or bad example. RL uses a judge to push toward the better outcomes. Here: 6 %
  collisions to 0 %, score 0.72 to 0.985.
- **Why not backpropagate through the reward?** Driving rewards are gates (collision,
  off-road) with zero or no gradient. Here, 263 of 263 crashed plans had gradient exactly 0.
  RL needs only the score values.
- **What does GRPO's group do?** It compares each try with the other tries *of the same
  scene*, so hard scenes are not punished and no value network is needed.
- **Why does ADE get worse after RL?** RL optimises the judge, not closeness to humans. Here
  the distance to the human went 0.22 to 0.34 m while the score went 0.72 to 0.985. Qwen-Drive:
  PDMS 88.2 to 90.7 with ADE@3 s 0.37 to 0.42 m.
- **Why SFT first at all?** From scratch the toy starts at 91 % collisions and needs 3 times
  the RL steps. A real planner would almost never stumble onto a good trajectory.

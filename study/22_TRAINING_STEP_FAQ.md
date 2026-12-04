# 22 — One training step, demystified: loss, `backward()`, Adam, and what an advantage does

This doc collects the questions that come up when you step through the training loops of
config **3-10** ([`scripts/17_rl_toy.py`](scripts/17_rl_toy.py)) in the debugger, and
answers each with numbers measured on that script. It reads top to bottom: each answer uses
the previous ones. If the SFT loop already makes sense to you, **Q2** is the shortcut: it
builds the RL loop out of the SFT loop, one change at a time. Related docs:
- [21_RL_TOY_WALKTHROUGH.md](21_RL_TOY_WALKTHROUGH.md): the script section by section.
- [11_RL_EXPLAINED.md](11_RL_EXPLAINED.md): the RL story and the Qwen-Drive mapping.

The two loops in question:

```python
# SFT (lines 103-108): imitate the humans
for _ in range(2000):
    c = torch.rand(256) * 0.8
    loss = -model.dist(c).log_prob(human(c)).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()

# RL (lines 151-161): try, grade, compare, update
for step in range(801):
    c = (torch.rand(64) * 0.8)[:, None].expand(-1, 8)
    dist = model.dist(c)
    with torch.no_grad():
        plans = dist.sample()
        scores = judge(plans, c)
    adv = (scores - scores.mean(1, keepdim=True)) / (scores.std(1, keepdim=True) + 1e-6)
    loss = -(adv * dist.log_prob(plans)).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
```

The model throughout: `y ~ Normal(a·c + b, σ²)`, three weights `a`, `b`, `log_sigma`
(`list(model.parameters())` returns them in that order).

---

## Q1. Which lines change the model?

**Only `opt.step()`.** The other lines prepare *what* `opt.step()` will do:

| line | changes the weights? | what it does |
|---|---|---|
| `loss = ...` | no | builds a number from the weights, and remembers how it was computed (the graph) |
| `opt.zero_grad()` | no | erases the previous step's gradients from `p.grad` |
| `loss.backward()` | no | for every weight, computes "if this weight grew a little, how would the loss change?" and stores it in `p.grad` |
| `opt.step()` | **yes** | moves every weight a little in the direction that lowers the loss |

"The model learns" means: on the **next** pass through the loop, `model.dist(c)` is built
from the moved weights, so `dist.sample()` draws from a shifted bell curve.

---

## Q2. I understand the SFT loop. Why does a large advantage make a plan more likely in the RL loop?

Because the RL loop **is** the SFT loop with two changes: what it trains on, and how much
each example counts. Put the two loss lines side by side:

```python
# SFT  (line 105): train on the HUMANS' plans, each counted once
loss = -(        model.dist(c).log_prob(human(c))).mean()
# RL   (line 158): train on the MODEL'S OWN tries, each counted "adv times"
loss = -(adv *   dist.log_prob(plans)          ).mean()
```

`adv` is a **weight per training example**, like how many times you would repeat that example
in an SFT dataset. Three versions show that this explains everything. Each starts from the
SFT planner and runs 300 steps (64 scenes × 8 tries, Adam lr 0.01); only the weight changes:

| version | weight on each own try | score | collisions | planner after |
|---|---|---|---|---|
| start: the SFT planner | — | 0.723 | 6.05 % | N(1.03·c + 1.29, 0.20²) |
| **A.** SFT on all own tries | 1 for every try | 0.726 | 8.49 % | N(1.10·c + 1.30, 0.24²) |
| **B.** SFT on the above-average tries only | 1 if better than its scene's average, else 0 | **0.985** | **0 %** | N(1.00·c + 1.62, 0.05²) |
| **C.** weight = advantage (the script's RL) | adv: graded, can be negative | **0.986** | **0 %** | N(1.02·c + 1.63, 0.05²) |

- **A. Imitating all your own tries teaches nothing.** The model copies itself, so nothing
  improves.
- **B. Imitating only your above-average tries works**, by the mechanism you already know.
  It is the SFT line, but the "human examples" are the model's own good tries. SFT pulls the
  model toward its training examples, so it moves toward the good plans, and the crashes,
  never trained on, fade out. This variant has a name: *rejection-sampling fine-tuning*
  (generate, keep the good ones, SFT on them).
- **C. The advantage is a graded version of B's keep-or-drop weight:**

| adv | in SFT terms | effect |
|---|---|---|
| +1.19 | train on this try about 1.2 times | strong pull toward it: more likely |
| +0.11 | barely train on it | tiny pull |
| 0 | don't train on it | no effect |
| −1.25 | train on it **−1.25 times**, i.e. *un-train* it | pushes away from it: less likely |

So "a large advantage makes the plan more likely" means the same as "an example you train on
more becomes more likely". A negative advantage is SFT run backwards on that plan.

B and C end in the same place here (score 0.985 vs 0.986). C is what RL normally uses: it
also learns from the **bad** tries (by pushing away from them), and it weighs *how much*
better a try was, not just better or worse.

In this comparison each loss is divided by its total weight, `Σ|w|`, so the three versions
are comparable; the script divides by 512. That changes only the step size, which Adam
normalises anyway.

To reproduce it, run from the repo root (about 15 s, CPU):

```python
import sys, io, contextlib, torch
sys.path.insert(0, "study/scripts")
src = open("study/scripts/17_rl_toy.py").read().split('banner(f"4. RL')[0]
with contextlib.redirect_stdout(io.StringIO()):          # runs sections 0-3: SFT, keeps sft_state
    exec(src.replace("sys.path.insert(0, str(Path(__file__).resolve().parent))", ""))

def run(name, weight_fn, steps=300):
    model.load_state_dict(sft_state); torch.manual_seed(1)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(steps):
        c = (torch.rand(64) * 0.8)[:, None].expand(-1, 8)
        dist = model.dist(c)
        with torch.no_grad():
            plans = dist.sample(); scores = judge(plans, c)
        w = weight_fn(scores)                                  # the only difference between A, B, C
        loss = -(w * dist.log_prob(plans)).sum() / w.abs().sum().clamp(min=1)
        opt.zero_grad(); loss.backward(); opt.step()
    m = evaluate(model, 20000)
    print(f"{name:45s} score {m['score']:.3f}  collisions {m['collision_pct']:5.2f} %  {model.describe()}")

adv = lambda s: (s - s.mean(1, keepdim=True)) / (s.std(1, keepdim=True) + 1e-6)
run("A. SFT on all own tries", lambda s: torch.ones_like(s))
run("B. SFT on the above-average tries only", lambda s: (adv(s) > 0).float())
run("C. weight = advantage (RL)", adv)
```

The remaining questions open up the mechanics of this one loss line: what `log_prob` is,
what the minus sign does, how `backward()` and Adam turn it into a weight change.

---

## Q3. What is `log_prob`, and why is it sometimes positive?

`model.dist(c)` is a batch of bell curves (Gaussians), one per scene: centre `a·c + b`,
width `σ`. `.log_prob(y)` returns **the log of the curve's height at y**:

```
log_prob(y) = -(y - centre)² / (2σ²)  -  log σ  -  0.919          (0.919 = ½·log 2π)
```

- y near the centre: the curve is high, so `log_prob` is large (the model finds y likely).
- y far away: the curve is low, so `log_prob` is very negative.

**Why it can be above 0:** for a continuous y this is a *density*, the curve's height, not a
probability. Probability is the **area** under the curve, and the total area is always
exactly 1, so a narrow curve must be tall:

| σ | peak height | `log_prob` at the centre |
|---|---|---|
| 1.0 | 0.40 | −0.92 |
| 0.4 | 1.00 | 0.00 |
| 0.2 (the SFT planner) | 2.0 | +0.69 |
| 0.05 (the planner after RL) | 8.0 | +2.08 |

The probability itself never exceeds 1. With σ = 0.2, the chance of landing within ±1 cm of
the centre is about height × width = 2.0 × 0.02 m ≈ 4 %.

**It doesn't matter for training.** The probability of a tiny range around y is
`density(y) × width`, so `log P = log density + log width`. `log width` is a constant with
no gradient, so making the density bigger at y *is* making y more likely. Only changes of
`log_prob` matter, never its sign.

For discrete choices (tokens, a menu of options) `log p` is a true log-probability and is
always ≤ 0. Q6 uses such an example.

---

## Q4. For a given plan, `log_prob` is a fixed number. How can training "make it bigger"?

During one update there are three kinds of quantities:

| quantity | example | can the update change it? |
|---|---|---|
| the plan | y = 1.55 (sampled under `no_grad`: just data now) | no |
| its score and advantage | 0.88, adv = +1.19 | no |
| the weights | a = 1.03, b = 1.29, σ = 0.20 | **yes, the only thing that changes** |

`log_prob` is not a stored value: it is **computed from the weights**. Today
`log_prob(1.55) = 0.38` because a = 1.03, b = 1.29, σ = 0.2. Change b and the same plan gets
a different `log_prob`.

So "make `log_prob` bigger" means: **change the weights so the same plan would get a higher
log_prob.** The plan stays where it landed; the bell curve moves.

Measured, for the plan y = 1.55 in the scene c = 0.1, changing only b (σ = 0.2):

| b | centre | log_prob(1.55) |
|---|---|---|
| 1.20 | 1.30 | −0.07 |
| 1.29 (now) | 1.39 | +0.38 |
| 1.35 | 1.45 | +0.57 |
| 1.45 | 1.55 | +0.69 (the centre on the plan: as high as it gets) |

---

## Q5. A positive advantage, doesn't that make the loss large and push the model away?

No. Look at the sign. For one plan:

```
loss = − adv × log_prob(plan)
```

- With **adv = +1.19**: `loss = −1.19 × log_prob`. **Bigger** log_prob gives a **smaller** loss.
- With **adv = −1.25**: `loss = +1.25 × log_prob`. **Smaller** log_prob gives a smaller loss.

And the optimizer does not "push away from what contributes loss". It does one thing only:
it changes the weights in whichever direction makes the loss **go down**. Measured, changing
only b:

**Good plan** (y = 1.55, adv = +1.19), loss = −1.19 × log_prob(1.55):

| b | centre | log_prob(1.55) | loss |
|---|---|---|---|
| 1.20 | 1.30 | −0.07 | +0.09 |
| **1.29 (now)** | 1.39 | +0.38 | **−0.46** |
| 1.35 | 1.45 | +0.57 | −0.68 |
| 1.45 | 1.55 | +0.69 | **−0.82** (lowest: centre on the good plan) |

Downhill from 1.29 is **b up**: the centre moves *toward* the good plan.

**Bad plan** (y = 1.27, adv = −1.25), loss = +1.25 × log_prob(1.27):

| b | centre | log_prob(1.27) | loss |
|---|---|---|---|
| 1.17 | 1.27 | +0.69 | **+0.86** (highest: centre on the bad plan) |
| **1.29 (now)** | 1.39 | +0.50 | +0.63 |
| 1.35 | 1.45 | +0.27 | +0.34 |
| 1.45 | 1.55 | −0.31 | −0.39 |

Downhill is moving the centre *away* from the bad plan.

**The SFT connection:** SFT's loss is `−log_prob(human's plan)`, which is this formula with
adv = +1. Minimising it makes the human's plan more likely. A positive advantage does the
same to a good plan; a negative one flips the sign.

---

## Q6. The cleanest picture: three choices with plain probabilities

No bell curves, no densities. A planner has 3 choices, and after SFT it picks them with:
close 10 %, medium 70 %, wide 20 %.

**How the model stores this.** It keeps one **preference** z per choice and converts them
with softmax:

```
probability of a choice = e^z / (sum of e^z over all choices)
```

Bigger preference gives a bigger share, and the shares always add up to 100 %.

**One RL step, measured:**
1. **Try and grade:** close = 0 (crash), medium = 0.75, wide = 1.0.
2. **Advantage:** the average score is 0.58, so the advantages are close −1.12, medium +0.32,
   wide +0.80.
3. **Update.** For this setup, `backward()` gives each preference the gradient −adv / 3
   (3 = the tries averaged). With learning rate 1, `opt.step()` does
   `new preference = old preference + adv / 3`.
4. **Softmax again.**

| choice | advantage | preference before → after | e^z after | probability before → after |
|---|---|---|---|---|
| close (crash) | −1.12 | −2.303 → −2.676 (down) | 0.069 | 10 % → **6 %** |
| medium | +0.32 | −0.357 → −0.250 (up a little) | 0.779 | 70 % → 70 % |
| wide | +0.80 | −1.609 → −1.343 (up) | 0.261 | 20 % → **24 %** |

The new e^z values add up to 1.109, and dividing by that gives the new shares:
- **close** went down, so it loses share;
- **wide** went up the most, so it gains share;
- **medium** went up about as much as the average, so it keeps its share.

Repeat many times and the crash choice goes toward 0 %. That is RL, completely.

To reproduce it:

```python
import torch
z = torch.log(torch.tensor([0.10, 0.70, 0.20])).requires_grad_(True)
score = torch.tensor([0.0, 0.75, 1.0]); A = (score - score.mean()) / score.std()
loss = -(A * torch.log_softmax(z, 0)).mean(); loss.backward()
z.grad, -A / 3                                   # identical
torch.softmax(z - 1.0 * z.grad, 0)               # [0.062, 0.702, 0.236]
```

---

## Q7. "A negative advantage counts backward". What does that mean?

Take one knob, b (turning it up moves the centre right), and two plans. The centre is at 1.393.

**Question 1, for each plan: which way should b turn to make *this* plan more likely?**
PyTorch's answer is `d log_prob / d b = (y − centre) / σ²`:
- good plan at 1.55 (right of the centre): (1.55 − 1.393) / 0.04 = **+3.9**, turn up;
- bad plan at 1.27 (left of the centre): (1.27 − 1.393) / 0.04 = **−3.1**, turn down.

**Question 2: multiply each answer by its advantage.**
- good plan: +3.9 × (+1.19) = **+4.7**. The advantage **kept** "turn up".
- bad plan: −3.1 × (−1.25) = **+3.8**. The negative advantage **flipped** "turn down" into
  "turn up".

**Question 3: add up.** (+4.7 + 3.8) / 2 = **+4.3**: turn b up. `backward()` stores −4.3 in
`b.grad`, and `opt.step()` moves against the gradient, so b goes up.

The centre moves toward the good plan and away from the bad one: both plans voted the same
way. "Counts backward" = multiplied by a negative number = direction reversed.

---

## Q8. The loss is averaged over all samples. How does it know which sample contributed what?

**The gradient of an average is the average of the per-sample gradients**, because
differentiation is linear:

```
d/db [ -(1/N) Σ log p_i ]  =  (1/N) Σ [ -d log p_i / db ]
```

Each sample's own gradient on b is `−(y_i − centre) / σ²`: a vote "move the centre toward
me", louder the farther away it is. Measured on one SFT batch (centre ≈ 1.14, humans ≈ 1.70):

| y − centre | that sample's gradient on b |
|---|---|
| +0.94 m | −0.541 |
| +0.81 m | −0.468 |
| +0.39 m | −0.226 |

- **b.grad** from the averaged loss: **−0.3219**.
- **The average of the 256 per-sample gradients**, computed one by one: **−0.3219**.

All 256 voted "up" here, because the centre was still below every human choice. Later, once
the centre sits among the human choices, about half vote up and half down, and the average is
near 0.

### How `backward()` actually does it (and how to see it)

`backward()` does not loop over samples, and it never builds 256 separate gradients for a
and b:
1. In the forward pass, the one weight b is **broadcast** into 256 per-sample values,
   `μ_i = a·c_i + b`, shape `[256]`.
2. Going backward, autograd computes the gradient for each `μ_i`, all at once as one vector.
   That vector holds each sample's contribution.
3. Flowing back through the broadcast (one b used 256 times) is a **sum**. So `b.grad` is the
   sum of that vector, and `a.grad` is the sum of the vector times `c_i`.

Verify it in the Debug Console while paused at [line 105](scripts/17_rl_toy.py#L105).
`retain_grad()` keeps the gradient of an intermediate tensor:

```python
d  = model.dist(c)
mu = d.loc;  mu.retain_grad()            # mu_i = a*c_i + b: one value per sample
lp = d.log_prob(human(c));  lp.retain_grad()
loss = -lp.mean()
opt.zero_grad(); loss.backward()

lp.grad[:3]                              # [-0.0039, -0.0039, -0.0039] = -1/256: the mean splits the gradient
mu.grad.shape, mu.grad[:3]               # (256,): one contribution per sample
mu.grad.sum(),      model.b.grad         # measured: -1.696228  -1.696228
(mu.grad * c).sum(), model.a.grad        # measured: -0.722133  -0.722133
```

### Why RL can control who contributes what

In RL each sample's term is multiplied by its advantage **before** averaging:

```
loss = -mean(adv_i · log p_i)    ->    gradient = mean(adv_i · each sample's own gradient)
```

Each vote is scaled by its advantage:
- large positive: a loud vote **toward** that plan;
- negative: a vote **away** from it;
- about 0: hardly a vote.

SFT is the same with every weight equal to 1.

---

## Q9. Does every plan with a positive advantage become more likely?

**On average, and almost always for clearly good or bad plans. Not every single one.** There
are only 3 weights shared by all 512 plans of an RL step, so a plan's `log_prob` changes
because of *all* the votes, not only its own. Measured over the 64 × 8 plans of one step,
with a tiny step size so that only the direction matters:

| advantage | plans | change in log_prob (per unit step) | went up |
|---|---|---|---|
| below −1.5 | 44 | −32.8 | 2 % |
| −1.5 to −0.5 | 96 | −16.5 | 5 % |
| −0.5 to 0 | 65 | −9.2 | 29 % |
| 0 to +0.5 | 142 | +0.8 | 56 % |
| +0.5 to +1.5 | 148 | +21.6 | 98 % |
| above +1.5 | 17 | +31.8 | 100 % |

- **Clearly good** (adv > +0.5): more likely in 98–100 % of cases.
- **Clearly bad** (adv < −0.5): less likely in 95–98 %.
- **Near average:** either way. They move only because the shared centre moved, toward
  them or away.
- **What is guaranteed:** `Σ adv × Δlog_prob > 0` (measured +8660). The step always increases
  the advantage-weighted likelihood as a whole.
- **With a large step** (plain SGD, step size 0.05), this picture breaks down and even good
  plans can go down. That is why RL takes small steps and repeats them many times.

In the 2-scene × 4-plan trace of the next section, every plan with a clear advantage
followed the rule:

| scene | plan y | adv | log_prob before → after |
|---|---|---|---|
| 0 | 1.55 | +1.19 | +0.368 → +0.415 (up) |
| 0 | 1.27 | −1.25 | +0.502 → +0.472 (down) |
| 1 | 2.11 | +1.00 | +0.179 → +0.258 (up) |
| 1 | 1.63 | −1.37 | −0.246 → −0.369 (down) |

---

## Q10. One RL iteration with every tensor visible (2 scenes × 4 plans)

Starting from the SFT weights (a = 1.03, b = 1.29, σ = 0.20):

```
c         [[0.10, 0.10, 0.10, 0.10],     row = one scene, its 4 tries = one group
           [0.60, 0.60, 0.60, 0.60]]
dist.loc  [[1.39, 1.39, 1.39, 1.39],     centre = a*c + b
           [1.91, 1.91, 1.91, 1.91]]
plans     [[1.55, 1.43, 1.41, 1.27],     sampled: same curve, different draws
           [1.92, 1.63, 1.98, 2.11]]
scores    [[0.88, 0.77, 0.76, 0.64],     graded by the judge (no gradient)
           [0.76, 0.53, 0.81, 0.93]]
row mean  [0.76, 0.76]    row std  [0.10, 0.17]
adv       [[ 1.19,  0.11, -0.04, -1.25],
           [ 0.04, -1.37,  0.33,  1.00]]
loss      -0.0755                        its value means nothing; only its gradient matters
grads     a -1.236   b -2.966   log_sigma +0.151
step      a 1.030 -> 1.040   b 1.290 -> 1.300   sigma 0.2000 -> 0.1980
```

b went up because in both scenes the best tries landed **right** of the centre
(1.55 > 1.39, 2.11 > 1.91) and the worst **left** of it (1.27 < 1.39, 1.63 < 1.91).
σ went down: the planner becomes more decisive.

---

## Q11. How does `opt.step()` turn gradients into new weights? (SGD vs Adam)

The script uses **Adam** ([line 102](scripts/17_rl_toy.py#L102): `torch.optim.Adam(..., lr=0.05)`),
not plain gradient descent.

**Plain gradient descent (SGD):**

```
w_new = w - lr × grad
```

With lr = 0.05 and grad = −0.7230: 0 − 0.05 × (−0.7230) = **+0.0362**. Minus a negative is
plus, so the weight goes up.

**Adam** keeps two running averages per weight and divides one by the other:

```
m = 0.9 · m + 0.1 · grad              average gradient       (short memory, ~10 steps)
v = 0.999 · v + 0.001 · grad²         average squared grad   (long memory, ~1000 steps)
m̂ = m / (1 - 0.9^t),   v̂ = v / (1 - 0.999^t)              bias correction (both start at 0)
w_new = w - lr × m̂ / (√v̂ + 1e-8)
```

**The first step is exactly ±lr.** With one gradient, m̂ = grad and √v̂ = |grad|, so the
fraction is ±1. Measured on the first SFT step:

| | a | b | log_sigma |
|---|---|---|---|
| grad | −0.7221 | −1.6962 | −1.9631 |
| `w − grad` (no learning rate) | 0.7221 | 1.6962 | 1.9631 |
| SGD, lr 0.05 | 0.0361 | 0.0848 | 0.0982 |
| **Adam, lr 0.05 (the script)** | **0.05** | **0.05** | **0.05** |

**The second step uses the average gradient.** From a debug session where a's two
gradients were g₁ = −0.7230 and g₂ = −0.6379:

```
m̂ = (0.9·0.1·g₁ + 0.1·g₂) / (1 - 0.9²)                = -0.6782   (≈ 0.474·g₁ + 0.526·g₂)
√v̂ = √((0.999·0.001·g₁² + 0.001·g₂²) / (1 - 0.999²))  = 0.6818
a = 0.05 - 0.05 × (-0.6782 / 0.6818)                  = 0.0997    (model.a shows 0.0997)
```

Using the current gradient g₂ in the numerator instead of m̂ gives 0.0968: the most common
mistake when checking Adam by hand.

**Later steps: Adam's automatic step size.** Measured on b during SFT:

| step | grad of b | m̂ (average) | √v̂ (typical size) | b moved by | b after |
|---|---|---|---|---|---|
| 1 | −1.70 | −1.70 | 1.70 | +0.0500 | 0.050 |
| 5 | −0.97 | −1.27 | 1.34 | +0.0477 | 0.245 |
| 10 | −0.53 | −0.89 | 1.06 | +0.0419 | 0.467 |
| 50 | −0.18 | +0.08 | 0.54 | −0.0071 | 1.224 |
| 300 | −0.62 | −0.00 | 0.57 | +0.0003 | 1.281 |
| 2000 | −0.74 | −0.05 | 0.50 | +0.0047 | 1.294 |

- **Far from the answer:** every batch says "go up", so m̂ ≈ √v̂ and the step is ≈ lr.
- **At the answer:** batches disagree ("a bit up", "a bit down"), so m̂ ≈ 0 while √v̂ stays
  about 0.5, and the steps are tiny. b just jiggles around 1.29.

So the step is about lr when recent gradients agree, much smaller when they disagree, and
never much more than lr.

To check any step in the Debug Console:

```python
a0 = model.a.item()                                       # BEFORE pressing F10 on opt.step()
st = opt.state[model.a]; t = st['step']                   # AFTER the step:
m_hat = st['exp_avg'] / (1 - 0.9**t); v_hat = st['exp_avg_sq'] / (1 - 0.999**t)
a0 - 0.05 * m_hat / (v_hat.sqrt() + 1e-8), model.a.item() # the two match
```

---

## Q12. Where are gradients kept from step to step?

Individual gradients are **not** kept. Two places hold gradient information:

| | where | lifetime | content |
|---|---|---|---|
| this step's gradient | `p.grad` (`model.a.grad`, …) | from `backward()` until the next `zero_grad()` | the exact gradient of the current batch |
| gradient history | `opt.state[p]` (`'exp_avg'`, `'exp_avg_sq'`, `'step'`) | the whole run | Adam's two running averages, not the gradients themselves |

- `backward()` **adds** into `p.grad`. Without `opt.zero_grad()`, this step's gradient would
  pile on top of the last one's. That is why every loop calls it.
- Adam folds each new gradient into its averages inside `opt.step()`: see
  [torch/optim/adam.py lines 447-464](../.venv/lib/python3.12/site-packages/torch/optim/adam.py#L447-L464)
  (`exp_avg.lerp_(...)`, `exp_avg_sq.mul_(beta2).addcmul_(...)`). The buffers have the
  weight's shape, so Adam costs two extra copies of the model in memory.
- To record every gradient, add `history.append([p.grad.clone() for p in model.parameters()])`
  after `loss.backward()`. Without `.clone()` you'd store references that the next step
  overwrites.

In the closed-loop RL code, gradients **are** deliberately summed over steps:
`EdgeRLPolicy._accumulate` adds each planning step's gradient into a per-episode buffer,
because the episode's reward (and so its advantage) is only known when the drive ends
([`closed_loop/edge_rl_policy.py`](closed_loop/edge_rl_policy.py)).

---

## Q13. Debugger gotchas met along the way

- **Debug Console output is a snapshot.** A value printed before `opt.step()` still shows
  the old number after you step past it. Re-type the expression after stepping.
- **Expressions that draw random numbers change the run.** `human(c)`,
  `model.dist(c).sample()` and `torch.rand(...)` advance the global random stream, so every
  later sample differs from a clean run. Example: SFT score 0.711 and 296 crashed plans in a
  debug session, against 0.723 and 263 in a clean run. Read tensors that already exist
  (`plans`, `scores`, `adv`) to keep a run comparable.
- **A breakpoint *on* a line has not executed that line yet.** At line 108 the weights are
  still the old ones; press F10 once.
- **To skip a long loop,** set a breakpoint on the first line after it (line 109 for SFT)
  and press F5.

---

## The whole thing in six sentences

0. The RL loop is the SFT loop trained on the model's own tries, each try weighted by its
   advantage: above-average tries are trained on (more likely), below-average ones are
   un-trained (less likely).
1. The plans and their advantages are fixed data; only the weights change, and only in
   `opt.step()`.
2. `log_prob(plan)` is computed from the weights, so "make it bigger" means "move the bell
   curve toward that plan".
3. `loss = −mean(adv × log_prob)` turns each plan into a vote:
   - positive advantage: move toward it;
   - negative advantage: move away;
   - bigger advantage: louder vote.
4. `backward()` adds all the votes into `p.grad`.
5. `opt.step()` (Adam) moves each weight about lr in the agreed direction while the votes
   agree, and less when they cancel. The next `sample()` then draws more plans like the good
   ones.

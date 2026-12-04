# 16 — Fine-tuning Edge on your own data: the expert only, or the VLM too?

**Question.** If I fine-tune Edge on my own dataset, can I train only the action expert, and
would that damage the VLM's reasoning?

**Answer.**

- **Training only the expert cannot change the reasoning text.** The text is written before the
  expert runs, by weights you did not touch. Measured with the expert our GRPO run trained
  ([`22_expert_only_finetune_check.py`](scripts/22_expert_only_finetune_check.py), config
  3-13): the VLM weights are bit-identical, the reasoning is identical in 36 of 36 candidates
  down to the token ids, and the plans move by 1.81 m on average.
- **What can suffer is the agreement between reasoning and action.** The expert can learn to
  drive in ways the text no longer describes. It can also overfit, as our 4-scene RL run did
  (doc 13).
- **Expert-only training can relearn how image features map to motion,** because the expert
  reads the image tokens directly. Examples: a new vehicle's dynamics, a speed or heading bias
  from a different lens.
- **It cannot change what the VLM sees, writes or answers.** Anything the VLM misreads (cameras
  in the wrong slots, a different number of cameras, a very different rig) needs the VLM
  trained too, and that is where reasoning can degrade.

---

## 1. The two parts and what each one learns

| part | parameters | input | output |
|---|---|---|---|
| VLM: SigLIP vision encoder, projector, 28-layer language model | 2.45 B (92.5 %) | 22 images, ego history, route text | reasoning text, and the KV cache of everything it read |
| action expert: 28-layer flow-matching transformer + action in/out projections | **198.8 M (7.5 %)** | noise + the VLM's KV cache (all 28 layers, all tokens) | 64 × (acceleration, curvature) → trajectory |

A planning call runs them in order ([03](03_INFERENCE_WALKTHROUGH.md)): the VLM writes the
reasoning up to `<|traj_future_start|>`, then the expert denoises a trajectory while attending
the whole cache. The VLM never sees the expert's output, so nothing the expert learns can flow
back into the text.

**The expert reads the images, not just the text.** Where its attention goes
([08](08_EXPERT_ATTENTION.md)):

| keys | share of the expert's attention |
|---|---|
| front wide + front telephoto image tokens | 13.1 % |
| four side and rear image tokens | 3.2 % |
| reasoning text | 4.5 % |
| ego history | 3.2 % |
| route sentence | 2.1 % |
| attention sinks and other prompt text | the rest |

So an expert-only fine-tune can learn a new mapping from the VLM's image features to motion,
for example "on this lens, that magnification means 30 m, not 25 m". It cannot change the
features themselves or the words.

## 1b. How NVIDIA trains the two parts: separate losses, no gradient between them

The Alpamayo-R1 paper ([arXiv 2511.00088](https://arxiv.org/abs/2511.00088), §5.1 "Action
Modality Injection"), Edge's predecessor, trains the two parts with different losses:

- **VLM:** cross-entropy over its token sequence, which includes the **trajectory as discrete
  tokens**: "each trajectory consists of 64 waypoints with 2 quantized values per waypoint
  (acceleration and curvature), resulting in 128 discrete tokens per trajectory". So the VLM
  itself learns to predict the action, as tokens.
- **Expert:** "a vanilla conditional flow matching loss" (the same one as in
  `flow_matching.py`).
- **The link:** "During training, we apply a stop-gradient to the KV-cache produced by the VLM
  to prevent gradients from the expert back-propagating into the VLM weights."

This is "knowledge insulation" (they cite π0.5-KI, Driess et al. 2025). The expert's noisy
flow-matching gradients never touch the VLM, and the VLM learns driving through its own
token loss. The paper describes both losses in the same stage and does not say whether they
share one run. Later stages train the VLM:
- **reasoning SFT:** cross-entropy on reasoning plus trajectory tokens (§5.2);
- **RL:** GRPO on the VLM's outputs (§5.3). NVIDIA's public RL recipe for Alpamayo 1.x states
  it "post-trains the VLM backbone"; the expert is not trained there.

**For Edge** there is no paper, but this repo carries the same ingredients:
- **discrete future-trajectory tokens:** 3,000 bins, `<i1000>`…`<i3999>` in the vocabulary,
  filled only when a future trajectory is supplied, i.e. in training
  ([utils.py `fuse_traj_tokens`](../src/alpamayo2_edge/models/utils.py));
- **a next-token loss helper;**
- **the flow-matching training functions.**

So "train only the expert" is the same kind of update the expert gets in NVIDIA's own recipe:
the VLM never sees the expert's gradients either way.

## 2. Measured: what an expert-only change touches

The GRPO run of [12](12_CLOSED_LOOP_RL.md)/[13](13_CLOSED_LOOP_RL_REPORT.md) trained only
`expert.*`. Swapping its final expert into the released model, on the README sample and 5
held-out samples (seed 43, 6 candidates each):

| | released expert vs GRPO expert |
|---|---|
| expert tensors changed | 237 of 237, ‖ΔW‖/‖W‖ = 1.27 % |
| VLM weights | max difference **0.0** |
| reasoning text | **identical, 36 / 36 candidates** (and identical token ids) |
| trajectories | moved 1.81 m on average (0.45 – 4.65 m per sample) |

The same holds for any expert-only training, supervised or RL. Free-form questions (VQA,
[03](03_INFERENCE_WALKTHROUGH.md)) are untouched too: they never run the expert.

## 3. What can still go wrong with expert-only fine-tuning

1. **Reasoning and action drift apart.** The text stays the same while the trajectory changes.
   Today the expert follows the route sentence and the word "stop", and little else of the
   reasoning ([09](09_REASONING_ACTION_STUDY.md)). If your data teaches it to roll through
   where the VLM writes "stop", explanations and actions stop matching. **Check it:** after
   training, rerun the stop test of [09 §5–6](09_REASONING_ACTION_STUDY.md) (config 3-5e/3-5f).
2. **Overfitting and forgetting in the expert.** 198.8 M parameters fit small datasets easily.
   Our RL run on 4 scenes learned a global left bias that broke held-out scenes (doc 13). Mix
   in PhysicalAI-AV training clips, use a low learning rate with early stopping, and evaluate
   on both your held-out data and the `challenging_scenarios` set
   ([14 §2](14_CAMERA_INTRINSICS.md)).
3. **The wrong reasoning in the training cache.** The expert is conditioned on whatever text is
   in the cache. At inference that is the frozen VLM's *own sampled* reasoning. Train on the
   same: sample the reasoning with the frozen VLM for each training sample, then teacher-force
   it with the anchor (as [`13_cot_intervention.py`](scripts/13_cot_intervention.py) and
   [`16_reasoning_ablation.py`](scripts/16_reasoning_ablation.py) build the cache). `<NOMINAL>`
   is a cheap stand-in; it gave nearly the same plans as the model's own reasoning
   ([09 §7](09_REASONING_ACTION_STUDY.md)). Hand-written reasoning in a different style puts
   the expert on text it will never see at inference.

## 4. When the VLM has to be trained too

Expert-only training is enough when the VLM's description of the scene is still right and only
the mapping to motion is off:

- **a different vehicle:** dynamics, wheelbase, sideslip (`slip_gradient`), acceleration
  ranges;
- **a different driving style or local rules;**
- **a residual lens or mounting bias** after re-rendering the cameras to the fleet's geometry
  ([15 §6](15_CAMERA_PLACEMENT_AND_CONFIGS.md)).

The VLM must be trained when what it perceives or writes is wrong:

- **a different camera layout or count:** the code accepts only the six slots, so this needs
  code changes first ([15 §2](15_CAMERA_PLACEMENT_AND_CONFIGS.md));
- **cameras the fleet never had,** or a strongly different rig that cannot be re-rendered;
- **new scene types the reasoning gets wrong,** or new reasoning labels you want it to produce.

Then reasoning **can** degrade. The usual protections:

- LoRA on the language model rather than full fine-tuning;
- the next-token loss on reasoning targets, kept alongside the flow-matching loss
  (`compute_next_token_loss`, [utils.py:180](../src/alpamayo2_edge/models/utils.py#L180));
- original PhysicalAI-AV data mixed in;
- a check of the reasoning and VQA before and after.

## 5. What a training step looks like (the pieces in this repo)

The repo has no training loop, but it has every piece of the expert's objective:

```
1. VLM, frozen, no_grad:   prompt (22 images, history, route) + reasoning + <|traj_future_start|>  ->  KV cache
2. target:                 your logged 6.4 s future -> action_space.traj_to_action -> 64 x (accel, curvature), normalised
3. noise it:               t ~ 0.999 - 0.999 * Beta(1.5, 1),  x_t = t * x1 + (1 - t) * eps      (flow_matching.py:154)
4. expert, trainable:      v_hat = expert(x_t, t, KV cache)
5. loss:                   MSE(v_hat, x1 - eps)                                               (flow_matching.py:187)
```

- **Memory:** steps 4–5 backpropagate through the expert only. The fp32 master weights and
  Adam state can live in CPU RAM as in [`edge_rl_policy.py`](closed_loop/edge_rl_policy.py),
  which already restricts training to `expert.*`.
- **Caching won't help:** the KV cache is ~380 MB per sample (3,284 tokens × 28 layers × 8 KV
  heads × 128 × K and V × bf16), so it is cheaper to recompute (~0.3 s) than to store.
- **Training the VLM too** means NVIDIA's training recipes
  ([alpamayo-recipes](https://github.com/NVlabs/alpamayo-recipes)), not this repo.

## 6. Run the check

```bash
python study/scripts/22_expert_only_finetune_check.py          # config 3-13, ~2 min
```

| line / name | inspect |
|---|---|
| `before`, `after` | per sample: 6 plans, 6 reasoning texts, generated token ids |
| `vlm_diff` | the largest change to any non-expert weight (0.0) |
| `policy.load(...)` | where only the `expert.*` tensors are replaced |

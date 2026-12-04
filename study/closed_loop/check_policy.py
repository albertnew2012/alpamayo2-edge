"""Offline checks of the RL policy on one dataset clip (no simulator), ~3 min on a 3090.

    python study/closed_loop/check_policy.py

1. eval mode reproduces ``sample_trajectories_from_data`` exactly (same seed);
2. train mode: finite gradients on the expert only, and the cost of a train-mode call;
3. exploration added by the SDE alone (reasoning and starting noise fixed), per noise level;
4. sign check: a tiny GRPO run with reward = end point further left must move plans left.
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import example, load_edge, load_sample, prepare  # noqa: E402
from closed_loop.edge_rl_policy import EdgeRLPolicy  # noqa: E402

model, _ = load_edge()
inputs = prepare(model, load_sample(**example()))
pol = EdgeRLPolicy(model, sde_steps=4, noise_level=1.5, lr=1e-4)
print(f"trainable parameters: {pol.n_params / 1e6:.1f} M in {len(pol.params)} tensors (the expert)")

print("\n1. eval mode vs the library call, seed 123")
torch.manual_seed(123)
torch.cuda.manual_seed_all(123)
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    ref, _, _, ref_extra = model.sample_trajectories_from_data(
        inputs, num_traj_sets=1, num_traj_samples=1, max_generation_length=512,
        diffusion_kwargs={"inference_step": 10}, return_extra=True)
pol.mode = "eval"
xyz, _, extra = pol.act(inputs, seed=123, session=None)
print(f"   max |dxyz| = {float((xyz.float() - ref.float()).abs().max()):.4f} m, same reasoning: "
      f"{str(extra['cot'].reshape(-1)[0]) == str(ref_extra['cot'].reshape(-1)[0])}")

print("\n2. gradients and cost")
for mode in ("eval", "train"):
    pol.mode = mode
    torch.cuda.synchronize()
    t = time.perf_counter()
    for k in range(3):
        pol.act(inputs, seed=200 + k, session="check")
    torch.cuda.synchronize()
    print(f"   {mode}: {(time.perf_counter() - t) / 3:.3f} s per planning call")
g = pol.grad_sum["check"]
print(f"   episode gradient: finite={bool(torch.isfinite(g).all())}, norm {float(g.norm()):.1f}, "
      f"{pol.steps['check']} steps; parameters still holding .grad: "
      f"{sum(p.grad is not None for p in model.parameters())}")
pol.drop_sessions()

print("\n3. exploration from the SDE alone (fixed reasoning and starting noise, 6 SDE draws)")
pol.mode = "train"
for a in (0.5, 1.0, 1.5, 2.0):
    pol.noise_level = a
    spreads = []
    for seed in (11, 12, 13):
        ends = []
        for offset in range(6):
            pol.sde_seed_offset = offset
            ends.append(pol.act(inputs, seed=seed, session="x")[0].reshape(64, 3)[-1, :2].float().cpu().numpy())
        ends = np.stack(ends)
        spreads.append(np.linalg.norm(ends - ends.mean(0), axis=1).mean())
    pol.drop_sessions()
    print(f"   noise level {a}: end-point spread {np.mean(spreads):.2f} m")
pol.sde_seed_offset = 0
pol.noise_level = 1.5


def mean_end_y(n: int = 8) -> float:
    pol.mode = "eval"
    return float(np.mean([pol.act(inputs, seed=900 + k, session=None)[0].reshape(64, 3)[-1, 1].float().cpu()
                          for k in range(n)]))


print("\n4. sign check: reward = end point y (left is +), 4 GRPO iterations x 8 samples, lr 1e-4")
y0 = mean_end_y()
for it in range(4):
    pol.mode = "train"
    rewards = {}
    for k in range(8):
        session = f"it{it}_{k}"
        rewards[session] = float(pol.act(inputs, seed=1000 * it + k, session=session)[0].reshape(64, 3)[-1, 1])
    r = np.array(list(rewards.values()))
    info = pol.grpo_update({s: (v - r.mean()) / (r.std() + 1e-6) for s, v in rewards.items()})
    pol.drop_sessions()
    print(f"   iteration {it}: sampled mean y {r.mean():+.2f} m, weight change {100 * info['weight_drift_rel']:.2f} %")
print(f"   eval mean end y: before {y0:+.2f} m, after {mean_end_y():+.2f} m (must increase)")

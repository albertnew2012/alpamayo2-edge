"""Session 6a: why a driving policy that looks fine on logged data drifts off the road in
closed loop, and what fixes it (DAgger, closed-loop RL). CPU only, a few seconds.

    python study/scripts/24_closed_loop_gap_toy.py

A car drives along a lane that bends gently right (like clipgt-39973d65 after its
intersection). State: lateral offset y from the lane centre (m, + = left) and heading
error psi (rad) relative to the lane. The policy outputs a curvature kappa every 0.1 s.

    y'   = y + v dt sin(psi)
    psi' = psi + v dt (kappa - c)      c = curvature of the road (here -0.004 1/m, a right bend)

Expert (the "human"): kappa = c - k_y y - k_psi psi + small noise, with perfect knowledge of
y and psi. It never leaves the lane centre by more than a few cm, so its demonstrations
contain almost no off-centre states. Demos are on roads of random curvature.

Learner: a linear policy kappa = w . [y_obs, psi_obs, c_seen, 1] fitted by least squares
(behaviour cloning, BC = SFT on logged data). It sees y and psi through perception noise
(5 cm, 3 mrad). In the logs y varies by only ~1 cm, much less than that noise, so least
squares shrinks the "steer back to the centre" gains toward zero (regression dilution /
errors-in-variables): the learner copies the expert's average action but not its feedback.

At test time the learner also sees the road's bend 20 % too weak (a rendering / domain
gap, like a NuRec scene). Rows:

  BC (no gap)   the clean case
  BC            with the gap
  DAgger        with the gap: let the learner drive, ask the expert for the right action in
                the states the LEARNER visited, refit on everything, repeat (Ross et al. 2011)
  GRPO          with the gap: closed-loop RL on its own drives, no expert labels.
                reward = 1 - 10 x off-road - 0.1 x mean |y|; G = 16 drives per group,
                group-normalised advantages, REINFORCE. Exploration is one Gaussian draw
                of the policy weights per drive (Edge explores in action space with SDE
                noise instead; the GRPO update is the same idea)

For each: the OPEN-LOOP error (predict the expert's action from the expert's logged
states: what an open-loop benchmark measures) and the CLOSED-LOOP result (let it drive
8 s from the same start: final |y|, off-road rate). Off-road = |y| > 1.0 m (the lane
half-width minus half the car; the human path in clipgt-39973d65 had 0.1-0.5 m of margin).

Writes study/outputs/closed_loop_gap_toy.json and .png.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import OUT, banner, save_json  # noqa: E402

DT, V, T = 0.1, 12.0, 80  # 10 Hz, 12 m/s (43 km/h), 8 s
C_ROAD = -0.004  # 1/m: a right bend, 250 m radius
K_Y, K_PSI = 0.01, 0.25  # expert gains
EDGE = 1.0  # m of lateral room before touching the road edge
rng = np.random.default_rng(0)


OBS_NOISE = (0.05, 0.003)  # learner's perception noise on y (m) and psi (rad)


def features(y, psi, c_seen, r=None):
    """Learner input; with a generator ``r`` the offsets are seen through perception noise."""
    if r is not None:
        y = y + r.normal(0, OBS_NOISE[0], np.shape(y))
        psi = psi + r.normal(0, OBS_NOISE[1], np.shape(psi))
    return np.stack([y, psi, c_seen, np.ones_like(y)], axis=-1)


def expert(y, psi, c):
    return c - K_Y * y - K_PSI * psi


def drive(policy, n, c_seen_scale=1.0, noise=0.0, seed=1, road=None, learner=True):
    """Roll out ``policy(features) -> kappa`` for n episodes from a near-centre start.

    ``road``: per-episode curvature (default C_ROAD). Returns states [n, T+1, 2], actions,
    observed features [n, T, 4] and the road curvature [n]."""
    r = np.random.default_rng(seed)
    c = np.full(n, C_ROAD) if road is None else road
    y = r.normal(0, 0.02, n)
    psi = r.normal(0, 0.002, n)
    states, actions, feats = [np.stack([y, psi], 1)], [], []
    for _ in range(T):
        feats.append(features(y, psi, c, r))  # what a learner sees here (true road), for fitting
        f = features(y, psi, c * c_seen_scale, r if learner else None)
        kappa = policy(f) + r.normal(0, noise, n)
        y = y + V * DT * np.sin(psi)
        psi = psi + V * DT * (kappa - c)
        states.append(np.stack([y, psi], 1))
        actions.append(kappa)
    return np.stack(states, 1), np.stack(actions, 1), np.stack(feats, 1), c


def expert_policy(f):
    return expert(f[:, 0], f[:, 1], f[:, 2])


def linear(w):
    return lambda f: f @ w


def fit(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def open_loop_error(w, demo_feats, demo_actions):
    """Mean |kappa error| on the expert's logged states (what an open-loop benchmark measures)."""
    return float(np.abs(demo_feats.reshape(-1, 4) @ w - demo_actions.reshape(-1)).mean())


def summarize(states):
    y = states[:, :, 0]
    return {"final_abs_y_m": float(np.abs(y[:, -1]).mean()),
            "offroad_rate": float((np.abs(y) > EDGE).any(1).mean()),
            "max_abs_y_m": float(np.abs(y).max(1).mean())}


def closed_loop(w, c_seen_scale, n=200, seed=7):
    states, *_ = drive(linear(w), n, c_seen_scale, noise=2e-4, seed=seed)
    return summarize(states), states


# ---- expert demonstrations (the logged data), roads of random curvature
roads = np.random.default_rng(0).uniform(-0.01, 0.01, 256)
demo_states, demo_actions, demo_feats, _ = drive(expert_policy, 256, noise=2e-4, seed=0,
                                                 road=roads, learner=False)
s = demo_states[:, :-1].reshape(-1, 2)
banner("Expert data")
print(f"lateral offset in the logs: std {s[:, 0].std() * 100:.1f} cm, max {np.abs(s[:, 0]).max() * 100:.1f} cm; "
      f"perception noise {OBS_NOISE[0] * 100:.0f} cm -> the data hardly shows what to do off-centre")

SCALE = 0.8  # the gap: at test time the learner sees the bend 20 % too weak
w_bc = fit(demo_feats.reshape(-1, 4), demo_actions.reshape(-1))

# ---- DAgger: the learner drives (with the gap), the expert labels the learner's states
w_dagger, Xd, yd = w_bc.copy(), [demo_feats.reshape(-1, 4)], [demo_actions.reshape(-1)]
for it in range(5):
    st, _, ft, c = drive(linear(w_dagger), 128, SCALE, noise=2e-4, seed=100 + it)
    ss = st[:, :-1]
    f_seen = ft.copy()
    f_seen[:, :, 2] *= SCALE  # the learner's view of the road, as at test time
    Xd.append(f_seen.reshape(-1, 4))
    yd.append(expert(ss[:, :, 0], ss[:, :, 1], c[:, None]).reshape(-1))  # the expert's label
    w_dagger = fit(np.concatenate(Xd), np.concatenate(yd))


# ---- GRPO: G drives per group, each with its own draw of the weights, episode reward only
def reward(states):
    y = states[:, :, 0]
    off = (np.abs(y) > EDGE).any(1)
    return 1.0 - 10.0 * off - 0.1 * np.abs(y).mean(1)


w = w_bc.copy()
SIGMA_W = np.array([0.004, 0.08, 0.1, 2e-4])  # exploration std per weight [y, psi, c, 1]
lr, G, history = 0.3, 16, []
for it in range(80):
    eps = np.random.default_rng(10_000 + it).normal(size=(G, 4))
    rewards = np.array([reward(drive(linear(w + SIGMA_W * e), 1, SCALE, noise=2e-4,
                                     seed=20_000 + it * G + g)[0])[0] for g, e in enumerate(eps)])
    adv = (rewards - rewards.mean()) / (rewards.std() + 1e-6)  # group-relative advantage
    # grad log N(w + SIGMA_W e; w, SIGMA_W) = e / SIGMA_W; the step is scaled by SIGMA_W^2
    w = w + lr * SIGMA_W * (adv[:, None] * eps).mean(0)
    history.append(float(rewards.mean()))
w_grpo = w

# ---- evaluate all
rows = {}
for name, wv, scale in [("expert", None, 1.0), ("BC (no gap)", w_bc, 1.0), ("BC", w_bc, SCALE),
                        ("DAgger", w_dagger, SCALE), ("GRPO", w_grpo, SCALE)]:
    if wv is None:
        st, *_ = drive(expert_policy, 200, noise=2e-4, seed=7, learner=False)
        cl, ol = summarize(st), 0.0
    else:
        cl, st = closed_loop(wv, scale)
        ol = open_loop_error(wv, demo_feats, demo_actions)
    rows[name] = {"open_loop_kappa_err": ol, **cl,
                  "weights[y,psi,c,1]": None if wv is None else [float(v) for v in wv],
                  "_states": st}

banner("Open loop vs closed loop")
print(f"{'policy':<12} {'open-loop |dkappa|':>19} {'closed-loop final |y|':>22} {'off-road':>9}   gain on y")
for name, r in rows.items():
    gain = "" if r["weights[y,psi,c,1]"] is None else f"{-r['weights[y,psi,c,1]'][0]:+.4f}"
    print(f"{name:<12} {r['open_loop_kappa_err']:19.2e} {r['final_abs_y_m']:20.2f} m {r['offroad_rate'] * 100:8.0f}%   {gain}")
print(f"(expert gain on y: {K_Y:+.4f}; the GRPO reward rose {history[0]:+.2f} -> {history[-1]:+.2f})")

# ---- figure
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
t = np.arange(T + 1) * DT
colors = {"expert": "k", "BC (no gap)": "tab:blue", "BC": "tab:red", "DAgger": "tab:green", "GRPO": "tab:purple"}
for name, r in rows.items():
    y = r["_states"][:, :, 0]
    axes[0].plot(t, np.median(y, 0), color=colors[name], label=name)
    axes[0].fill_between(t, np.percentile(y, 10, 0), np.percentile(y, 90, 0), color=colors[name], alpha=0.12)
axes[0].axhline(EDGE, color="gray", ls="--")
axes[0].axhline(-EDGE, color="gray", ls="--")
axes[0].set(xlabel="time (s)", ylabel="lateral offset y (m, + left)", title="closed loop: median and 10-90 %")
axes[0].legend(fontsize=8)
names = list(rows)
axes[1].bar(np.arange(len(names)) - 0.2, [rows[n]["open_loop_kappa_err"] * 1e4 for n in names], 0.4,
            label="open-loop |dkappa| x 1e4")
axes[1].bar(np.arange(len(names)) + 0.2, [rows[n]["offroad_rate"] * 100 for n in names], 0.4,
            label="closed-loop off-road %")
axes[1].set_xticks(np.arange(len(names)), names)
axes[1].set(title="the open-loop metric does not see the drift")
axes[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "closed_loop_gap_toy.png", dpi=120)
for r in rows.values():
    r.pop("_states")
save_json(OUT / "closed_loop_gap_toy.json", {"rows": rows, "grpo_reward_curve": history,
                                             "setup": {"dt": DT, "v": V, "steps": T, "road_curvature": C_ROAD,
                                                       "edge_m": EDGE, "perception_scale": SCALE}})
print(f"wrote {OUT / 'closed_loop_gap_toy.png'}")

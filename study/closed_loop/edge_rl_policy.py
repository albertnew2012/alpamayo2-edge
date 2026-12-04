"""Alpamayo 2 Edge as an RL policy: stochastic flow-matching expert with exact log-probs.

The VLM (vision encoder + language model) is frozen. It reads the cameras, history and
route, writes the reasoning, and leaves its KV cache for the expert, exactly as in
``Alpamayo2Edge.sample_trajectories_from_data``. Only the flow-matching expert
(198.8 M parameters) is trained, the recipe of Qwen-Drive stage 4 and of AlpaGym's
diffusion-policy RL.

Exploration and log-probs follow Flow-GRPO (Liu et al. 2025), as AlpaGym does with
``int_method: sde``. Edge's flow runs t = 0 (noise) -> 1 (data) with x_t = t x1 + (1-t) eps
and v = x1 - eps, so the score is -(x - t v) / (1 - t). The marginal-preserving SDE is

    dx = [v - sigma_t^2 (x - t v) / (2 (1 - t))] dt + sigma_t dW,  sigma_t = a sqrt((1 - t) / t)

The first ``10 - K`` Euler steps stay deterministic. The last ``K`` steps are
Euler-Maruyama draws whose Gaussian log-density is differentiable in the expert's weights.
With K = 4 the stochastic steps are t = 0.6, 0.7, 0.8, 0.9 (Qwen-Drive: the final 3 of 10).

The noise is low-frequency, as in Qwen-Drive: it lives in the span of the first M = 6
orthonormal cosine (DCT-II) modes over the 64 waypoints, per action channel (acceleration,
curvature). Isotropic per-waypoint noise integrates to almost nothing (measured: endpoint
spread 1.45 -> 1.50 m at noise level 0.7), while a few smooth modes shift the manoeuvre.
With P = Phi Phi^T the projector onto that span, one step is

    x' = mean + sigma_t sqrt(dt) Phi eps,  mean = x + dt [v - (sigma_t^2 / 2) P (x - t v) / (1 - t)]

and log pi(x' | x) is the Gaussian density of Phi^T (x' - mean) in the 2M-dimensional
coefficient space (Qwen-Drive's "likelihood surrogate").

Gradient accumulation: in ``train`` mode every call backpropagates its log-prob and adds
the expert gradient to a per-episode buffer, so an episode's sum of grad log pi is ready the
moment it ends. GRPO then needs only the episode rewards: grad J = mean_rows(A_e grad log pi).
This is exact on-policy GRPO with one optimisation iteration and no KL term, the setting of
AlpaGym's Alpamayo 1.5 recipe (``grpo_optimization_iterations: 1``, ``kl_beta: 0``).
"""

from __future__ import annotations

import functools
import math
import threading
import time
from pathlib import Path
from typing import Any

import torch

import alpamayo2_edge.helper as edge_helper
import alpamayo2_edge.models.alpamayo2_edge as edge_module
from alpamayo2_edge.models.alpamayo2_edge import Alpamayo2Edge
from alpamayo2_edge.models.expert_utils import build_expert_pos_ids_and_attn_mask
from alpamayo2_edge.models.utils import fuse_traj_tokens

# prepare_model_inputs reloads the HF processor from disk on every call (~1.5 s of the
# ~1.6 s it takes). Cache it per (tokenizer, config); the outputs are unchanged.
_uncached_get_processor = edge_helper.get_processor


class _ById:
    """Hashable wrapper so lru_cache keys on object identity."""

    def __init__(self, obj: Any):
        self.obj = obj

    def __hash__(self) -> int:
        return id(self.obj)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _ById) and other.obj is self.obj


@functools.lru_cache(maxsize=4)
def _processor_for(tokenizer: _ById, config: _ById) -> Any:
    return _uncached_get_processor(tokenizer.obj, config.obj)


def install_processor_cache() -> None:
    edge_helper.get_processor = lambda tokenizer, config: _processor_for(_ById(tokenizer), _ById(config))


@functools.lru_cache(maxsize=8)
def _dct_basis_cpu(n: int, m: int) -> torch.Tensor:
    k = torch.arange(m, dtype=torch.float64)
    i = torch.arange(n, dtype=torch.float64)
    basis = torch.cos(math.pi * (i[:, None] + 0.5) * k[None, :] / n) * math.sqrt(2.0 / n)
    basis[:, 0] = math.sqrt(1.0 / n)
    return basis.float()


def _dct_basis(n: int, m: int, device: torch.device) -> torch.Tensor:
    return _dct_basis_cpu(n, m).to(device)


class EdgeRLPolicy:
    """Wrap a loaded Edge model; act in ``eval`` (ODE) or ``train`` (SDE + grads) mode."""

    N_STEPS = 10

    def __init__(
        self,
        model: Alpamayo2Edge,
        sde_steps: int = 4,
        noise_level: float = 0.7,
        lr: float = 3e-5,
        max_grad_norm: float = 1.0,
        trainable: bool = True,
        n_modes: int = 6,
    ):
        install_processor_cache()
        self.model = model
        self.n_modes = n_modes
        self.device = next(model.parameters()).device
        self.sde_steps = sde_steps
        self.noise_level = noise_level
        self.max_grad_norm = max_grad_norm
        self.mode = "eval"
        # Trajectory candidates per planning call in eval mode (one chain of thought, N flow
        # samples; the driver picks one, e.g. CLOSEST_LATERAL as in AlpaSim's Edge preset).
        self.num_samples = 1
        # Eval mode only: when set, this text replaces the model's own reasoning (teacher
        # forcing, as in study/scripts/16_reasoning_ablation.py), e.g. "<NOMINAL>".
        self.force_cot: str | None = None
        # Eval mode only: "straight" shows the model a straight, constant-speed ego history in
        # its prompt (the 57 history tokens) while the plan is still decoded from the true
        # history. Tests the copycat effect: does the plan extrapolate the car's own drift?
        self.history_tokens: str | None = None
        # Per session, one row per planning call: course offset at t0 (rad, + = moving left of
        # the body yaw), speed, lateral motion over the last 1 s and the plan's lateral offset
        # at 3 s (m, + = left, t0 rig frame; mean over candidates).
        self.t0_log: dict[str, list[dict[str, float]]] = {}
        # KL to the released expert (enable_kl): a frozen copy predicts the reference mean of
        # every SDE step; the policy pays beta * KL(pi || pi_ref) per step, as in Flow-GRPO.
        self.kl_beta = 0.0
        self.ref_expert: torch.nn.Module | None = None
        self.kl_grad_sum: torch.Tensor | None = None
        self.kl_rows = 0
        self.kl_value_sum = 0.0
        self._last_kl: torch.Tensor | None = None
        self.lock = threading.Lock()
        for name, p in model.named_parameters():
            p.requires_grad_(trainable and name.startswith("expert."))
        self.names = [n for n, p in model.named_parameters() if p.requires_grad]
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.n_params = sum(p.numel() for p in self.params)
        # fp32 master weights, Adam state and per-episode gradient sums live in CPU RAM: on a
        # 24 GB card the NuRec renderer takes up to 15 GB next to the model.
        self.master = [p.detach().float().cpu().clone() for p in self.params]
        self.initial = [m.clone() for m in self.master]
        self.optimizer = torch.optim.AdamW(self.master, lr=lr, betas=(0.9, 0.999), eps=1e-8,
                                           weight_decay=0.0) if self.params else None
        # Per-episode state, keyed by AlpaSim session uuid.
        self.grad_sum: dict[str, torch.Tensor] = {}
        self.steps: dict[str, int] = {}
        self.logp_sum: dict[str, float] = {}
        self.cots: dict[str, list[str]] = {}
        self._last_logp: torch.Tensor | None = None
        self._seed = 0
        self.sde_seed_offset = 0  # SDE noise has its own generator: seed + offset
        self.last_act = 0.0  # wall time of the last planning call (watchdog)
        # Probe: one planning input captured during training, re-planned with a fixed seed after
        # each update to show how far the update moved the plan (see probe_plan).
        self.probe_at: int | None = None  # capture the probe_at-th call of the first session
        self.probe_inputs: dict[str, Any] | None = None
        self.probe_seed = 0

    # ------------------------------------------------------------------ acting

    def enable_kl(self, beta: float) -> None:
        """Penalise beta * KL(pi_theta || pi_release) on every SDE step (needs ~0.4 GB more GPU)."""
        import copy

        self.kl_beta = beta
        if beta > 0 and self.ref_expert is None:
            self.ref_expert = copy.deepcopy(self.model.expert).eval().requires_grad_(False)
            self.kl_grad_sum = torch.zeros(self.n_params, dtype=torch.float32)

    def act(self, inputs: dict[str, Any], seed: int, session: str | None) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Return (xyz [1,1,1,64,3], rot [1,1,1,64,3,3], extra) for one planning cycle."""
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self._seed = seed
        self.last_act = time.time()
        train = self.mode == "train" and session is not None
        stochastic = train or self.mode == "sde"  # "sde": the training sampler, without gradients
        sample = Alpamayo2Edge.sample_trajectories_from_data.__wrapped__  # skip @inference_mode
        kwargs = dict(num_traj_sets=1, num_traj_samples=1 if stochastic else self.num_samples,
                      max_generation_length=512,
                      diffusion_kwargs={"inference_step": self.N_STEPS}, return_extra=True)
        with self.lock:
            if stochastic:
                self.model._sample_actions = self._sde_sample_actions  # instance override
            if self.history_tokens == "straight" and not stochastic:
                edge_module.fuse_traj_tokens = self._fuse_with_straight_history
            try:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    if self.force_cot is not None and not stochastic:
                        xyz, rot, extra = self._forced_cot_sample(inputs, self.force_cot, seed)
                    else:
                        xyz, rot, _, extra = sample(self.model, inputs, **kwargs)
            finally:
                self.model.__dict__.pop("_sample_actions", None)
                edge_module.fuse_traj_tokens = fuse_traj_tokens
            if session is not None:
                self._log_t0(session, inputs, xyz)
            if train:
                self._accumulate(session)
                if (self.probe_at is not None and self.probe_inputs is None
                        and self.steps[session] == self.probe_at):
                    self.probe_inputs = edge_helper.to_device(inputs, "cpu")
                    self.probe_seed = seed
            else:
                self._last_logp = None
            if session is not None:
                self.cots.setdefault(session, []).append(str(extra["cot"].reshape(-1)[0]))
        return xyz, rot, extra

    @staticmethod
    def straight_history(xyz: torch.Tensor, rot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """A straight ego history along +x at the speed of the last 0.5 s, ending at the origin."""
        n = xyz.shape[-2]
        speed = (xyz[..., -1, :2] - xyz[..., -6, :2]).norm(dim=-1) / 0.5
        steps = torch.arange(-(n - 1), 1, device=xyz.device, dtype=xyz.dtype) * 0.1
        straight = torch.zeros_like(xyz)
        straight[..., 0] = speed[..., None] * steps
        eye = torch.eye(3, device=rot.device, dtype=rot.dtype)
        return straight, eye.expand_as(rot).clone()

    def _fuse_with_straight_history(self, history_tokenizer, future_tokenizer, input_ids, traj_data, traj_ids):
        xyz, rot = self.straight_history(traj_data["ego_history_xyz"], traj_data["ego_history_rot"])
        return fuse_traj_tokens(history_tokenizer, future_tokenizer, input_ids,
                                {"ego_history_xyz": xyz, "ego_history_rot": rot}, traj_ids)

    def _log_t0(self, session: str, inputs: dict[str, Any], xyz: torch.Tensor) -> None:
        hx = inputs["ego_history_xyz"][:, -1].float()
        hr = inputs["ego_history_rot"][:, -1].float()
        states = self.model.expert.action_space.estimate_t0_states(hx, hr)
        theta = states.get("theta", torch.zeros_like(states["v"]))
        self.t0_log.setdefault(session, []).append({
            "course_offset_rad": float(theta.reshape(-1)[0]),
            "v": float(states["v"].reshape(-1)[0]),
            "hist_dy_1s": float(hx[0, -1, 1] - hx[0, -11, 1]),
            "plan_y_3s": float(xyz[..., 29, 1].float().mean()),
        })

    def _forced_cot_sample(self, inputs: dict[str, Any], cot: str, seed: int):
        """Plan with ``cot`` forced in place of the model's reasoning; same output shapes as
        ``sample_trajectories_from_data`` ([1, 1, N, 64, 3], [1, 1, N, 64, 3, 3], {"cot"})."""
        import numpy as np

        m, cfg = self.model, self.model.config
        td = inputs["tokenized_data"]
        fuse = self._fuse_with_straight_history if self.history_tokens == "straight" else fuse_traj_tokens
        prompt = fuse(m.history_traj_tokenizer, m.future_traj_tokenizer, td["input_ids"],
                      {k: inputs[k] for k in ("ego_history_xyz", "ego_history_rot")}, cfg.traj_ids)
        forced = m.tokenizer(cot + "\n", add_special_tokens=False)["input_ids"] + [cfg.traj_ids["future_start"]]
        ids = torch.cat([prompt, torch.tensor([forced], device=prompt.device)], dim=1)
        types = torch.cat([td["mm_token_type_ids"], torch.zeros_like(ids[:, prompt.shape[1]:])], 1)
        out = m.vlm.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True,
                          pixel_values=td["pixel_values"], image_grid_thw=td["image_grid_thw"],
                          mm_token_type_ids=types)
        cache, length = out.past_key_values, ids.shape[1]
        positions, mask = build_expert_pos_ids_and_attn_mask(
            offset=torch.tensor([length], device=ids.device), rope_deltas=m.vlm.model.rope_deltas,
            kv_cache_seq_len=length, n_diffusion_tokens=64, b_star=1, device=ids.device,
            prefix_mask=torch.ones_like(prompt))
        xyzs, rots = [], []
        for k in range(self.num_samples):
            generator = torch.Generator(device=ids.device).manual_seed(seed * 100 + k)
            action = m._sample_actions(cache, length, positions, mask, 1, ids.device,
                                       {"inference_step": self.N_STEPS, "generator": generator})
            xyz, rot = m.expert.action_space.action_to_traj(
                action, inputs["ego_history_xyz"][:, -1], inputs["ego_history_rot"][:, -1])
            xyzs.append(xyz.reshape(64, 3))
            rots.append(rot.reshape(64, 3, 3))
        cots = np.array([[[cot] * self.num_samples]], dtype=object)
        return torch.stack(xyzs)[None, None], torch.stack(rots)[None, None], {"cot": cots}

    def _sde_sample_actions(self, cache, prefix_length, position_ids, attention_mask,
                            expert_batch, device, diffusion_kwargs) -> torch.Tensor:
        """Drop-in for ``Alpamayo2Edge._sample_actions``: ODE then K SDE steps with log-probs."""
        m = self.model
        dims = m.expert.action_space.get_action_space_dims()

        def step_fn(x: torch.Tensor, t: torch.Tensor, expert=None) -> torch.Tensor:
            expert = m.expert if expert is None else expert
            emb = expert.action_in_proj(x, t).reshape(expert_batch, dims[0], -1)
            try:
                out = expert.expert(inputs_embeds=emb, position_ids=position_ids,
                                    past_key_values=cache, attention_mask=attention_mask,
                                    use_cache=True, is_causal=False)
            finally:
                cache.crop(prefix_length)
            return expert.action_out_proj(out.last_hidden_state).reshape(-1, *dims)

        n = self.N_STEPS
        phi = _dct_basis(dims[0], self.n_modes, device)  # [64, M], orthonormal columns
        gen = torch.Generator(device=device).manual_seed(self._seed * 7919 + self.sde_seed_offset)
        x = torch.randn(expert_batch, *dims, device=device)
        times = torch.linspace(0.0, 1.0, n + 1, device=device)
        logp = torch.zeros((), device=device)
        kl = torch.zeros((), device=device)
        use_kl = self.kl_beta > 0 and self.ref_expert is not None and self.mode == "train"
        for i in range(n):
            t = float(times[i])
            dt = float(times[i + 1] - times[i])
            t_b = times[i].view(1, 1, 1).expand(expert_batch, 1, 1)
            if i < n - self.sde_steps:
                v = step_fn(x, t_b)
                x = x + dt * v
                continue
            with torch.enable_grad():
                v = step_fn(x, t_b).float()
                sigma = self.noise_level * math.sqrt((1.0 - t) / t)
                score_dir = (x - t * v) / (1.0 - t)                       # = -score
                projected = torch.einsum("nm,km,bkc->bnc", phi, phi, score_dir)
                mean = x + dt * (v - 0.5 * sigma**2 * projected)
                std = sigma * math.sqrt(dt)
                eps = torch.randn(expert_batch, self.n_modes, dims[1], device=device, generator=gen)
                x_next = mean.detach() + std * torch.einsum("nm,bmc->bnc", phi, eps)
                coeff = torch.einsum("nm,bnc->bmc", phi, x_next - mean) / std  # = eps, with grad
                logp = logp + (-0.5 * coeff.pow(2).sum()
                               - coeff.numel() * (math.log(std) + 0.5 * math.log(2 * math.pi)))
                if use_kl:
                    # Both policies put the same Gaussian noise (std, in the span of phi) around
                    # their own mean, so KL = |phi^T (mean - mean_ref)|^2 / (2 std^2).
                    with torch.no_grad():
                        v_ref = step_fn(x, t_b, self.ref_expert).float()
                        proj_ref = torch.einsum("nm,km,bkc->bnc", phi, phi, (x - t * v_ref) / (1.0 - t))
                        mean_ref = x + dt * (v_ref - 0.5 * sigma**2 * proj_ref)
                    gap = torch.einsum("nm,bnc->bmc", phi, mean - mean_ref) / std
                    kl = kl + 0.5 * gap.pow(2).sum()
            x = x_next
        self._last_logp = logp
        self._last_kl = kl if use_kl else None
        return x.detach()

    def _accumulate(self, session: str) -> None:
        logp, kl = self._last_logp, self._last_kl
        self._last_logp = self._last_kl = None
        for p in self.params:
            p.grad = None
        if kl is not None and kl.requires_grad:
            kl.backward(retain_graph=True)  # the KL gradient does not depend on the advantage
            offset = 0
            for p in self.params:
                k = p.numel()
                if p.grad is not None:
                    self.kl_grad_sum[offset:offset + k].add_(p.grad.reshape(-1).cpu())
                p.grad = None
                offset += k
            self.kl_rows += 1
            self.kl_value_sum += float(kl)
        logp.backward()
        if session not in self.grad_sum:
            self.grad_sum[session] = torch.zeros(self.n_params, dtype=torch.float32)
        buffer = self.grad_sum[session]
        offset = 0
        for p in self.params:
            n = p.numel()
            buffer[offset:offset + n].add_(p.grad.reshape(-1).cpu())  # bf16 copy, fp32 sum
            p.grad = None
            offset += n
        self.steps[session] = self.steps.get(session, 0) + 1
        self.logp_sum[session] = self.logp_sum.get(session, 0.0) + float(logp)

    def probe_plan(self) -> tuple[Any, str] | None:
        """Re-plan the captured probe input in eval mode (ODE, fixed seed): (xy [64, 2], reasoning).

        The VLM is frozen and the seed is fixed, so the reasoning and the starting noise are the
        same every time; any change in the plan comes from the expert's weights alone.
        """
        if self.probe_inputs is None:
            return None
        mode, self.mode = self.mode, "eval"
        try:
            xyz, _, extra = self.act(edge_helper.to_device(self.probe_inputs, self.device),
                                     seed=self.probe_seed, session=None)
        finally:
            self.mode = mode
        return xyz.reshape(-1, 3)[:, :2].float().cpu().numpy(), str(extra["cot"].reshape(-1)[0])

    def finish_session(self, session: str) -> None:
        """Hook for AlpaSim's close_session (gradient sums already live on CPU)."""

    def drop_sessions(self) -> None:
        self.grad_sum.clear()
        self.steps.clear()
        self.logp_sum.clear()
        self.cots.clear()
        self.t0_log.clear()
        if self.kl_grad_sum is not None:  # an iteration without an update must not leak its KL
            self.kl_grad_sum.zero_()
        self.kl_rows, self.kl_value_sum = 0, 0.0

    # ------------------------------------------------------------------ learning

    def grpo_update(self, advantages: dict[str, float]) -> dict[str, float]:
        """One GRPO step: maximise mean_rows(A_e * log pi) over the episodes given.

        ``advantages`` maps session uuid -> group-normalised advantage. Rows are policy
        steps, so the gradient is sum_e A_e * grad_sum_e / sum_e steps_e (AlpaGym averages
        its loss over valid rows the same way).
        """
        sessions = [s for s in advantages if s in self.grad_sum]
        rows = sum(self.steps[s] for s in sessions)
        if not sessions or rows == 0:
            return {"rows": 0}
        with self.lock:
            g = torch.zeros(self.n_params, dtype=torch.float32)
            for s in sessions:
                if advantages[s] != 0.0:
                    g.add_(self.grad_sum[s], alpha=advantages[s])
            g.div_(rows)
            grad_norm = float(g.norm())
            kl_mean = kl_grad_norm = 0.0
            if self.kl_beta > 0 and self.kl_rows:
                kl_mean = self.kl_value_sum / self.kl_rows
                kl_grad = self.kl_grad_sum / self.kl_rows
                kl_grad_norm = float(kl_grad.norm())
                g.add_(kl_grad, alpha=-self.kl_beta)  # ascend J - beta * KL
                self.kl_grad_sum.zero_()
                self.kl_rows, self.kl_value_sum = 0, 0.0
            offset = 0
            for master in self.master:
                n = master.numel()
                master.grad = (-g[offset:offset + n]).view_as(master)  # minimise -J
                offset += n
            torch.nn.utils.clip_grad_norm_(self.master, self.max_grad_norm)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            for p, master in zip(self.params, self.master, strict=True):
                p.data.copy_(master.data.to(device=p.device, dtype=p.dtype))
            drift = math.sqrt(sum(float((m - i).pow(2).sum()) for m, i in zip(self.master, self.initial, strict=True)))
            norm0 = math.sqrt(sum(float(i.pow(2).sum()) for i in self.initial))
        return {"rows": rows, "episodes": len(sessions), "grad_norm": grad_norm,
                "weight_drift_rel": drift / norm0, "kl_per_step": kl_mean, "kl_grad_norm": kl_grad_norm}

    # ------------------------------------------------------------------ checkpoints

    def save(self, path: Path, extra: dict | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"names": self.names,
                    "master": [m.cpu() for m in self.master],
                    "optimizer": self.optimizer.state_dict() if self.optimizer else None,
                    "extra": extra or {}}, path)

    def load(self, path: Path, with_optimizer: bool = True) -> dict:
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state["names"] != self.names:
            raise ValueError("checkpoint parameter names differ from the model's")
        with self.lock:
            for p, master, saved in zip(self.params, self.master, state["master"], strict=True):
                master.data.copy_(saved)
                p.data.copy_(master.data.to(device=p.device, dtype=p.dtype))
            if with_optimizer and self.optimizer and state["optimizer"]:
                self.optimizer.load_state_dict(state["optimizer"])
        return state.get("extra", {})

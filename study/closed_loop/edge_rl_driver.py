"""External AlpaSim driver for Alpamayo 2 Edge that can also collect GRPO gradients.

AlpaSim normally launches its own Edge driver container. With ``driver_source=external_static``
and ``wizard.debug_flags.use_localhost=true`` it instead connects to a driver at
``localhost:<port>``; this module provides that driver, running on the host inside the
AlpaSim virtualenv, with this repository's ``src`` first on ``PYTHONPATH``.

It reuses AlpaSim's own gRPC service (``alpasim_driver.main.EgoDriverService``) and its Edge
adapter (``Alpamayo2EdgeModel``: camera buffering, frame selection, ego history, selection of
the returned plan) and changes three things:

* ``predict`` calls ``EdgeRLPolicy.act`` instead of ``sample_trajectories_from_data``:
  identical in ``eval`` mode (checked bit-exact), stochastic with log-probs in ``train`` mode;
* every prediction is tagged with its session uuid, so the policy can sum each episode's
  gradient (sessions are AlpaSim rollouts, one directory per uuid under ``rollouts/``);
* the HF processor is cached (``install_processor_cache``), removing ~1.4 s per step.
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import alpasim_driver.main as driver_main
import grpc
import numpy as np
import torch
from alpasim_driver.models.alpamayo2_edge_model import Alpamayo2EdgeModel
from alpasim_driver.models.base import ModelInputValidationError, ModelPrediction, PredictionInput
from alpasim_driver.models.trajectory_selection import plan_in_local_frame, select_trajectory
from alpasim_driver.schema import DriverConfig
from alpasim_grpc.v0.egodriver_pb2_grpc import add_EgodriverServiceServicer_to_server
from closed_loop.edge_rl_policy import EdgeRLPolicy
from omegaconf import OmegaConf

logger = logging.getLogger("edge_rl_driver")

POLICY_KWARGS: dict[str, Any] = {}
POLICY: EdgeRLPolicy | None = None


class EdgeRLModel(Alpamayo2EdgeModel):
    """AlpaSim's Edge adapter with the RL policy in place of the library sampler."""

    def __init__(self, model_cfg, device):
        super().__init__(model_cfg, device)
        global POLICY
        POLICY = EdgeRLPolicy(self._model, **POLICY_KWARGS)
        POLICY.num_samples = int(model_cfg.num_trajectory_samples)  # eval mode only
        self.current_sessions: list[str | None] = []
        self.timing = {"calls": 0, "prepare_s": 0.0, "act_s": 0.0, "batch_s": 0.0}

    def predict_batch(self, inputs: list[PredictionInput]) -> list[ModelPrediction]:
        sessions = self.current_sessions or [None] * len(inputs)
        return [self._predict_one(i, s) for i, s in zip(inputs, sessions, strict=True)]

    def _predict_one(self, prediction_input: PredictionInput, session: str | None) -> ModelPrediction:
        if not prediction_input.ego_pose_history:
            raise ModelInputValidationError("Edge requires ego pose history")
        t0_us = int(prediction_input.ego_pose_history[-1].timestamp_us)
        start = time.perf_counter()
        prepared = self._prepare_sample(prediction_input, t0_us)
        inputs = self._helper.prepare_model_inputs(prepared["sample"], self._model.config, self._model.tokenizer)
        inputs = self._helper.to_device(inputs, device=self._device)
        mid = time.perf_counter()
        xyz, rotations, extra = POLICY.act(inputs, seed=int(prediction_input.inference_seed), session=session)
        self.timing["calls"] += 1
        self.timing["prepare_s"] += mid - start
        self.timing["act_s"] += time.perf_counter() - mid
        positions = xyz[0, 0].float().cpu().numpy()
        rotations = rotations[0, 0].float().cpu().numpy()
        timestamps = t0_us + np.arange(1, positions.shape[1] + 1, dtype=np.uint64) * 100_000
        selected = select_trajectory(
            candidate_positions=positions,
            candidate_timestamps_us=timestamps,
            previous_plan_in_local=prediction_input.previous_plan,
            pose_local_to_rig_t0=prepared["origin"],
            strategy=self._strategy,
            max_num_distance_points=self._selection.max_num_distance_points,
            skip_first_n_distance_points=self._selection.skip_first_n_distance_points,
        )
        return ModelPrediction(
            candidate_positions=positions,
            candidate_rotations=rotations,
            selected_index=selected,
            reasoning_text=str(extra["cot"][0, 0, selected]) if "cot" in extra else None,
            model_t0_us=t0_us,
            pose_local_to_rig_t0=prepared["origin"],
            waypoint_timestamps_us=timestamps,
            selected_plan=plan_in_local_frame(positions[selected], rotations[selected], timestamps,
                                              prepared["origin"]),
        )


class RLDriverService(driver_main.EgoDriverService):
    """Tag each batch with its session uuids; release gradient buffers on close."""

    def _run_batch(self, batch):
        with self._sessions_lock:
            by_id = {id(session): uuid for uuid, session in self._sessions.items()}
        self._model.current_sessions = [by_id.get(id(job.session)) for job in batch]
        start = time.perf_counter()
        try:
            return super()._run_batch(batch)
        finally:
            self._model.current_sessions = []
            timing = self._model.timing
            timing["batch_s"] += time.perf_counter() - start
            if timing["calls"] and timing["calls"] % 100 == 0:
                n = timing["calls"]
                logger.info("driver timing over %d calls: prepare %.3f s, policy %.3f s, whole batch %.3f s",
                            n, timing["prepare_s"] / n, timing["act_s"] / n, timing["batch_s"] / n)

    def close_session(self, request, context):
        result = super().close_session(request, context)
        if POLICY is not None:
            POLICY.finish_session(request.session_uuid)
        return result


def _create_model(cfg, device, camera_ids, context_length, output_frequency_hz):
    return EdgeRLModel.from_config(cfg, device, camera_ids, context_length, output_frequency_hz)


def start_driver(driver_config_yaml: Path, checkpoint_path: Path, port: int, output_dir: Path,
                 policy_kwargs: dict[str, Any], overrides: list[str] | None = None
                 ) -> tuple[grpc.Server, EdgeRLPolicy]:
    """Load Edge, wrap it in the RL policy and serve AlpaSim's egodriver gRPC API.

    ``overrides`` are dotlist edits of the driver config, e.g.
    ``["model.num_trajectory_samples=6", "model.trajectory_selection.strategy=CLOSEST_LATERAL"]``.
    """
    POLICY_KWARGS.clear()
    POLICY_KWARGS.update(policy_kwargs)
    raw = OmegaConf.load(driver_config_yaml)
    raw.port = port
    raw.model.checkpoint_path = str(checkpoint_path)
    raw.output_dir = str(output_dir)
    raw = OmegaConf.merge(raw, OmegaConf.from_dotlist(overrides or []))
    cfg = OmegaConf.merge(OmegaConf.structured(DriverConfig), raw)
    driver_main._create_model = _create_model  # EgoDriverService.__init__ looks it up at call time
    server = grpc.server(ThreadPoolExecutor(max_workers=16))
    service = RLDriverService(cfg=cfg)
    add_EgodriverServiceServicer_to_server(service, server)
    server.add_insecure_port(f"0.0.0.0:{port}")
    server.start()
    logger.info("Edge RL driver listening on 0.0.0.0:%d", port)
    server._alpasim_service = service  # keep a handle for shutdown
    return server, POLICY


def stop_driver(server: grpc.Server) -> None:
    server.stop(grace=None).wait()
    service = getattr(server, "_alpasim_service", None)
    if service is not None:
        service.stop_worker()
    torch.cuda.empty_cache()


def wait_forever() -> None:
    threading.Event().wait()

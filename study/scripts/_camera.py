"""Camera models and intrinsics re-rendering for the camera-intrinsics study (doc 14).

Edge never reads camera calibration: it sees raw pixels and a camera name. To find out what
a different camera would do to its output, every input frame is re-rendered as if it had
been captured by a camera with other intrinsics, at the same position and orientation:

    target pixel --(target model: pixel2ray)--> ray --(recorded f-theta model: ray2pixel)-->
    source pixel --> bilinear sample of the recorded frame

No depth is needed: changing intrinsics at a fixed camera centre is a pure per-pixel warp.
Rays the recorded lens never saw (outside its field of view) come out black.

Camera frame convention (the SDK's): z out of the lens, x right, y down; pixels from the
top-left corner, x right, y down.
"""

from __future__ import annotations

import dataclasses
import functools
import math

import numpy as np
import torch
import torch.nn.functional as F

# Edge camera id -> SDK sensor name (the six cameras of the driving prompt).
CAMERA_NAMES = {
    0: "camera_cross_left_120fov",
    1: "camera_front_wide_120fov",
    2: "camera_cross_right_120fov",
    3: "camera_rear_left_70fov",
    5: "camera_rear_right_70fov",
    6: "camera_front_tele_30fov",
}


def _xp(a):
    return torch if isinstance(a, torch.Tensor) else np


def _norm(a, keepdims: bool = False):
    return (a ** 2).sum(-1, keepdims=keepdims) ** 0.5


def _floor(a, v: float = 1e-12):
    return a.clamp_min(v) if isinstance(a, torch.Tensor) else np.maximum(a, v)


def _poly(x, coef):
    """Horner evaluation; works on numpy arrays and torch tensors."""
    out = x * 0 + coef[-1]
    for c in coef[-2::-1]:
        out = out * x + c
    return out


@dataclasses.dataclass(frozen=True)
class FTheta:
    """f-theta (equidistant-polynomial) fisheye: r = fw(theta), theta = bw(r)."""

    width: int
    height: int
    cx: float
    cy: float
    fw: tuple  # theta (rad) -> radius (px), polynomial coefficients, lowest order first
    bw: tuple  # radius (px) -> theta (rad)
    r_max: float  # largest radius where bw is trusted (the defining image's farthest corner)

    @classmethod
    def from_sdk(cls, model) -> FTheta:
        cx, cy = (float(v) for v in model.principal_point)
        corners = np.array([[0, 0], [model.width, 0], [0, model.height], [model.width, model.height]])
        r_max = float(np.linalg.norm(corners - [cx, cy], axis=1).max())
        return cls(int(model.width), int(model.height), cx, cy, tuple(model.th2r.coef),
                   tuple(model.r2th.coef), r_max)

    @property
    def focal(self) -> float:
        """Pixels per radian at the image centre (d r / d theta at theta = 0)."""
        return float(self.fw[1])

    @property
    def theta_max(self) -> float:
        return float(_poly(self.r_max, self.bw))

    def ray2pixel(self, ray):
        xp = _xp(ray)
        theta = xp.arccos(xp.clip(ray[..., 2] / _floor(_norm(ray)), -1.0, 1.0))
        r = _poly(theta, self.fw)
        xy = ray[..., :2] / _floor(_norm(ray[..., :2], keepdims=True))
        return xp.stack([self.cx + r * xy[..., 0], self.cy + r * xy[..., 1]], -1)

    def pixel2ray(self, pixel):
        """Unit rays and a validity mask (radius within the trusted range of ``bw``)."""
        xp = _xp(pixel)
        px, py = pixel[..., 0] - self.cx, pixel[..., 1] - self.cy
        r = (px ** 2 + py ** 2) ** 0.5
        theta = _poly(r, self.bw)
        s, c = xp.sin(theta), xp.cos(theta)
        return xp.stack([s * px / _floor(r), s * py / _floor(r), c], -1), r <= self.r_max

    def scaled(self, focal_scale: float = 1.0, shift=(0.0, 0.0), size_scale: float = 1.0) -> FTheta:
        """Same lens family: focal length x ``focal_scale``, principal point + ``shift`` px,
        image size x ``size_scale`` (pixel grid rescaled with it)."""
        s = focal_scale * size_scale
        powers = np.arange(len(self.bw))
        return FTheta(
            width=round(self.width * size_scale), height=round(self.height * size_scale),
            cx=(self.cx + 0.5) * size_scale - 0.5 + shift[0],
            cy=(self.cy + 0.5) * size_scale - 0.5 + shift[1],
            fw=tuple(np.asarray(self.fw) * s),
            bw=tuple(np.asarray(self.bw) / s ** powers),  # bw'(r) = bw(r / s)
            r_max=self.r_max * s)


@dataclasses.dataclass(frozen=True)
class Pinhole:
    """Rectilinear (distortion-free) camera: r = f tan(theta)."""

    width: int
    height: int
    f: float
    cx: float
    cy: float

    def ray2pixel(self, ray):
        xp = _xp(ray)
        z = xp.where(ray[..., 2] > 1e-6, ray[..., 2], float("nan"))
        return xp.stack([self.cx + self.f * ray[..., 0] / z, self.cy + self.f * ray[..., 1] / z], -1)

    def pixel2ray(self, pixel):
        xp = _xp(pixel)
        ones = pixel[..., 0] * 0 + 1
        ray = xp.stack([(pixel[..., 0] - self.cx) / self.f, (pixel[..., 1] - self.cy) / self.f, ones], -1)
        return ray / _norm(ray, keepdims=True), ones > 0

    @property
    def hfov_deg(self) -> float:
        return 2 * math.degrees(math.atan(max(self.cx, self.width - self.cx) / self.f))


def _pinhole_like(src: FTheta) -> Pinhole:
    return Pinhole(src.width, src.height, src.focal, src.cx, src.cy)


def camera_rotation(pitch_down: float = 0.0, yaw_left: float = 0.0, roll: float = 0.0) -> np.ndarray:
    """R (3x3) taking rays of the rotated camera C' into the recorded camera frame C (degrees).

    Pitch down tilts the optical axis toward the ground, yaw left turns it to the camera's left,
    roll turns the image about the optical axis. Camera frame: z forward, x right, y down."""
    a, b, g = (math.radians(v) for v in (pitch_down, yaw_left, roll))
    rx = np.array([[1, 0, 0], [0, math.cos(-a), -math.sin(-a)], [0, math.sin(-a), math.cos(-a)]])
    ry = np.array([[math.cos(-b), 0, math.sin(-b)], [0, 1, 0], [-math.sin(-b), 0, math.cos(-b)]])
    rz = np.array([[math.cos(g), -math.sin(g), 0], [math.sin(g), math.cos(g), 0], [0, 0, 1]])
    return ry @ rx @ rz


@dataclasses.dataclass(frozen=True)
class Variant:
    """One way to change what the cameras deliver, at the same scene and moment."""

    label: str
    description: str
    kind: str = "intrinsics"  # "control", "intrinsics", "extrinsics" or "layout"
    cameras: tuple | None = None  # camera ids affected; None = all six
    lens: object = None  # recorded FTheta -> target lens (FTheta or Pinhole)
    rotation: tuple | None = None  # (pitch_down, yaw_left, roll) degrees, each camera about its own centre
    blank: bool = False  # the affected cameras deliver black frames
    swap: tuple | None = None  # (a, b): slots a and b receive each other's frames

    @property
    def warps(self) -> bool:
        return self.lens is not None or self.rotation is not None


def _same(s):
    return s


VARIANTS = {
    "raw": Variant("recorded", "the frames as recorded (no re-rendering)", "control"),
    "identity": Variant("identity warp", "re-rendered through the same lens model: the resampling control",
                        "control", lens=_same),
    "focal_0.80": Variant("focal x0.80", "zoom out: wider field of view; corners the lens never saw are black",
                          lens=lambda s: s.scaled(0.80)),
    "focal_0.90": Variant("focal x0.90", "zoom out a little", lens=lambda s: s.scaled(0.90)),
    "focal_1.10": Variant("focal x1.10", "zoom in a little", lens=lambda s: s.scaled(1.10)),
    "focal_1.25": Variant("focal x1.25", "zoom in: everything looks 25 % larger", lens=lambda s: s.scaled(1.25)),
    "front_focal_1.25": Variant("front cam x1.25", "zoom in on the front wide camera only", cameras=(1,),
                                lens=lambda s: s.scaled(1.25)),
    "tele_focal_1.25": Variant("tele cam x1.25", "zoom in on the front telephoto camera only", cameras=(6,),
                               lens=lambda s: s.scaled(1.25)),
    "front_tele_focal_1.25": Variant("front + tele x1.25", "zoom in on both forward cameras", cameras=(1, 6),
                                     lens=lambda s: s.scaled(1.25)),
    "sides_focal_1.25": Variant("side/rear cams x1.25", "zoom in on the four cross and rear cameras only",
                                cameras=(0, 2, 3, 5), lens=lambda s: s.scaled(1.25)),
    "pp_down_80": Variant("principal pt +80 px down", "image content shifted 80 px down (horizon lower)",
                          lens=lambda s: s.scaled(shift=(0.0, 80.0))),
    "pp_right_80": Variant("principal pt +80 px right", "image content shifted 80 px right",
                           lens=lambda s: s.scaled(shift=(80.0, 0.0))),
    "pinhole": Variant("pinhole lens", "rectilinear lens with the same centre focal length (no fisheye "
                       "distortion, narrower field of view)", lens=_pinhole_like),
    "half_res": Variant("half resolution", "same lens, 960x540 sensor (control: Edge downsamples anyway)",
                        "control", lens=lambda s: s.scaled(size_scale=0.5)),
    # extrinsics: every camera rotated about its own centre (exact: a rotation needs no depth)
    "pitch_down_2": Variant("pitch down 2 deg", "every camera tilted 2 deg toward the ground", "extrinsics",
                            rotation=(2.0, 0.0, 0.0)),
    "pitch_up_2": Variant("pitch up 2 deg", "every camera tilted 2 deg up", "extrinsics", rotation=(-2.0, 0.0, 0.0)),
    "pitch_down_5": Variant("pitch down 5 deg", "every camera tilted 5 deg toward the ground", "extrinsics",
                            rotation=(5.0, 0.0, 0.0)),
    "front_yaw_left_2": Variant("front cams yaw left 2 deg", "front wide and tele turned 2 deg left",
                                "extrinsics", cameras=(1, 6), rotation=(0.0, 2.0, 0.0)),
    "wide_yaw_left_2": Variant("front wide yaw left 2 deg", "only the front wide camera turned 2 deg left",
                               "extrinsics", cameras=(1,), rotation=(0.0, 2.0, 0.0)),
    "tele_yaw_left_2": Variant("tele yaw left 2 deg", "only the front telephoto camera turned 2 deg left",
                               "extrinsics", cameras=(6,), rotation=(0.0, 2.0, 0.0)),
    "roll_3": Variant("roll 3 deg", "every camera rolled 3 deg about its optical axis", "extrinsics",
                      rotation=(0.0, 0.0, 3.0)),
    # layout: which camera feeds which slot
    "front_black": Variant("front cam missing", "front wide camera delivers black frames", "layout",
                           cameras=(1,), blank=True),
    "rear_black": Variant("rear cams missing", "both rear cameras deliver black frames", "layout",
                          cameras=(3, 5), blank=True),
    "swap_cross_lr": Variant("cross L/R swapped", "the left and right cross cameras plugged into each "
                             "other's slots", "layout", swap=(0, 2)),
    "swap_front_tele": Variant("front/tele swapped", "the front wide (120 deg) and tele (30 deg) cameras "
                               "plugged into each other's slots", "layout", swap=(1, 6)),
}
INTRINSIC_SWEEP = ["raw", "identity", "focal_0.80", "focal_0.90", "focal_1.10", "focal_1.25", "front_focal_1.25",
                   "pp_down_80", "pp_right_80", "pinhole", "half_res"]
PLACEMENT_SWEEP = ["raw", "pitch_up_2", "pitch_down_2", "pitch_down_5", "front_yaw_left_2", "roll_3",
                   "front_black", "rear_black", "swap_cross_lr", "swap_front_tele"]


def label(name: str) -> str:
    return VARIANTS[name].label if name in VARIANTS else "recorded, 2nd seed"


class _Rotated:
    """ego -> camera transform of a camera rotated by R about its centre (R: rotated -> recorded)."""

    def __init__(self, ego_to_cam, rotation: np.ndarray):
        self.ego_to_cam, self.rotation = ego_to_cam, rotation

    def apply(self, xyz):
        return self.ego_to_cam.apply(xyz) @ self.rotation  # (R^T p^T)^T


@torch.no_grad()
def warp_grid(target, source: FTheta, device: str = "cuda",
              rotation: np.ndarray | None = None) -> tuple[torch.Tensor, float]:
    """grid_sample grid [1, H, W, 2] mapping target pixels to the source image, and the
    fraction of target pixels the source lens saw. Computed in float64 on ``device``.
    ``rotation`` (rotated camera -> recorded camera) turns the target camera about its centre."""
    v, u = torch.meshgrid(torch.arange(target.height, dtype=torch.float64, device=device),
                          torch.arange(target.width, dtype=torch.float64, device=device), indexing="ij")
    rays, valid = target.pixel2ray(torch.stack([u, v], -1))
    if rotation is not None:
        rays = rays @ torch.as_tensor(rotation, dtype=torch.float64, device=device).T
    theta = torch.arccos(rays[..., 2].clamp(-1, 1))
    src = source.ray2pixel(rays)
    valid = valid & (theta <= source.theta_max) & torch.isfinite(src).all(-1)
    # half a pixel of slack: the polynomials are fitted inverses, not exact ones
    valid &= (src[..., 0] >= -0.5) & (src[..., 0] <= source.width - 0.5)
    valid &= (src[..., 1] >= -0.5) & (src[..., 1] <= source.height - 0.5)
    sx = src[..., 0].clamp(0, source.width - 1)
    sy = src[..., 1].clamp(0, source.height - 1)
    gx = torch.where(valid, 2 * sx / (source.width - 1) - 1, -2.0)  # -2: outside -> black
    gy = torch.where(valid, 2 * sy / (source.height - 1) - 1, -2.0)
    return torch.stack([gx, gy], -1).float()[None], float(valid.double().mean())


class Rerenderer:
    """Re-render a sample's frames for one variant; warp grids cached per (clip, camera)."""

    def __init__(self, device: str = "cuda"):
        self.device = device
        self.cache: dict = {}

    @staticmethod
    def views(models: dict, ego_to_cam: dict, variant: str) -> dict:
        """Slot id -> (camera model, ego -> camera transform) of what that slot's frames now show,
        for drawing plans onto the re-rendered images."""
        v = VARIANTS[variant]
        out = {}
        for cid, model in models.items():
            touched = v.cameras is None or cid in v.cameras
            src_id = cid
            if v.swap and cid in v.swap:
                src_id = v.swap[1] if cid == v.swap[0] else v.swap[0]
            lens = FTheta.from_sdk(models[src_id])
            transform = ego_to_cam[src_id]
            if touched and v.lens is not None:
                lens = v.lens(lens)
            if touched and v.rotation is not None:
                transform = _Rotated(transform, camera_rotation(*v.rotation))
            out[cid] = (lens, transform)
        return out

    def _grid(self, clip_id, cid, variant, model):
        key = (clip_id, cid, variant)
        if any(k[0] != clip_id for k in self.cache):  # keep one clip's grids (each is 16.6 MB)
            self.cache.clear()
        if key not in self.cache:
            v = VARIANTS[variant]
            src = FTheta.from_sdk(model)
            target = v.lens(src) if v.lens is not None else src
            rotation = camera_rotation(*v.rotation) if v.rotation is not None else None
            self.cache[key] = warp_grid(target, src, self.device, rotation)
        return self.cache[key]

    @torch.no_grad()
    def apply(self, data: dict, clip_id: str, models: dict, variant: str) -> tuple[dict, dict]:
        """Return (sample with re-rendered ``image_frames``, camera id -> visible fraction)."""
        v = VARIANTS[variant]
        if not (v.warps or v.blank or v.swap):
            return data, {cid: 1.0 for cid in models}
        frames = data["image_frames"]  # [22, 1, 3, H, W] uint8 CPU, sorted by camera then time
        cam_ids = data["camera_indices"].tolist()
        slots = {cid: [i for i, c in enumerate(cam_ids) if c == cid] for cid in sorted(set(cam_ids))}
        out, coverage = None, {}
        for cid, index in slots.items():
            touched = v.cameras is None or cid in v.cameras
            source_index = index
            if v.swap and cid in v.swap:  # the other camera's frames, in this slot's time order
                source_index = slots[v.swap[1] if cid == v.swap[0] else v.swap[0]]
            src = frames[source_index, 0].to(self.device).float()
            if touched and v.blank:
                coverage[cid] = 0.0
                warped = torch.zeros_like(src)
            elif touched and variant == "half_res":  # a real half-res sensor integrates 2x2 pixels
                coverage[cid] = 1.0
                warped = F.interpolate(src, scale_factor=0.5, mode="area")
            elif touched and v.warps:
                grid, coverage[cid] = self._grid(clip_id, cid, variant, models[cid])
                warped = F.grid_sample(src, grid.expand(len(index), -1, -1, -1), mode="bilinear",
                                       padding_mode="zeros", align_corners=True)
            else:
                coverage[cid] = 1.0
                warped = src
            if out is None:
                out = torch.zeros((len(cam_ids), 1, 3, *warped.shape[-2:]), dtype=torch.uint8)
            if warped.shape[-2:] != out.shape[-2:]:  # untouched camera next to a resized one
                warped = F.interpolate(warped, size=out.shape[-2:], mode="area")
            out[index, 0] = warped.round().clamp(0, 255).to(torch.uint8).cpu()
        return {**data, "image_frames": out.contiguous()}, coverage


@functools.cache
def _calibration(clip_id: str):
    from _common import _cached, avdi

    def build():
        a = avdi()
        f = a.features
        intr = a.get_clip_feature(clip_id, f.CALIBRATION.CAMERA_INTRINSICS, maybe_stream=True)
        ext = a.get_clip_feature(clip_id, f.CALIBRATION.SENSOR_EXTRINSICS, maybe_stream=True)
        return ({cid: intr.camera_models[name] for cid, name in CAMERA_NAMES.items()},
                {cid: ext.sensor_poses[name].inv() for cid, name in CAMERA_NAMES.items()})

    return _cached(f"calib_{clip_id}.pt", build)


def calibration(clip_id: str) -> tuple[dict, dict]:
    """(camera id -> recorded SDK f-theta model, camera id -> ego-to-camera transform)."""
    return _calibration(clip_id)


def project(model, ego_to_cam, xyz: np.ndarray, min_depth: float = 0.5):
    """Ego-frame points [N, 3] -> pixels [N, 2] of ``model`` and a visibility mask."""
    pts = ego_to_cam.apply(np.asarray(xyz, dtype=np.float64))
    px = model.ray2pixel(pts)
    vis = (pts[:, 2] > min_depth) & np.isfinite(px).all(-1)
    vis &= (px[:, 0] > -model.width) & (px[:, 0] < 2 * model.width)
    vis &= (px[:, 1] > -model.height) & (px[:, 1] < 2 * model.height)
    return px, vis

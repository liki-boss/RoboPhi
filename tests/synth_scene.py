"""A synthetic first-person video with a known camera path, for testing SLAM.

The scene is a textured floor and a textured wall; the camera walks forward, sways from side to
side and turns its head. Every frame is ray-traced against the two planes, so the true pose of
every frame is known exactly.
"""
from __future__ import annotations

import cv2
import numpy as np

W, H, FPS = 640, 360, 30.0
K = np.array([[480.0, 0, W / 2], [0, 480.0, H / 2], [0, 0, 1]])
FLOOR_Y, WALL_Z, TEX_PX = 1.2, 7.0, 90  # y points down; texture pixels per scene unit


def _rot(yaw: float, pitch: float) -> np.ndarray:
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return Ry @ Rx


MOTION = {"style": "walk"}  # "walk": moves forward and sways; "seated": mostly turns the head, as at a workstation


def camera_at(t: float, duration: float) -> tuple[np.ndarray, np.ndarray]:
    """Camera-to-world rotation and camera centre at time t."""
    a = 2 * np.pi * t / duration
    if MOTION["style"] == "seated":
        C = np.array([0.06 * np.sin(a), 0.03 * np.sin(2 * a), 0.05 * np.sin(1.5 * a)])
        R = _rot(np.radians(28) * np.sin(a), np.radians(-20) + np.radians(10) * np.sin(2 * a))
        return R, C
    C = np.array([0.7 * np.sin(a), 0.08 * np.sin(2 * a), 2.0 * t / duration])
    R = _rot(np.radians(14) * np.sin(a), np.radians(-12) + np.radians(3) * np.sin(2 * a))
    return R, C


def _texture(seed: int, size: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    blocks = rng.integers(25, 230, size=(size // 12, size // 12, 3), dtype=np.uint8)
    tex = cv2.resize(blocks, (size, size), interpolation=cv2.INTER_NEAREST)
    return cv2.GaussianBlur(tex, (3, 3), 0)


def render(R: np.ndarray, C: np.ndarray, floor: np.ndarray, wall: np.ndarray) -> np.ndarray:
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1) @ R.T
    with np.errstate(divide="ignore", invalid="ignore"):
        lf = np.where(d[..., 1] > 1e-6, (FLOOR_Y - C[1]) / d[..., 1], np.inf)
        lw = np.where(d[..., 2] > 1e-6, (WALL_Z - C[2]) / d[..., 2], np.inf)
    use_floor = lf < lw
    lam = np.where(use_floor, lf, lw)
    P = C + d * lam[..., None]
    half = floor.shape[0] / 2
    fx, fy = (P[..., 0] * TEX_PX + half), (P[..., 2] * TEX_PX + half)
    wx, wy = (P[..., 0] * TEX_PX + half), (P[..., 1] * TEX_PX + half)
    img_f = cv2.remap(floor, fx.astype(np.float32), fy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    img_w = cv2.remap(wall, wx.astype(np.float32), wy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return np.where(use_floor[..., None], img_f, img_w)


def write_video(path, duration: float = 12.0, dark: tuple[float, float] | None = None) -> None:
    floor, wall = _texture(1, 2400), _texture(2, 2400)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(int(duration * FPS)):
        t = i / FPS
        frame = render(*camera_at(t, duration), floor, wall)
        if dark and dark[0] <= t < dark[1]:
            frame = (frame * 0.02).astype(np.uint8)
        vw.write(frame)
    vw.release()


def write_intrinsics(folder) -> None:
    import json
    (folder / "camera_intrinsics.json").write_text(json.dumps({
        "image_width": W, "image_height": H, "focal_length": {"fx": K[0, 0], "fy": K[1, 1]},
        "principal_point": {"cx": K[0, 2], "cy": K[1, 2]}}), encoding="utf-8")

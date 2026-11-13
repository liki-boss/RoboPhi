"""Synthetic fixtures: a scripted hand, a textured video, and a scripted VLM.

No real footage or network is used by the test suite. The scripted scenario is two
pick-and-place cycles by the right hand with a dark stretch of video between them.
"""
from __future__ import annotations

import re

import cv2
import numpy as np
import pytest

ASPECT = 640 / 360
FPS = 30.0
DURATION = 12.0
DARK = (6.5, 8.0)
# (enter, grasp, release, exit) per cycle
CYCLES = [(1.0, 3.0, 5.0, 6.0), (8.5, 9.5, 10.5, 11.5)]


def _lerp(t, t0, t1, a, b):
    w = float(np.clip((t - t0) / max(t1 - t0, 1e-9), 0, 1))
    return np.asarray(a, float) + w * (np.asarray(b, float) - np.asarray(a, float))


def hand_shape(center, size, aperture):
    """21 keypoints (image-normalised) with a given palm centre, hand size and aperture."""
    c = np.asarray(center, float)
    kp = np.zeros((21, 2))
    kp[0] = c + size * np.array([0.0, 0.6])
    mcp = {5: (-0.3, -0.15), 9: (0.0, -0.4), 13: (0.1, -0.05), 17: (0.2, 0.0)}
    for j, off in mcp.items():
        kp[j] = c + size * np.array(off)
    for k, (tip, ang) in enumerate(zip([4, 8, 12, 16, 20], np.deg2rad([150, 115, 90, 65, 35]))):
        kp[tip] = c + aperture * size * np.array([np.cos(ang), -np.sin(ang)])
        base = kp[[1, 5, 9, 13, 17][k]] if k else kp[0]
        chain = [[1, 2, 3], [6, 7], [10, 11], [14, 15], [18, 19]][k]
        for m, j in enumerate(chain):
            kp[j] = base + (m + 1) / (len(chain) + 1) * (kp[tip] - base)
    kp[:, 0] /= ASPECT  # height-normalised -> image-normalised
    return kp


def right_hand_at(t):
    """Scripted right hand: returns keypoints or None when out of view."""
    for enter, grasp, release, exit_ in CYCLES:
        if enter <= t < exit_:
            start, obj, dest = (1.5, 0.95), (0.6, 0.6), (1.2, 0.5)
            if t < grasp - 0.2:
                c = _lerp(t, enter, grasp - 0.2, start, obj)
            elif t < grasp + 0.2:
                c = np.array(obj)
            elif t < release - 0.2:
                c = _lerp(t, grasp + 0.2, release - 0.2, obj, dest)
            elif t < release + 0.2:
                c = np.array(dest)
            else:
                c = _lerp(t, release + 0.2, exit_, dest, start)
            ap = float(_lerp(t, grasp - 0.1, grasp + 0.1, 1.8, 0.8)) if t < (grasp + release) / 2 else \
                float(_lerp(t, release - 0.1, release + 0.1, 0.8, 1.8))
            return hand_shape(c, 0.12, ap)
    return None


class ScriptedHands:
    name = "scripted"

    def process(self, t_s, frame_bgr):
        kp = right_hand_at(t_s)
        return [] if kp is None else [{"side": "right", "conf": 0.95, "kp": kp, "kp3d": None}]

    def close(self):
        pass


@pytest.fixture(scope="session")
def video(tmp_path_factory):
    """12 s textured clip with sensor noise and a dark stretch."""
    path = tmp_path_factory.mktemp("video") / "clip_a.mp4"
    rng = np.random.default_rng(0)
    blocks = rng.integers(40, 220, size=(45, 80, 3), dtype=np.uint8)
    bg = cv2.resize(blocks, (640, 360), interpolation=cv2.INTER_NEAREST)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (640, 360))
    assert vw.isOpened()
    for i in range(int(DURATION * FPS)):
        t = i / FPS
        frame = np.clip(bg.astype(np.int16) + rng.integers(-12, 13, size=bg.shape), 0, 255).astype(np.uint8)
        if DARK[0] <= t < DARK[1]:
            frame = (frame * 0.03).astype(np.uint8)
        vw.write(frame)
    vw.release()
    return path


def scripted_vlm(prompt: str, schema):
    """A well-behaved model: one step per grasp->release pair, labelled consistently."""
    name = schema.__name__
    if name == "SceneOut":
        return {"environment": "test bench", "venue": "table", "task": "move blocks to the tray",
                "description": "A hand moves blocks.", "objects": ["block", "tray"], "pii_flags": []}
    if name == "RelabelOut":
        return {"is_manipulation": True, "instruction": "move the block to the tray", "verb": "move",
                "object": "block", "tool": "", "target": "tray", "state_change": "block is on the tray",
                "left_verb": "absent", "left_object": "", "right_verb": "move", "right_object": "block",
                "confidence": 0.9}
    grasps = re.findall(r"(B\d+) = [\d.]+s right hand closes", prompt)
    releases = re.findall(r"(B\d+) = [\d.]+s right hand opens", prompt)
    return {"segments": [
        {"start": g, "end": r, "instruction": "move the block to the tray", "verb": "move", "object": "block",
         "tool": "", "target": "tray", "state_change": "block is on the tray", "left_verb": "absent",
         "left_object": "", "right_verb": "move", "right_object": "block", "confidence": 0.9}
        for g, r in zip(grasps, releases)]}

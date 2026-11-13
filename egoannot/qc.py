"""L0 quality gate and L1 ego-motion. Pure CV, no model, no cost.

Runs before anything paid: footage flagged here never reaches a VLM.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import QCConfig
from .schema import EgoMotion, UnusableSpan

IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


class FrameStats:
    """Accumulates per-frame quality stats and frame-to-frame camera motion."""

    def __init__(self) -> None:
        self.t: list[float] = []
        self.mean: list[float] = []
        self.std: list[float] = []
        self.sharp: list[float] = []
        self.diff: list[float] = []
        self.A: list[np.ndarray] = []
        self.valid: list[bool] = []
        self._prev: np.ndarray | None = None

    def add(self, t: float, frame_bgr: np.ndarray) -> None:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (320, max(2, int(320 * gray.shape[0] / gray.shape[1]))), interpolation=cv2.INTER_AREA)
        self.t.append(t)
        self.mean.append(float(small.mean()))
        self.std.append(float(small.std()))
        self.sharp.append(float(cv2.Laplacian(small, cv2.CV_64F).var()))
        if self._prev is None:
            self.diff.append(255.0)
            self.A.append(IDENTITY.copy())
            self.valid.append(False)
        else:
            self.diff.append(float(cv2.absdiff(small, self._prev).mean()))
            A, ok = _camera_transform(self._prev, small)
            self.A.append(A)
            self.valid.append(ok)
        self._prev = small

    def egomotion(self) -> EgoMotion:
        t = np.asarray(self.t)
        A = np.stack(self.A) if self.A else np.zeros((0, 2, 3))
        dt = np.diff(t, prepend=t[0] - 1.0) if len(t) else np.zeros(0)
        dt[dt <= 0] = 1.0
        # displacement of the image centre under the camera transform, in image heights / s
        c = np.array([0.5 * 16 / 9, 0.5, 1.0])
        disp = np.linalg.norm(A @ c - c[:2], axis=1) if len(t) else np.zeros(0)
        return EgoMotion(t=t, A=A, speed=disp / dt, valid=np.asarray(self.valid, dtype=bool))


def _camera_transform(prev: np.ndarray, cur: np.ndarray) -> tuple[np.ndarray, bool]:
    """Similarity transform of the static background between two frames.

    Sparse Lucas-Kanade on a corner set + RANSAC, so moving hands are rejected as outliers.
    Returned in height-normalised coordinates (x in [0, W/H], y in [0, 1]).
    """
    h = prev.shape[0]
    pts = cv2.goodFeaturesToTrack(prev, maxCorners=160, qualityLevel=0.01, minDistance=8)
    if pts is None or len(pts) < 12:
        return IDENTITY.copy(), False
    nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None, winSize=(21, 21), maxLevel=3)
    good = status.ravel() == 1
    if good.sum() < 12:
        return IDENTITY.copy(), False
    M, inliers = cv2.estimateAffinePartial2D(pts[good], nxt[good], method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if M is None or inliers is None or inliers.sum() < 8:
        return IDENTITY.copy(), False
    M = M.astype(float)
    M[:, 2] /= h  # translation into image-height units; rotation/scale part is unit-free
    return M, True


def _spans(mask: np.ndarray, t: np.ndarray, min_s: float, dt: float) -> list[tuple[float, float]]:
    out = []
    i, n = 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            start, end = float(t[i]), float(t[j] + dt)
            if end - start >= min_s:
                out.append((start, end))
            i = j + 1
        else:
            i += 1
    return out


def unusable_spans(stats: FrameStats, cfg: QCConfig, any_hand: np.ndarray | None = None) -> list[UnusableSpan]:
    t = np.asarray(stats.t)
    if len(t) == 0:
        return []
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.1
    mean, std = np.asarray(stats.mean), np.asarray(stats.std)
    sharp, diff = np.asarray(stats.sharp), np.asarray(stats.diff)

    dark = mean < cfg.dark_mean
    blocked = (~dark) & (std < cfg.blocked_std)
    frozen = (~dark) & (~blocked) & (diff < cfg.frozen_diff)
    blur = (~dark) & (~blocked) & (~frozen) & (sharp < cfg.blur_laplacian)

    spans: list[UnusableSpan] = []
    for reason, mask in (("dark", dark), ("blocked", blocked), ("frozen", frozen), ("blur", blur)):
        for s, e in _spans(mask, t, cfg.min_span_s, dt):
            spans.append(UnusableSpan(start_s=s, end_s=e, reason=reason))

    if any_hand is not None and len(any_hand) == len(t):
        # camera put down: no hands and an essentially static (but not frozen) view for a long time
        ego = stats.egomotion()
        covered = dark | blocked | frozen
        still = (~any_hand) & (ego.speed < 0.01) & (~covered)
        for s, e in _spans(still, t, cfg.not_worn_s, dt):
            spans.append(UnusableSpan(start_s=s, end_s=e, reason="not_worn"))

    spans.sort(key=lambda s: s.start_s)
    return spans


def unusable_mask(t: np.ndarray, spans: list[UnusableSpan]) -> np.ndarray:
    m = np.zeros(len(t), dtype=bool)
    for s in spans:
        m |= (t >= s.start_s) & (t < s.end_s)
    return m

"""L3 interaction events from hand kinematics. Deterministic, no model, no cost.

The idea the rest of the pipeline rests on: a manipulation step starts and ends where a
hand closes, opens, enters, leaves, starts moving or comes to rest. Those instants are
cheap to measure precisely at 10+ fps and are exactly what a VLM is worst at timing.
So we measure them here and later ask the VLM only to *choose among them*.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import EventsConfig, SegmentConfig
from .hands import _runs
from .schema import SIDES, BoundaryCandidate, EgoMotion, HandTracks

PALM = [0, 5, 9, 13, 17]
TIPS = [4, 8, 12, 16, 20]
KIND_PRIORITY = {"grasp": 3, "release": 3, "hand_enter": 2, "hand_exit": 2, "motion_start": 1, "motion_stop": 1}
CLOSING_KINDS = ("release", "hand_exit", "motion_stop")


@dataclass
class HandSignals:
    palm: np.ndarray       # (N,2) height-normalised
    aperture: np.ndarray   # (N,) fingertip spread / hand size; ~0.7 fist, ~1.8 open
    speed: np.ndarray      # (N,) image heights / s, camera motion removed


@dataclass
class Chunk:
    start_s: float
    end_s: float
    candidates: list[BoundaryCandidate] = field(default_factory=list)
    hard_start: bool = False  # True if this edge was cut for length with no kinematic event to cut at


def _smooth(x: np.ndarray, win: int) -> np.ndarray:
    """NaN-aware moving average."""
    if win <= 1 or len(x) == 0:
        return x.copy()
    k = np.ones(win)
    ok = ~np.isnan(x)
    num = np.convolve(np.where(ok, x, 0.0), k, mode="same")
    den = np.convolve(ok.astype(float), k, mode="same")
    out = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
    out[~ok] = np.nan
    return out


def hand_signals(tracks: HandTracks, ego: EgoMotion | None, aspect: float, cfg: EventsConfig) -> dict[str, HandSignals]:
    t = tracks.t
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.1
    win = max(1, int(round(cfg.smooth_s / dt))) | 1  # odd, so smoothing does not shift events in time
    out: dict[str, HandSignals] = {}
    for s in SIDES:
        P = tracks.kp[s] * np.array([aspect, 1.0])
        palm = P[:, PALM].mean(axis=1)
        size = np.linalg.norm(P[:, 9] - P[:, 0], axis=1)
        size = np.maximum(_smooth(size, max(3, win * 2 + 1)), 1e-3)
        aperture = np.linalg.norm(P[:, TIPS] - palm[:, None, :], axis=2).mean(axis=1) / size

        speed = np.full(len(t), np.nan)
        for i in range(1, len(t)):
            if np.isnan(palm[i, 0]) or np.isnan(palm[i - 1, 0]):
                continue
            prev = palm[i - 1]
            if ego is not None and i < len(ego.A) and ego.valid[i]:
                prev = ego.A[i] @ np.array([prev[0], prev[1], 1.0])  # where a static point would be now
            speed[i] = np.linalg.norm(palm[i] - prev) / max(t[i] - t[i - 1], 1e-6)
        vis = ~np.isnan(palm[:, 0])
        speed[vis & np.isnan(speed)] = 0.0
        out[s] = HandSignals(palm=palm, aperture=_smooth(aperture, win), speed=_smooth(speed, win))
    return out


def detect_events(tracks: HandTracks, signals: dict[str, HandSignals], cfg: EventsConfig) -> list[BoundaryCandidate]:
    """All kinematic events for both hands, unsuppressed and unnumbered."""
    t = tracks.t
    n = len(t)
    if n < 3:
        return []
    dt = float(np.median(np.diff(t)))
    w = max(1, int(round(cfg.aperture_window_s / dt)))
    events: list[BoundaryCandidate] = []

    for s in SIDES:
        sig, vis = signals[s], tracks.visible(s)

        for a, b in _runs(vis):
            if a > 0:
                events.append(BoundaryCandidate(id="", t_s=float(t[a]), kind="hand_enter", hand=s, strength=1.0))
            if b < n:
                events.append(BoundaryCandidate(id="", t_s=float(t[b - 1] + dt), kind="hand_exit", hand=s, strength=1.0))

        ap = sig.aperture
        da = np.full(n, np.nan)
        da[w:n - w] = ap[2 * w:] - ap[:n - 2 * w]
        for i in range(1, n - 1):
            v = da[i]
            if np.isnan(v) or abs(v) < cfg.aperture_delta:
                continue
            left = da[i - 1] if not np.isnan(da[i - 1]) else 0.0
            right = da[i + 1] if not np.isnan(da[i + 1]) else 0.0
            if v < 0 and v <= left and v < right:
                events.append(BoundaryCandidate(id="", t_s=float(t[i]), kind="grasp", hand=s, strength=float(-v)))
            elif v > 0 and v >= left and v > right:
                events.append(BoundaryCandidate(id="", t_s=float(t[i]), kind="release", hand=s, strength=float(v)))

        sp = np.where(np.isnan(sig.speed), 0.0, sig.speed)
        moving = np.zeros(n, dtype=bool)
        state = False
        for i in range(n):
            if not state and sp[i] > cfg.move_speed:
                state = True
            elif state and sp[i] < cfg.still_speed:
                state = False
            moving[i] = state and vis[i]
        for a, b in _runs(moving):
            if (b - a) * dt < cfg.min_bout_s:
                continue
            peak = float(sp[a:b].max())
            events.append(BoundaryCandidate(id="", t_s=float(t[a]), kind="motion_start", hand=s, strength=peak))
            events.append(BoundaryCandidate(id="", t_s=float(t[min(b, n - 1)]), kind="motion_stop", hand=s, strength=peak))

    events.sort(key=lambda e: e.t_s)
    return events


def suppress(events: list[BoundaryCandidate], nms_s: float) -> list[BoundaryCandidate]:
    """Collapse events closer than nms_s into one boundary candidate; number them in time order."""
    ranked = sorted(events, key=lambda e: (-KIND_PRIORITY[e.kind], -e.strength))
    kept: list[BoundaryCandidate] = []
    for e in ranked:
        if all(abs(e.t_s - k.t_s) >= nms_s for k in kept):
            kept.append(e)
    kept.sort(key=lambda e: e.t_s)
    return [e.model_copy(update={"id": f"B{i + 1}"}) for i, e in enumerate(kept)]


def activity_chunks(tracks: HandTracks, unusable: np.ndarray, candidates: list[BoundaryCandidate],
                    cfg: SegmentConfig) -> list[Chunk]:
    """Split the clip into stretches worth annotating.

    Cuts fall at idle gaps (no hands in view) and unusable footage. A stretch longer than
    one VLM call can hold is cut at a kinematic rest point, never at an arbitrary time,
    because models tend to end a segment wherever their input happens to end.
    """
    t = tracks.t
    if len(t) == 0:
        return []
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.1
    active = ~unusable
    if cfg.require_hands:  # switch off when hand tracks are too sparse to say where activity is
        active &= tracks.visible("left") | tracks.visible("right")
    bridge = int(round(cfg.idle_gap_s / dt))
    for a, b in _runs(~active):
        if a > 0 and b < len(t) and (b - a) < bridge and not unusable[a:b].any():
            active[a:b] = True

    chunks: list[Chunk] = []
    for a, b in _runs(active):
        start, end = float(t[a]), float(t[b - 1] + dt)
        if end - start < cfg.min_segment_s:
            continue
        hard = False
        while end - start > cfg.max_chunk_s:
            lo, hi = start + 0.5 * cfg.max_chunk_s, start + cfg.max_chunk_s
            rest = [c for c in candidates if lo <= c.t_s <= hi and c.kind in CLOSING_KINDS]
            anyc = [c for c in candidates if lo <= c.t_s <= hi]
            cut = rest[-1].t_s if rest else (anyc[-1].t_s if anyc else hi)
            chunks.append(Chunk(start, cut, hard_start=hard))
            hard = not (rest or anyc)
            start = cut
        chunks.append(Chunk(start, end, hard_start=hard))
    eps = 1e-6
    for ch in chunks:
        ch.candidates = [c for c in candidates if ch.start_s + eps < c.t_s < ch.end_s - eps]
    return chunks


def fallback_boundaries(chunk: Chunk, min_segment_s: float) -> list[float]:
    """Model-free segmentation of a chunk: cut wherever a hand lets go or leaves."""
    cuts = [chunk.start_s]
    for c in chunk.candidates:
        if c.kind in ("release", "hand_exit") and c.t_s - cuts[-1] >= min_segment_s:
            cuts.append(c.t_s)
    if chunk.end_s - cuts[-1] < min_segment_s and len(cuts) > 1:
        cuts.pop()
    cuts.append(chunk.end_s)
    return cuts

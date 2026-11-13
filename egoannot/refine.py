"""Frame snap: move each measured step boundary to the exact video frame.

The first pass measures hands at the analysis rate (10 frames a second), so a boundary can
sit up to a few frames away from where the hand really closed or opened. Here the frames
around every boundary a step actually uses are tracked again at the video's own frame rate,
the same event detector is run on that dense track, and the boundary moves to the matching
event. A boundary whose event does not reappear at the dense rate is kept where it was and
marked, so the label check can lower its confidence.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable

import numpy as np

from .config import Config
from .events import detect_events, hand_signals
from .hands import HandBackend, build_tracks
from .qc import FrameStats
from .schema import BoundaryCandidate, ClipMeta, Segment
from .video import iter_frames_at

MATCH_TOL_S = 0.002  # a segment time equals a candidate time when they agree to the stored precision


def _candidate_at(t_s: float, candidates: list[BoundaryCandidate]) -> BoundaryCandidate | None:
    near = min(candidates, key=lambda c: abs(c.t_s - t_s), default=None)
    return near if near is not None and abs(near.t_s - t_s) <= MATCH_TOL_S else None


def _merge(windows: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for a, b in sorted(windows):
        if out and a <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _cache_key(meta: ClipMeta, cfg: Config) -> str:
    src = Path(meta.path)
    blob = json.dumps([cfg.hands.model_dump(), cfg.events.model_dump(), cfg.refine.model_dump(), cfg.analysis_width,
                       meta.n_frames, src.stat().st_size, int(src.stat().st_mtime)], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def refine_times(meta: ClipMeta, wanted: list[BoundaryCandidate], cfg: Config,
                 make_backend: Callable[[], HandBackend], cache_path: Path | None = None,
                 close_backend: bool = True) -> dict[str, float | None]:
    """Dense re-measurement of each wanted candidate. Returns id -> refined time, or None if the
    event did not reappear within refine.max_shift_s of where the first pass put it.

    `make_backend` is only called when something is not in the cache, and must return a tracker
    that has not been fed later timestamps (video-mode trackers need time to move forward)."""
    r = cfg.refine
    key = _cache_key(meta, cfg)
    cache: dict[str, float | None] = {}
    if cache_path is not None and cache_path.exists():
        stored = json.loads(cache_path.read_text(encoding="utf-8"))
        if stored.get("key") == key:
            cache = stored.get("times", {})
    name = lambda c: f"{c.kind}|{c.hand}|{c.t_s:.3f}"  # noqa: E731
    out = {c.id: cache[name(c)] for c in wanted if name(c) in cache}
    todo = [c for c in wanted if name(c) not in cache]
    if not todo:
        return out

    half = int(round(r.window_s * meta.fps))
    spans = _merge([(max(0, int(round(c.t_s * meta.fps)) - half), min(meta.n_frames - 1, int(round(c.t_s * meta.fps)) + half))
                    for c in todo])
    indices = [i for a, b in spans for i in range(a, b + 1)]
    frames = iter_frames_at(meta, indices, cfg.analysis_width)
    aspect = meta.width / meta.height
    backend = make_backend()
    measured = []
    try:
        for a, b in spans:
            stats, per_frame = FrameStats(), []
            for idx, frame in frames:
                t = idx / meta.fps
                stats.add(t, frame)
                per_frame.append(backend.process(t, frame))
                if idx >= b:
                    break
            measured.append((a, b, stats, per_frame))
    finally:
        if close_backend:
            backend.close()
    for a, b, stats, per_frame in measured:
        if len(stats.t) < 3:
            continue
        tracks = build_tracks(np.asarray(stats.t), per_frame, cfg.hands, aspect)
        events = detect_events(tracks, hand_signals(tracks, stats.egomotion(), aspect, cfg.events), cfg.events)
        lo, hi = a / meta.fps, b / meta.fps
        for c in todo:
            if not (lo <= c.t_s <= hi):
                continue
            same = [e for e in events if e.kind == c.kind and e.hand == c.hand and abs(e.t_s - c.t_s) <= r.max_shift_s]
            best = min(same, key=lambda e: abs(e.t_s - c.t_s), default=None)
            # report on the video's own frame grid
            cache[name(c)] = round(round(best.t_s * meta.fps) / meta.fps, 4) if best is not None else None
            out[c.id] = cache[name(c)]
    for c in todo:
        out.setdefault(c.id, None)
        cache.setdefault(name(c), None)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({"key": key, "times": cache}), encoding="utf-8")
    return out


def snap_segments(meta: ClipMeta, segments: list[Segment], candidates: list[BoundaryCandidate], cfg: Config,
                  make_backend: Callable[[], HandBackend], cache_path: Path | None = None,
                  close_backend: bool = True) -> dict[str, int]:
    """Snap every measured boundary the segments use, in place. Returns counts for the run stats."""
    used: dict[str, BoundaryCandidate] = {}
    for seg in segments:
        for t in (seg.start_s, seg.end_s):
            c = _candidate_at(t, candidates)
            if c is not None:
                used[c.id] = c
    if meta.analysis_fps >= meta.fps - 0.5:
        # the main pass already measured every frame: its events are frame-exact as they stand
        refined = {cid: round(round(c.t_s * meta.fps) / meta.fps, 4) for cid, c in used.items()}
    else:
        # Note: this re-measurement starts the tracker cold on short windows, and a cold tracker can
        # miss a hand that continuous tracking was following. Prefer analysis at the video's own rate.
        refined = refine_times(meta, list(used.values()), cfg, make_backend, cache_path, close_backend) if used else {}

    counts = {"boundaries": 0, "snapped": 0, "kept": 0}
    shifts: list[float] = []
    for seg in segments:
        new = {}
        for side, t in (("start", seg.start_s), ("end", seg.end_s)):
            c = _candidate_at(t, candidates)
            if c is None:
                new[side] = (t, "")
            elif refined.get(c.id) is None:
                new[side] = (t, "kept")
            else:
                new[side] = (refined[c.id], "frame")
        (start, s_snap), (end, e_snap) = new["start"], new["end"]
        if end - start < cfg.segment.min_segment_s:  # snapping must never produce an invalid step
            start, end = seg.start_s, seg.end_s
            s_snap = "kept" if s_snap == "frame" else s_snap
            e_snap = "kept" if e_snap == "frame" else e_snap
        for snap, old, t in ((s_snap, seg.start_s, start), (e_snap, seg.end_s, end)):
            if snap:
                counts["boundaries"] += 1
                counts["snapped" if snap == "frame" else "kept"] += 1
            if snap == "frame":
                shifts.append(abs(t - old))
        seg.start_s, seg.end_s, seg.start_snap, seg.end_snap = round(start, 4), round(end, 4), s_snap, e_snap
    for seg in segments:
        seg.start_frame, seg.end_frame = int(round(seg.start_s * meta.fps)), int(round(seg.end_s * meta.fps))
    counts["median_shift_frames"] = round(float(np.median(shifts)) * meta.fps, 1) if shifts else 0.0
    return counts

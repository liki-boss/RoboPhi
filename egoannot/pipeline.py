"""Orchestration: one clip in, one EpisodeAnnotation out.

Stage order is cost order. Each stage narrows what the next, more expensive one sees:
  decode once -> quality gate + camera motion + hand tracking (cached to disk)
  -> kinematic events -> activity chunks -> VLM segment+label (bulk model, cached)
  -> verify -> strong-model second opinion only where a check disagreed -> verify again
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import annotate
from .config import Config
from .events import activity_chunks, detect_events, hand_signals, suppress
from .hands import HandBackend, build_tracks, make_backend
from .qc import FrameStats, unusable_mask, unusable_spans
from .progress import Progress, report
from .refine import snap_segments
from .schema import SIDES, ClipMeta, EpisodeAnnotation, HandTracks
from .verify import evidence_text, verify_segment
from .privacy import find_faces, register
from .video import frame_times, iter_frames, probe, trim_to_decoded
from .vlm import VLMClient, VLMRunner, make_client


def _perception_key(meta: ClipMeta, cfg: Config) -> str:
    """Identity of the measurement itself: which tracker ran on which frames of which file. Settings
    that only change how detections are joined into tracks are left out, so they can be changed
    without tracking the video again."""
    h, src = cfg.hands, Path(meta.path)
    blob = json.dumps([h.backend, h.model_path, h.views, h.merge_dist, h.min_confidence, h.swap_handedness,
                       h.precomputed_path, meta.analysis_fps, cfg.analysis_width, meta.n_frames,
                       src.stat().st_size, int(src.stat().st_mtime)])
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _pack_detections(per_frame: list[list[dict]]) -> dict[str, np.ndarray]:
    flat = [(i, d) for i, dets in enumerate(per_frame) for d in dets]
    return {
        "det_frame": np.array([i for i, _ in flat], dtype=np.int32),
        "det_side": np.array([d["side"] == "right" for _, d in flat], dtype=bool),
        "det_conf": np.array([d["conf"] for _, d in flat], dtype=np.float32),
        "det_kp": np.array([d["kp"] for _, d in flat], dtype=np.float32).reshape(-1, 21, 2),
        "det_kp3d": np.array([d["kp3d"] if d.get("kp3d") is not None else np.full((21, 3), np.nan) for _, d in flat],
                             dtype=np.float32).reshape(-1, 21, 3),
    }


def _unpack_detections(z, n: int) -> list[list[dict]]:
    per_frame: list[list[dict]] = [[] for _ in range(n)]
    for k, i in enumerate(z["det_frame"]):
        k3 = z["det_kp3d"][k].astype(float)
        per_frame[int(i)].append({"side": "right" if z["det_side"][k] else "left", "conf": float(z["det_conf"][k]),
                                  "kp": z["det_kp"][k].astype(float), "kp3d": None if np.isnan(k3).all() else k3})
    return per_frame


def _save_perception(cache: Path, key: str, backend: str, stats: FrameStats, tracks: HandTracks,
                     dets: dict[str, np.ndarray], track_key: str) -> None:
    arrays = dict(key=key, backend=backend, track_key=track_key, t=np.asarray(stats.t), mean=stats.mean, std=stats.std,
                  sharp=stats.sharp, diff=stats.diff, A=np.stack(stats.A) if stats.A else np.zeros((0, 2, 3)),
                  valid=stats.valid, **dets)
    for s in SIDES:
        arrays[f"kp_{s}"], arrays[f"conf_{s}"], arrays[f"interp_{s}"] = tracks.kp[s], tracks.conf[s], tracks.interp[s]
        if tracks.kp3d[s] is not None:
            arrays[f"kp3d_{s}"] = tracks.kp3d[s]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **arrays)


def load_perception(cache: str | Path) -> tuple[HandTracks, FrameStats, str, str]:
    """Read a clip's cached measurements: (hand tracks, frame stats, backend name, cache key)."""
    z = np.load(cache, allow_pickle=False)
    stats = FrameStats()
    stats.t, stats.mean, stats.std = z["t"].tolist(), z["mean"].tolist(), z["std"].tolist()
    stats.sharp, stats.diff = z["sharp"].tolist(), z["diff"].tolist()
    stats.A, stats.valid = list(z["A"]), z["valid"].tolist()
    tracks = HandTracks.empty(z["t"])
    for s in SIDES:
        tracks.kp[s], tracks.conf[s], tracks.interp[s] = z[f"kp_{s}"], z[f"conf_{s}"], z[f"interp_{s}"]
        tracks.kp3d[s] = z[f"kp3d_{s}"] if f"kp3d_{s}" in z else None
    return tracks, stats, str(z["backend"]), str(z["key"])


def perceive(meta: ClipMeta, cfg: Config, clip_dir: Path,
             backend: HandBackend | None = None, progress: Progress = None) -> tuple[HandTracks, FrameStats, str]:
    """Single decode pass: frame quality stats, camera motion and hand tracks. Cached per clip."""
    cache = clip_dir / "perception.npz"
    key = _perception_key(meta, cfg)
    aspect = meta.width / meta.height
    track_key = hashlib.sha256(json.dumps(cfg.hands.model_dump(), sort_keys=True).encode()).hexdigest()[:16]
    if cache.exists() and backend is None:
        tracks, stats, name, stored = load_perception(cache)
        if stored == key:
            z = np.load(cache, allow_pickle=False)
            if "det_frame" in z and str(z["track_key"]) != track_key:
                # same measurements, different joining settings: rebuild the tracks, no tracking needed
                tracks = build_tracks(np.asarray(stats.t), _unpack_detections(z, len(stats.t)), cfg.hands, aspect)
                _save_perception(cache, key, name, stats, tracks, {k: z[k] for k in z.files if k.startswith("det_")}, track_key)
            return tracks, stats, name

    own = backend is None
    backend = backend or make_backend(cfg.hands, meta)
    stats, per_frame, pts = FrameStats(), [], []
    expected = max(1, int(meta.n_frames * meta.analysis_fps / meta.fps))
    try:
        for t, frame in iter_frames(meta, cfg.analysis_width, pts):
            stats.add(t, frame)
            per_frame.append(backend.process(t, frame))
            report(progress, "Tracking hands", len(per_frame), expected)
    finally:
        if own:
            backend.close()
    tracks = build_tracks(np.asarray(stats.t), per_frame, cfg.hands, aspect)
    _save_perception(cache, key, backend.name, stats, tracks, _pack_detections(per_frame), track_key)
    if len(pts) >= meta.n_frames:
        frame_times(meta, clip_dir, pts)  # the video's own clock for every frame, for players and exports
    return tracks, stats, backend.name


def annotate_clip(video: str | Path, cfg: Config, out_dir: str | Path, *, clip_id: str | None = None,
                  task_hint: str = "", client: VLMClient | None = None, strong_client: VLMClient | None = None,
                  hand_backend: HandBackend | None = None, progress: Progress = None) -> EpisodeAnnotation:
    meta = probe(video, cfg.analysis_fps, clip_id, cfg.max_clip_s)
    clip_dir = Path(out_dir) / meta.clip_id
    report(progress, "Tracking hands", 0, 1)
    tracks, stats, backend_name = perceive(meta, cfg, clip_dir, hand_backend, progress)
    t = tracks.t
    meta, short_note = trim_to_decoded(meta, t)  # after perceive, whose cache is keyed on the probed meta
    register(meta, find_faces(meta, clip_dir, progress=progress, tracks=tracks))  # before any frame is sent to a model

    any_hand = tracks.visible("left") | tracks.visible("right")
    unusable = unusable_spans(stats, cfg.qc, any_hand)
    bad = unusable_mask(t, unusable)
    ego = stats.egomotion()
    signals = hand_signals(tracks, ego, meta.width / meta.height, cfg.events)
    events = detect_events(tracks, signals, cfg.events)
    candidates = suppress(events, cfg.events.nms_s)
    chunks = activity_chunks(tracks, bad, candidates, cfg.segment)

    if client is None:
        client = make_client(cfg.vlm.provider, cfg.vlm.request_timeout_s, cfg.vlm.thinking_level)
    runner = VLMRunner(client, cfg.vlm) if client else None
    if strong_client is None and client is not None:
        sp = cfg.vlm.strong_provider
        strong_client = client if sp in ("", cfg.vlm.provider) else make_client(sp, cfg.vlm.request_timeout_s, cfg.vlm.thinking_level)
    strong = VLMRunner(strong_client, cfg.vlm) if strong_client else None
    if strong is not None and runner is not None and strong_client is client:
        strong = runner  # one ledger when both tiers share a client

    ann = EpisodeAnnotation(meta=meta, unusable=unusable, candidates=candidates, hand_backend=backend_name)
    notes: list[str] = [short_note] if short_note else []

    if runner is not None:
        usable = [(c.start_s, c.end_s) for c in chunks]
        report(progress, "Describing the scene", 0, 1)
        ann.scene = annotate.describe_scene(runner, meta, usable, cfg)
    task = task_hint or ann.scene.task

    for ci, chunk in enumerate(chunks):
        report(progress, "Labelling steps" if runner is not None else "Cutting steps", ci, len(chunks))
        segs, n = annotate.segment_chunk(runner, meta, chunk, tracks, task, cfg, prefix=f"c{ci:02d}s")
        ann.segments += segs
        notes += [f"chunk {ci} ({chunk.start_s:.1f}-{chunk.end_s:.1f}s): {x}" for x in n]

    snap = {"boundaries": 0, "snapped": 0, "kept": 0, "median_shift_frames": 0.0}
    for seg in ann.segments:
        seg.start_frame, seg.end_frame = int(round(seg.start_s * meta.fps)), int(round(seg.end_s * meta.fps))
    if cfg.refine.enabled and ann.segments:
        # a fresh tracker unless the caller supplied one: video-mode timestamps must start over
        fresh = (lambda: hand_backend) if hand_backend is not None else (lambda: make_backend(cfg.hands, meta))
        snap = snap_segments(meta, ann.segments, candidates, cfg, fresh, clip_dir / "snap.json",
                             close_backend=hand_backend is None)

    evidence = {s.segment_id: verify_segment(s, tracks, signals, events, unusable, cfg) for s in ann.segments}

    grounded = rescued = 0
    if runner is not None and cfg.verify.ground_hands:
        for seg in ann.segments:
            missed = any(c.name == "hand_presence" and c.status == "fail" for c in seg.checks)
            if seg.instruction and missed and annotate.ground_segment(runner, cfg.vlm.bulk_model, meta, seg, cfg):
                grounded += 1
                verify_segment(seg, tracks, signals, events, unusable, cfg)
                rescued += not seg.needs_review

    escalated = dropped = 0
    if strong is not None and cfg.verify.escalate:
        keep = []
        for i, seg in enumerate(ann.segments):
            report(progress, "Checking flagged steps", i, len(ann.segments))
            disagreed = seg.instruction and seg.needs_review
            if not disagreed:
                keep.append(seg)
                continue
            prev = ann.segments[i - 1] if i > 0 else None
            nxt = ann.segments[i + 1] if i + 1 < len(ann.segments) else None
            verdict = annotate.relabel(strong, cfg.vlm.strong_model, meta, seg, prev, nxt, tracks,
                                       evidence_text(evidence[seg.segment_id]), cfg)
            if verdict is False:
                dropped += 1
                notes.append(f"{seg.segment_id}: strong model found no manipulation, dropped ({seg.instruction!r})")
                continue
            if verdict:
                escalated += 1
                verify_segment(seg, tracks, signals, events, unusable, cfg)
            keep.append(seg)
        ann.segments = keep

    skipped = sum(r.skipped for r in {id(x): x for x in (runner, strong) if x is not None}.values())
    if skipped:
        notes.append(f"{skipped} optional model calls (grounding or second opinions) were skipped: request budget of "
                     f"{cfg.vlm.max_requests} reached")
    costs = {}
    for r in (runner, strong):
        if r is not None:
            for e in r.costs():
                costs[(e.stage, e.model)] = e
    ann.cost = list(costs.values())

    labelled = [s for s in ann.segments if s.instruction]
    both = tracks.visible("left") & tracks.visible("right")
    # in a head-mounted view the wearer's left wrist is left of the right wrist almost always;
    # a low share here means the hand labels are swapped (or the tracker is following someone else)
    side_ok = float(np.mean(tracks.kp["left"][both, 0, 0] < tracks.kp["right"][both, 0, 0])) if both.sum() >= 10 else None
    if side_ok is not None and side_ok < 0.6:
        notes.append(f"left/right hand labels disagree with image position in {1 - side_ok:.0%} of two-hand frames")
    usable_s = sum(c.end_s - c.start_s for c in chunks)
    usd = sum(e.usd for e in ann.cost)
    ann.stats = {
        "duration_s": round(meta.duration_s, 2),
        "unusable_s": round(sum(u.end_s - u.start_s for u in unusable), 2),
        "active_s": round(usable_s, 2),
        "hand_visible_frac": {s: round(float(tracks.visible(s).mean()), 3) if len(t) else 0.0 for s in SIDES},
        "hand_interpolated_frac": {s: round(float(tracks.interp[s].mean()), 3) if len(t) else 0.0 for s in SIDES},
        "left_is_left_of_right_frac": round(side_ok, 3) if side_ok is not None else None,
        "events": len(events), "candidates": len(candidates), "chunks": len(chunks),
        "segments": len(ann.segments), "labelled": len(labelled),
        "needs_review": sum(s.needs_review for s in ann.segments),
        "auto_accepted": sum(not s.needs_review for s in ann.segments),
        "grounded": grounded, "accepted_after_grounding": rescued,
        "escalated": escalated, "dropped_by_strong_model": dropped,
        "boundaries_measured": snap["boundaries"], "boundaries_frame_exact": snap["snapped"],
        "boundaries_not_reproduced": snap["kept"], "median_snap_shift_frames": snap["median_shift_frames"],
        "kinematic_boundary_frac": round(float(np.mean([s.boundary_source == "kinematic" for s in labelled])), 3) if labelled else 0.0,
        "usd": round(usd, 5),
        "usd_per_video_hour": round(usd / meta.duration_s * 3600, 4) if meta.duration_s else 0.0,
        "notes": notes,
    }
    if cfg.slam.enabled:
        from .slam import run_slam, save_slam
        res = run_slam(meta, tracks, cfg.slam, progress)
        save_slam(res, clip_dir, meta)
        ann.stats["slam"] = res["stats"]
    clip_dir.mkdir(parents=True, exist_ok=True)
    (clip_dir / "annotation.json").write_text(ann.model_dump_json(indent=2), encoding="utf-8")
    return ann

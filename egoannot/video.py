"""Video access. One sequential decode pass feeds QC, ego-motion and hand tracking."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from .schema import ClipMeta


def probe(path: str | Path, analysis_fps: float, clip_id: str | None = None, max_seconds: float = 0.0) -> ClipMeta:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if n <= 0 or w <= 0 or h <= 0:
        raise IOError(f"video has no decodable frames: {path}")
    if max_seconds > 0:  # process only the head of the file (also how a partially downloaded file is handled)
        n = min(n, int(max_seconds * fps))
    return ClipMeta(
        clip_id=clip_id or Path(path).stem, path=str(path), duration_s=n / fps, fps=fps,
        width=w, height=h, n_frames=n, analysis_fps=min(analysis_fps, fps),
    )


def iter_frames(meta: ClipMeta, width: int, pts_out: list[float] | None = None) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (t_s, BGR frame resized to `width`) at meta.analysis_fps, decoding sequentially.

    t_s is the frame's index divided by meta.fps (the pipeline's time base). When `pts_out` is given,
    the real presentation time of every decoded frame is appended to it (see `frame_times`).

    Sequential grab() is used instead of seeking: seeking in long-GOP HEVC is slow and
    lands on the wrong frame with some OpenCV backends.
    """
    cap = cv2.VideoCapture(meta.path)
    step = meta.fps / meta.analysis_fps
    next_pick, idx = 0.0, 0
    height = max(2, int(round(width * meta.height / meta.width / 2)) * 2)
    try:
        while idx < meta.n_frames:
            if not cap.grab():
                break
            if pts_out is not None:
                pts_out.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
            if idx >= next_pick - 1e-6:
                ok, frame = cap.retrieve()
                if ok:
                    if frame.shape[1] != width:
                        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                    yield idx / meta.fps, frame
                next_pick += step
            idx += 1
    finally:
        cap.release()


def iter_frames_at(meta: ClipMeta, indices: list[int], width: int) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame index, BGR frame resized to `width`) for the given video frames, in order,
    in one sequential pass. A generator, so long runs of frames never sit in memory together."""
    want = sorted({i for i in indices if 0 <= i < meta.n_frames})
    if not want:
        return
    cap = cv2.VideoCapture(meta.path)
    height = max(2, int(round(width * meta.height / meta.width / 2)) * 2)
    idx, k = 0, 0
    first = want[0]
    if first > 300:  # far in: one seek to a little before the first target, then walk
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, first - 60))
        idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        if idx > first:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            idx = 0
    try:
        while k < len(want):
            if not cap.grab():
                break
            if idx == want[k]:
                ok, frame = cap.retrieve()
                if ok:
                    yield idx, cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                k += 1
            idx += 1
    finally:
        cap.release()


def trim_to_decoded(meta: ClipMeta, t_s) -> tuple[ClipMeta, str]:
    """Shorten the clip to the frames that actually decoded. A partial download keeps the whole
    recording's frame count in its header, so a clip probed from it claims minutes of video that are
    not in the file. Returns the corrected meta and a note (empty when nothing changed)."""
    if not len(t_s):
        return meta, ""
    decoded = int(round(float(t_s[-1]) * meta.fps)) + max(1, int(round(meta.fps / meta.analysis_fps)))
    if decoded >= meta.n_frames - meta.fps:  # within a second of the header: nothing to fix
        return meta, ""
    new = meta.model_copy(update={"n_frames": decoded, "duration_s": decoded / meta.fps})
    return new, (f"the video file stops at {new.duration_s:.1f} s although its header says {meta.duration_s:.1f} s "
                 f"(a partial download?): the clip is treated as {new.duration_s:.1f} s long")


FRAME_TIMES = "frame_times.npz"


def frame_times(meta: ClipMeta, clip_dir: str | Path | None = None, pts: list[float] | None = None) -> np.ndarray | None:
    """The real presentation time, in seconds, of each of the clip's frames (index = frame number).

    The pipeline times frames as index / meta.fps. Phone video is often not that regular: frames can
    be dropped or the recording can pause, leaving gaps of a second or more, and the average frame
    rate the container reports is not the rate between frames. A player shows each frame at its own
    presentation time, so anything drawn over the playing video, or matched against the video file,
    must convert through this table. Cached as frame_times.npz in `clip_dir`; `pts` stores a table
    measured elsewhere (during tracking). Returns None if the video cannot be read.
    """
    path = Path(meta.path)
    cache = Path(clip_dir) / FRAME_TIMES if clip_dir else None
    size = path.stat().st_size if path.is_file() else -1
    if pts is None and cache is not None and cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            # trust the table when the video is not reachable from here (a relative path from another folder)
            if (size < 0 or int(z["size"]) == size) and len(z["pts"]) >= meta.n_frames:
                return z["pts"][: meta.n_frames]
    if pts is None:
        if size < 0:
            return None
        cap = cv2.VideoCapture(str(path))
        pts = []
        try:
            while len(pts) < meta.n_frames and cap.grab():
                pts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
        finally:
            cap.release()
    arr = np.asarray(pts, dtype=float)[: meta.n_frames]
    if len(arr) < meta.n_frames:  # undecodable tail: continue at the nominal rate
        last = arr[-1] if len(arr) else 0.0
        arr = np.concatenate([arr, last + np.arange(1, meta.n_frames - len(arr) + 1) / meta.fps])
    if cache is not None and size >= 0:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, pts=arr, size=np.int64(size))
    return arr


def health_from_pts(pts: np.ndarray, header_fps: float, header_frames: int) -> dict:
    """A recording's health from its frame timestamps: gaps (dropped frames or pauses), the frame rate it
    really plays at, and whether the file is as long as its header says. Each check is ok / warn / bad."""
    checks = []
    if len(pts) < 2:
        return {"ok": False, "checks": [{"name": "Readable", "status": "bad", "detail": "No frames could be decoded."}]}
    dt = np.diff(pts)
    step = float(np.median(dt))
    gap_idx = np.where(dt > 1.5 * step)[0]
    gaps = [{"at_s": round(float(pts[i]), 2), "length_s": round(float(dt[i] - step), 2), "frame": int(i + 1)} for i in gap_idx]
    lost = float(sum(g["length_s"] for g in gaps))
    dropped = int(sum(round(dt[i] / step) - 1 for i in gap_idx))
    if not gaps:
        checks.append({"name": "Frame timing", "status": "ok", "detail": "Steady: no dropped frames or pauses."})
    else:
        longest = max(gaps, key=lambda g: g["length_s"])
        checks.append({"name": "Frame timing", "status": "bad" if lost > 2.0 else "warn",
                       "detail": f"{len(gaps)} gap{'s' if len(gaps) > 1 else ''} ({lost:.1f} s, about {dropped} frames missing); "
                                 f"longest {longest['length_s']:.1f} s at {longest['at_s']:.1f} s. Times are corrected from the "
                                 f"frame timestamps, but nothing was recorded during a gap."})
    real_fps = 1.0 / step if step > 0 else header_fps
    if abs(real_fps - header_fps) / max(header_fps, 1e-6) > 0.02:
        checks.append({"name": "Frame rate", "status": "warn",
                       "detail": f"Plays at {real_fps:.2f} fps between frames; the header's average says {header_fps:.2f} fps."})
    else:
        checks.append({"name": "Frame rate", "status": "ok", "detail": f"{real_fps:.2f} fps."})
    decoded_s, header_s = float(pts[-1] + step), header_frames / max(header_fps, 1e-6)
    if header_frames and len(pts) < header_frames - header_fps:
        checks.append({"name": "Length", "status": "warn",
                       "detail": f"The file stops at {decoded_s:.0f} s though its header says {header_s:.0f} s (a partial "
                                 f"download or a cut-off recording). Only the {decoded_s:.0f} s that decode are used."})
    else:
        checks.append({"name": "Length", "status": "ok", "detail": f"{decoded_s:.0f} s, as the header says."})
    return {"ok": all(c["status"] == "ok" for c in checks), "checks": checks, "gaps": gaps[:50],
            "fps": round(real_fps, 3), "decoded_s": round(decoded_s, 2), "header_s": round(header_s, 2), "frames": int(len(pts))}


def recording_health(path: str | Path, max_seconds: float = 1800.0) -> dict:
    """Read a recording's frame timestamps (no pixels kept) and report its health; see health_from_pts.
    Reads at most `max_seconds` of video."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"ok": False, "checks": [{"name": "Readable", "status": "bad", "detail": "The file cannot be opened as video."}]}
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    limit = int(max_seconds * fps * 1.5)
    pts = []
    try:
        while len(pts) < limit and cap.grab():
            pts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
    finally:
        cap.release()
    res = health_from_pts(np.asarray(pts, float), fps, n if len(pts) < limit else 0)
    res.update(width=w, height=h, read_s=round(max_seconds, 0) if len(pts) >= limit else None)
    return res


def video_time(frame_pts: np.ndarray | None, t_s: float, fps: float) -> float:
    """Pipeline time (frame index / fps) -> the video's own clock, interpolating between frames."""
    if frame_pts is None or not len(frame_pts):
        return t_s
    x = t_s * fps
    i = int(np.clip(np.floor(x), 0, len(frame_pts) - 1))
    if i + 1 >= len(frame_pts):
        return float(frame_pts[i] + (x - i) / fps)
    step = frame_pts[i + 1] - frame_pts[i]
    if step > 1.5 / fps:  # a gap: the frame is held, so move through it at the normal frame rate
        step = 1 / fps
    return float(frame_pts[i] + (x - i) * step)


def frames_at(meta: ClipMeta, times: list[float], width: int) -> dict[float, np.ndarray]:
    """Fetch frames nearest to the requested times in one sequential pass."""
    by_idx = {min(meta.n_frames - 1, max(0, int(round(t * meta.fps)))): t for t in times}
    return {by_idx[i]: frame for i, frame in iter_frames_at(meta, list(by_idx), width)}

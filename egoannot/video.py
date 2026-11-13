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


def iter_frames(meta: ClipMeta, width: int) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (t_s, BGR frame resized to `width`) at meta.analysis_fps, decoding sequentially.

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


def frames_at(meta: ClipMeta, times: list[float], width: int) -> dict[float, np.ndarray]:
    """Fetch frames nearest to the requested times in one sequential pass."""
    by_idx = {min(meta.n_frames - 1, max(0, int(round(t * meta.fps)))): t for t in times}
    return {by_idx[i]: frame for i, frame in iter_frames_at(meta, list(by_idx), width)}

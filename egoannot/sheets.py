"""Contact sheets: the only pixels a VLM ever sees.

A grid of small timestamped tiles is ~12x cheaper than sending frames one by one and
scores higher on subtask segmentation (Macrodata, WGO-Bench, 2026). We add two things
their sheets do not have, both drawn from our own deterministic layers:
  * an L / R marker on each tracked wrist, so the model does not have to guess which hand is which
  * a coloured tag on the first tile after each boundary candidate, so the model can point at it by id
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import SheetConfig
from .schema import SIDES, BoundaryCandidate, ClipMeta, HandTracks
from .privacy import blur_outgoing
from .video import frames_at

HAND_COLOR = {"left": (255, 160, 0), "right": (0, 90, 255)}  # BGR: left = blue, right = orange-red
FONT = cv2.FONT_HERSHEY_SIMPLEX


def sample_times(start_s: float, end_s: float, fps: float, max_tiles: int | None = None) -> list[float]:
    n = max(1, int(np.ceil((end_s - start_s) * fps)))
    if max_tiles:
        n = min(n, max_tiles)
    step = (end_s - start_s) / n
    return [round(start_s + (i + 0.5) * step, 3) for i in range(n)]


def _label(img: np.ndarray, text: str, org: tuple[int, int], color=(255, 255, 255), bg=(0, 0, 0), scale=0.42) -> None:
    (w, h), base = cv2.getTextSize(text, FONT, scale, 1)
    x, y = org
    cv2.rectangle(img, (x - 2, y - h - 3), (x + w + 2, y + base + 1), bg, -1)
    cv2.putText(img, text, (x, y), FONT, scale, color, 1, cv2.LINE_AA)


def render_tile(frame: np.ndarray, t_s: float, tracks: HandTracks | None, tag: str, cfg: SheetConfig) -> np.ndarray:
    tile = frame.copy()
    h, w = tile.shape[:2]
    if tracks is not None and cfg.draw_hands and len(tracks.t):
        i = int(np.argmin(np.abs(tracks.t - t_s)))
        for s in SIDES:
            wrist = tracks.kp[s][i, 0]
            if not np.isnan(wrist[0]):
                x, y = int(np.clip(wrist[0] * w, 8, w - 8)), int(np.clip(wrist[1] * h, 8, h - 8))
                cv2.circle(tile, (x, y), 7, HAND_COLOR[s], -1, cv2.LINE_AA)
                cv2.putText(tile, s[0].upper(), (x - 4, y + 4), FONT, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
    _label(tile, f"{t_s:.1f}s", (3, 13))
    if tag and cfg.draw_candidates:
        cv2.rectangle(tile, (0, 0), (w - 1, h - 1), (0, 255, 255), 2)
        _label(tile, tag, (3, h - 5), color=(0, 0, 0), bg=(0, 255, 255))
    return tile


def build_sheets(meta: ClipMeta, times: list[float], tracks: HandTracks | None,
                 candidates: list[BoundaryCandidate], cfg: SheetConfig) -> list[bytes]:
    """Render JPEG contact sheets covering `times` (cols x rows tiles per sheet)."""
    # faces are blurred before anything is drawn: these pixels leave the machine
    frames = {t: blur_outgoing(meta, t, f) for t, f in frames_at(meta, times, cfg.tile_px).items()}
    times = [t for t in times if t in frames]
    if not times:
        return []
    # tag the first tile at or after each candidate
    tags: dict[float, str] = {}
    for c in candidates:
        later = [t for t in times if t >= c.t_s]
        if later:
            tags[later[0]] = (tags[later[0]] + "," if later[0] in tags else "") + c.id
    tiles = [render_tile(frames[t], t, tracks, tags.get(t, ""), cfg) for t in times]
    th, tw = tiles[0].shape[:2]
    per = cfg.cols * cfg.rows
    sheets: list[bytes] = []
    for k in range(0, len(tiles), per):
        group = tiles[k:k + per]
        rows = int(np.ceil(len(group) / cfg.cols))
        canvas = np.zeros((rows * th, cfg.cols * tw, 3), dtype=np.uint8)
        for j, tile in enumerate(group):
            r, c = divmod(j, cfg.cols)
            canvas[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = tile
        ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality])
        if ok:
            sheets.append(buf.tobytes())
    return sheets

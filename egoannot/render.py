"""Annotated video: the labels drawn over the footage, so a person can watch what was annotated.

Layout of each output frame:
  * the video, with the tracked hands drawn as skeletons (blue = wearer's left, orange = right;
    a hollow wrist marker means the position was filled in, not observed)
  * a caption panel under the video: the current step, what each hand is doing, the confidence,
    and why the step was sent to review if it was
  * a timeline of the whole clip: green = accepted steps, amber = steps for review,
    dark grey = unusable footage, small ticks = measured hand events, white line = now
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .schema import SIDES, EpisodeAnnotation, Segment
from .video import iter_frames_at

EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
HAND_BGR = {"left": (255, 160, 0), "right": (0, 110, 255)}
HAND_RGB = {"left": (0, 140, 255), "right": (255, 120, 20)}
GREEN, AMBER, GREY, INK, MUTED, BG = (46, 160, 90), (224, 150, 20), (90, 96, 108), (240, 242, 246), (160, 166, 178), (22, 26, 36)
KIND_TEXT = {"grasp": "closes", "release": "opens", "hand_enter": "enters", "hand_exit": "leaves",
             "motion_start": "starts moving", "motion_stop": "comes to rest"}
PANEL_H = 176


def _fonts():
    from PIL import ImageFont
    for regular, bold in (("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/segoeuib.ttf"),
                          ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")):
        if Path(regular).exists():
            return {k: ImageFont.truetype(bold if b else regular, s)
                    for k, (s, b) in {"small": (15, False), "body": (18, False), "bold": (18, True), "title": (24, True)}.items()}
    d = ImageFont.load_default()
    return {"small": d, "body": d, "bold": d, "title": d}


def _fit(draw, text: str, font, max_w: int) -> str:
    if draw.textlength(text, font=font) <= max_w:
        return text
    while text and draw.textlength(text + "…", font=font) > max_w:
        text = text[:-1]
    return text + "…"


def _panel(ann: EpisodeAnnotation, seg: Segment | None, index: int, width: int, fonts) -> np.ndarray:
    """Caption panel for one step (or for the gap between steps), as a BGR image."""
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (width, PANEL_H), BG)
    d = ImageDraw.Draw(img)
    x, n = 18, len(ann.segments)
    if seg is None:
        d.text((x, 14), "No step", font=fonts["title"], fill=MUTED)
        d.text((x, 52), "Nothing is being manipulated here, or the footage is unusable.", font=fonts["body"], fill=MUTED)
    else:
        ok = not seg.needs_review
        colour = GREEN if ok else AMBER
        chip = f"{'ACCEPTED' if ok else 'REVIEW'}  {seg.confidence:.2f}"
        cw = int(d.textlength(chip, font=fonts["bold"])) + 24
        d.rounded_rectangle((width - cw - 18, 12, width - 18, 42), radius=15, fill=colour)
        d.text((width - cw - 6, 15), chip, font=fonts["bold"], fill=(255, 255, 255))
        head = (f"Step {index + 1} of {n}   ·   {seg.start_s:.2f}–{seg.end_s:.2f} s   ·   "
                f"frames {seg.start_frame}–{seg.end_frame}")
        d.text((x, 14), head, font=fonts["small"], fill=MUTED)
        d.text((x, 38), _fit(d, seg.instruction or "(no label: the model call failed)", fonts["title"], width - 36),
               font=fonts["title"], fill=INK)
        hx = x
        for h in seg.hand_actions:
            label = f"{h.side.capitalize()} hand: {h.verb}" + (f" ({h.object})" if h.object and h.verb not in ("idle", "absent") else "")
            label = _fit(d, label, fonts["bold"], width // 2 - 30)
            d.ellipse((hx, 84, hx + 12, 96), fill=HAND_RGB[h.side])
            d.text((hx + 18, 78), label, font=fonts["bold"], fill=INK)
            hx += width // 2 - 10
        why = [f"{c.name.replace('_', ' ')}: {c.detail}" if c.detail else c.name.replace("_", " ")
               for c in seg.checks if c.status != "pass"]
        line = "All checks passed" if not why else "Flagged: " + "; ".join(why)
        d.text((x, 108), _fit(d, line, fonts["small"], width - 36), font=fonts["small"], fill=GREEN if not why else AMBER)

    # timeline of the whole clip
    x0, x1, y0, y1 = 18, width - 18, 140, 158
    dur = max(ann.meta.duration_s, 1e-6)
    X = lambda t: x0 + (x1 - x0) * min(max(t / dur, 0.0), 1.0)  # noqa: E731
    d.rectangle((x0, y0, x1, y1), fill=(48, 54, 68))
    for u in ann.unusable:
        d.rectangle((X(u.start_s), y0, X(u.end_s), y1), fill=(12, 14, 20))
    for s in ann.segments:
        d.rectangle((X(s.start_s), y0, max(X(s.start_s) + 1, X(s.end_s) - 1), y1), fill=AMBER if s.needs_review else GREEN)
    for c in ann.candidates:
        d.line((X(c.t_s), y0 - 5, X(c.t_s), y0 - 1), fill=MUTED)
    d.text((x0, y1 + 1), "0 s", font=fonts["small"], fill=MUTED)
    end = f"{dur:.0f} s"
    d.text((x1 - d.textlength(end, font=fonts["small"]), y1 + 1), end, font=fonts["small"], fill=MUTED)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def _hands_at(t: float, times: np.ndarray, z) -> dict[str, tuple[np.ndarray, bool]]:
    """Keypoints for a video frame, interpolated between the two nearest analysis samples."""
    out = {}
    j = int(np.clip(np.searchsorted(times, t), 1, len(times) - 1))
    a, b = j - 1, j
    w = float(np.clip((t - times[a]) / max(times[b] - times[a], 1e-9), 0, 1))
    for s in SIDES:
        ka, kb = z[f"kp_{s}"][a], z[f"kp_{s}"][b]
        if np.isnan(ka[0, 0]) and np.isnan(kb[0, 0]):
            continue
        if np.isnan(ka[0, 0]) or np.isnan(kb[0, 0]):
            near = b if w >= 0.5 else a
            if np.isnan(z[f"kp_{s}"][near][0, 0]):
                continue
            out[s] = (z[f"kp_{s}"][near], bool(z[f"interp_{s}"][near]))
        else:
            out[s] = (ka + w * (kb - ka), bool(z[f"interp_{s}"][a] or z[f"interp_{s}"][b]))
    return out


def _draw_minimap(frame: np.ndarray, slam: dict, t: float, vh: int, size: int = 150) -> None:
    """Bottom-left inset: the camera's path seen from above (x across, z forward) for the current
    map segment, its map points as grey dots, and the camera now as a white arrow."""
    from .slam import LOST
    j = int(np.argmin(np.abs(slam["t"] - t)))
    seg = slam["segment"][j] if slam["status"][j] != LOST else -1
    x0, y0 = 10, vh - size - 10
    roi = frame[y0:y0 + size, x0:x0 + size]
    roi[:] = (roi * 0.35).astype(np.uint8)
    cv2.rectangle(frame, (x0, y0), (x0 + size - 1, y0 + size - 1), (200, 200, 200), 1)
    label = "SLAM: lost" if seg < 0 else f"SLAM map {seg}"
    cv2.putText(frame, label, (x0 + 6, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    if seg < 0:
        return
    rows = np.flatnonzero((slam["segment"] == seg) & (slam["status"] != LOST))
    path = slam["pose"][rows, :3, 3][:, [0, 2]]
    pts = slam["points"][slam["point_segment"] == seg][:, [0, 2]]
    span = np.vstack([path, np.percentile(pts, [10, 90], axis=0)]) if len(pts) > 10 else path
    lo, hi = span.min(axis=0), span.max(axis=0)
    scale = (size - 30) / max(float((hi - lo).max()), 1e-6)
    mid = (lo + hi) / 2
    to_px = lambda p: (np.c_[p[:, 0] - mid[0], -(p[:, 1] - mid[1])] * scale + [x0 + size / 2, y0 + size / 2 + 8]).astype(int)  # noqa: E731
    for p in to_px(pts):
        if x0 < p[0] < x0 + size and y0 + 20 < p[1] < y0 + size:
            frame[p[1], p[0]] = (150, 150, 150)
    done = path[slam["t"][rows] <= t + 1e-6]
    if len(done) > 1:
        cv2.polylines(frame, [to_px(done).reshape(-1, 1, 2)], False, (0, 215, 255), 1, cv2.LINE_AA)
    c = to_px(slam["pose"][j, :3, 3][[0, 2]][None])[0]
    fwd = slam["pose"][j, :3, 2][[0, 2]]
    fwd = fwd / max(np.linalg.norm(fwd), 1e-6)
    tip = (c + np.array([fwd[0], -fwd[1]]) * 12).astype(int)
    cv2.arrowedLine(frame, tuple(c), tuple(tip), (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.4)


def _writer(path: Path, fps: float, size: tuple[int, int], codec: str) -> cv2.VideoWriter:
    """mp4v (MPEG-4) gives small files that Windows players and VLC open. h264 plays everywhere,
    browsers and phones included, but this OpenCV build can only write it through Windows Media
    Foundation, at a fixed high bitrate (files several times larger)."""
    tries = [(cv2.CAP_MSMF, "H264")] if codec == "h264" else []
    tries.append((cv2.CAP_FFMPEG, "mp4v"))
    for api, cc in tries:
        vw = cv2.VideoWriter(str(path), api, cv2.VideoWriter_fourcc(*cc), fps, size)
        if vw.isOpened():
            return vw
        vw.release()
    raise IOError(f"cannot open a video writer for {path}")


def render_clip(out_dir: str | Path, clip_id: str, dest: str | Path | None = None, width: int = 854,
                start_s: float = 0.0, end_s: float = 0.0, codec: str = "mp4v", video: str | Path | None = None,
                every: int = 2, progress=None) -> Path:
    """Write <out_dir>/<clip_id>/annotated.mp4 (or `dest`). start_s/end_s limit the stretch rendered.
    `every` = 2 keeps every second frame (half the file size, still smooth); 1 keeps every frame,
    for stepping through boundaries frame by frame."""
    clip_dir = Path(out_dir) / clip_id
    ann = EpisodeAnnotation.model_validate_json((clip_dir / "annotation.json").read_text(encoding="utf-8"))
    with np.load(clip_dir / "perception.npz", allow_pickle=False) as packed:  # read each array once
        z = {k: packed[k] for k in packed.files if k == "t" or k.startswith(("kp_", "interp_"))}
    times = z["t"]
    meta = ann.meta
    if video:
        meta = meta.model_copy(update={"path": str(video)})
    if not Path(meta.path).exists():
        raise FileNotFoundError(f"the clip's video is not at {meta.path}; pass its location with --video")
    for seg in ann.segments:  # annotations written before frame indices existed
        if seg.end_frame < 0:
            seg.start_frame, seg.end_frame = int(round(seg.start_s * meta.fps)), int(round(seg.end_s * meta.fps))
    dest = Path(dest) if dest else clip_dir / "annotated.mp4"
    width -= width % 2
    vh = max(2, int(round(width * meta.height / meta.width / 2)) * 2)
    fonts = _fonts()
    panels: dict[int, np.ndarray] = {}
    first = int(round(start_s * meta.fps))
    last = min(meta.n_frames, int(round(end_s * meta.fps)) if end_s > 0 else meta.n_frames)
    every = max(1, int(every))
    from .slam import load_slam
    slam = load_slam(clip_dir)
    from .privacy import blur, find_faces
    faces = find_faces(meta, clip_dir, progress=progress)  # cached: found once per clip
    vw = _writer(dest, meta.fps / every, (width, vh + PANEL_H), codec)
    k = 0  # index of the first segment that has not ended yet
    try:
        total = max(1, len(range(first, last, every)))
        for n_done, (idx, frame) in enumerate(iter_frames_at(meta, list(range(first, last, every)), width)):
            if progress is not None:
                progress("Rendering the annotated video", n_done, total)
            t = idx / meta.fps
            frame = blur(frame, faces.boxes_at(t))
            while k < len(ann.segments) and idx >= ann.segments[k].end_frame:
                k += 1
            cur = k if k < len(ann.segments) and ann.segments[k].start_frame <= idx else -1
            if cur not in panels:
                panels[cur] = _panel(ann, ann.segments[cur] if cur >= 0 else None, cur, width, fonts)
            panel = panels[cur].copy()
            px = int(18 + (width - 36) * min(t / max(meta.duration_s, 1e-6), 1.0))
            cv2.line(panel, (px, 132), (px, 162), (255, 255, 255), 2)

            for s, (kp, interp) in _hands_at(t, times, z).items():
                pts = np.column_stack([kp[:, 0] * width, kp[:, 1] * vh]).astype(int)
                for a, b in EDGES:
                    cv2.line(frame, tuple(pts[a]), tuple(pts[b]), HAND_BGR[s], 2, cv2.LINE_AA)
                for p in pts:
                    cv2.circle(frame, tuple(p), 3, (255, 255, 255), -1, cv2.LINE_AA)
                wx, wy = int(np.clip(pts[0][0], 14, width - 14)), int(np.clip(pts[0][1], 14, vh - 14))
                cv2.circle(frame, (wx, wy), 12, HAND_BGR[s], 2 if interp else -1, cv2.LINE_AA)
                cv2.putText(frame, s[0].upper(), (wx - 6, wy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            HAND_BGR[s] if interp else (255, 255, 255), 2, cv2.LINE_AA)
            # a measured hand event in the last 0.4 s: name it at the top right
            recent = [c for c in ann.candidates if 0 <= t - c.t_s < 0.4]
            for i, c in enumerate(recent[-2:]):
                text = f"{c.id}: {c.hand or ''} hand {KIND_TEXT[c.kind]}".replace("  ", " ")
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (width - tw - 22, 10 + i * 32), (width - 8, 38 + i * 32), (0, 215, 255), -1)
                cv2.putText(frame, text, (width - tw - 15, 30 + i * 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
            if slam is not None:
                _draw_minimap(frame, slam, t, vh)
            stamp = f"{meta.clip_id}   {t:6.2f} s   frame {idx}"
            (tw, th), _ = cv2.getTextSize(stamp, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (8, 10), (tw + 22, 38), (0, 0, 0), -1)
            cv2.putText(frame, stamp, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            vw.write(np.vstack([frame, panel]))
    finally:
        vw.release()
    return dest

"""Face blurring. Recordings in real workplaces catch other people; their faces are blurred in every
frame that leaves this machine (contact sheets and frames sent to a model), in every rendered video
and export, and in what the studio shows.

Faces are found once per clip at `fps` and saved as faces.npz next to the clip's other outputs. A box
found at one sample is held for `hold` seconds either side, so a face is still covered on the frames
between samples and through a missed detection or two. Any frame that is about to be sent somewhere
without a saved result is checked on its own, so nothing goes out unblurred by accident.

Detector: OpenCV's YuNet (models/face_detection_yunet_2023mar.onnx, Apache-2.0) when present; else
OpenCV's bundled Haar cascades, which miss side-on and small faces (the result records which was used).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .progress import Progress, report
from .schema import ClipMeta

_YUNET_NAME = "face_detection_yunet_2023mar.onnx"


def _find_yunet() -> Path:
    """models/ in the working directory (where the rest of the pipeline looks, and where the Docker image keeps it),
    then models/ beside the source tree (a checkout run from elsewhere)."""
    for base in (Path.cwd() / "models", Path(__file__).resolve().parent.parent / "models"):
        if (base / _YUNET_NAME).exists():
            return base / _YUNET_NAME
    return Path("models") / _YUNET_NAME


YUNET = _find_yunet()
FACES = "faces.npz"
VERSION = 2


class FaceDetector:
    """Finds faces in a BGR frame; returns boxes as fractions of the frame, (n, 4) x0 y0 x1 y1, and scores."""

    def __init__(self, model_path: str | Path | None = None, score: float = 0.45, width: int = 1280,
                 keep_score: float = 0.6, max_width: float = 0.12, sure_score: float = 0.9) -> None:
        # Measured on the samples: real bystander faces scored 0.47-0.91 and were under 0.09 of the frame
        # width; false hits (machine heads, fabric) scored 0.43-0.82 but were mostly wider than 0.1. So a
        # box is kept if it scores >= keep_score and is no wider than max_width, or scores >= sure_score.
        self.width, self.keep_score, self.max_width, self.sure_score = width, keep_score, max_width, sure_score
        path = Path(model_path) if model_path else YUNET
        if path.exists():
            self.kind = "yunet"
            self._yn = cv2.FaceDetectorYN.create(str(path), "", (320, 320), score, 0.3, 5000)
        else:
            self.kind = "haar"
            base = Path(cv2.data.haarcascades)
            self._cascades = [cv2.CascadeClassifier(str(base / n)) for n in
                              ("haarcascade_frontalface_default.xml", "haarcascade_profileface.xml")]
            if any(c.empty() for c in self._cascades):
                # never run without a face detector: frames would leave the machine unblurred
                raise RuntimeError(f"no face detector: {path} is missing and this OpenCV build has no Haar cascades; "
                                   "run `python scripts/fetch_models.py`")

    def detect(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = frame.shape[:2]
        if w > self.width:  # detect at a fixed working size: fast, and small faces still large enough
            frame = cv2.resize(frame, (self.width, max(2, round(self.width * h / w))), interpolation=cv2.INTER_AREA)
        fh, fw = frame.shape[:2]
        if self.kind == "yunet":
            self._yn.setInputSize((fw, fh))
            _, faces = self._yn.detect(frame)
            if faces is None or not len(faces):
                return np.zeros((0, 4)), np.zeros(0)
            b = faces[:, :4].astype(float)
            boxes = np.clip(np.stack([b[:, 0] / fw, b[:, 1] / fh, (b[:, 0] + b[:, 2]) / fw, (b[:, 1] + b[:, 3]) / fh], 1), 0, 1)
            score = faces[:, -1].astype(float)
            keep = ((score >= self.keep_score) & (boxes[:, 2] - boxes[:, 0] <= self.max_width)) | (score >= self.sure_score)
            return boxes[keep], score[keep]
        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        found = []
        for c in self._cascades:
            for img, flip in ((gray, False), (cv2.flip(gray, 1), True)):  # profile cascade only sees one side
                for (x, y, bw, bh) in c.detectMultiScale(img, 1.1, 5, minSize=(18, 18)):
                    x0 = fw - x - bw if flip else x
                    found.append([x0 / fw, y / fh, (x0 + bw) / fw, (y + bh) / fh])
        boxes = np.array(found, dtype=float).reshape(-1, 4)
        return boxes, np.full(len(boxes), 0.5)


@dataclass
class FaceTrack:
    t: np.ndarray          # times of the sampled frames (pipeline clock)
    det_frame: np.ndarray  # for each detection, the index into t
    boxes: np.ndarray      # (k, 4) fractions of the frame
    scores: np.ndarray
    kind: str
    hold: float = 0.25

    def boxes_at(self, t_s: float) -> np.ndarray:
        """Every face box seen within `hold` seconds of t_s (held across the gaps between samples)."""
        if not len(self.boxes):
            return np.zeros((0, 4))
        near = np.where(np.abs(self.t - t_s) <= self.hold)[0]
        if not len(near):
            return np.zeros((0, 4))
        return self.boxes[np.isin(self.det_frame, near)]

    def save(self, path: Path, key: str) -> None:
        np.savez_compressed(path, t=self.t, det_frame=self.det_frame, boxes=self.boxes, scores=self.scores,
                            kind=np.str_(self.kind), key=np.str_(key))


def _key(meta: ClipMeta, fps: float, kind: str) -> str:
    p = Path(meta.path)
    size = p.stat().st_size if p.is_file() else -1
    return f"v{VERSION}|{size}|{meta.n_frames}|{meta.fps:.4f}|{fps:g}|{kind}"


def load_faces(clip_dir: str | Path) -> FaceTrack | None:
    path = Path(clip_dir) / FACES
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as z:
        return FaceTrack(z["t"], z["det_frame"], z["boxes"], z["scores"], str(z["kind"]))


def _off_hands(boxes: np.ndarray, scores: np.ndarray, tracks, t_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Drop boxes on the wearer's own hands: a bystander's face is never there, but the machine or the
    object the hands are working on sometimes looks like one, and blurring it would hide the work."""
    if tracks is None or not len(boxes) or not len(tracks.t):
        return boxes, scores
    i = int(np.argmin(np.abs(tracks.t - t_s)))
    if abs(tracks.t[i] - t_s) > 0.2:
        return boxes, scores
    keep = np.ones(len(boxes), bool)
    for side in ("left", "right"):
        kp = tracks.kp[side][i]
        if np.isnan(kp[0, 0]):
            continue
        x0, y0 = np.nanmin(kp, 0); x1, y1 = np.nanmax(kp, 0)
        gx, gy = 0.6 * (x1 - x0) + 0.03, 0.6 * (y1 - y0) + 0.03  # the hand and what it is holding
        hit = (boxes[:, 0] < x1 + gx) & (boxes[:, 2] > x0 - gx) & (boxes[:, 1] < y1 + gy) & (boxes[:, 3] > y0 - gy)
        keep &= ~hit
    return boxes[keep], scores[keep]


def find_faces(meta: ClipMeta, clip_dir: str | Path | None = None, fps: float = 10.0, progress: Progress = None,
               detector: FaceDetector | None = None, tracks=None) -> FaceTrack:
    """Faces in the clip, sampled at `fps`; cached as faces.npz in `clip_dir`. With the clip's hand tracks,
    boxes on the wearer's own hands are dropped (see _off_hands)."""
    if tracks is None and clip_dir is not None and (Path(clip_dir) / "perception.npz").exists():
        from .pipeline import load_perception
        tracks = load_perception(Path(clip_dir) / "perception.npz")[0]
    from .video import iter_frames
    detector = detector or FaceDetector()
    key = _key(meta, fps, detector.kind) + ("|hands" if tracks is not None else "")
    cache = Path(clip_dir) / FACES if clip_dir else None
    if cache is not None and cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            if str(z["key"]) == key:
                return FaceTrack(z["t"], z["det_frame"], z["boxes"], z["scores"], str(z["kind"]))
    sm = meta.model_copy(update={"analysis_fps": min(fps, meta.fps)})
    total = max(1, int(meta.n_frames * sm.analysis_fps / meta.fps))
    ts, frames_of, boxes, scores = [], [], [], []
    for n, (t, frame) in enumerate(iter_frames(sm, detector.width)):
        b, s = _off_hands(*detector.detect(frame), tracks, t)
        ts.append(t)
        frames_of += [n] * len(b)
        boxes.append(b)
        scores.append(s)
        report(progress, "Finding faces to blur", n + 1, total)
    track = FaceTrack(np.asarray(ts, float), np.asarray(frames_of, int),
                      np.concatenate(boxes) if boxes else np.zeros((0, 4)),
                      np.concatenate(scores) if scores else np.zeros(0), detector.kind)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        track.save(cache, key)
    return track


def blur(frame: np.ndarray, boxes: np.ndarray, pad: float = 0.35) -> np.ndarray:
    """Blur each box (fractions of the frame), grown by `pad` on every side, in a copy of the frame."""
    if not len(boxes):
        return frame
    out = frame.copy()
    h, w = out.shape[:2]
    for x0, y0, x1, y1 in boxes:
        bw, bh = (x1 - x0) * w, (y1 - y0) * h
        a, b = int(max(0, x0 * w - pad * bw)), int(max(0, y0 * h - pad * bh))
        c, d = int(min(w, x1 * w + pad * bw)), int(min(h, y1 * h + pad * bh))
        if c - a < 2 or d - b < 2:
            continue
        roi = out[b:d, a:c]
        small = cv2.resize(roi, (max(1, (c - a) // 12), max(1, (d - b) // 12)), interpolation=cv2.INTER_AREA)
        roi[:] = cv2.GaussianBlur(cv2.resize(small, (c - a, d - b), interpolation=cv2.INTER_LINEAR), (0, 0), 3)
    return out


# Face tracks for the clips being processed in this run, by video path: frames on their way to a model
# are blurred from these, and checked on their own if their clip has none.
_TRACKS: dict[str, FaceTrack] = {}
_DETECTOR: list[FaceDetector] = []


def register(meta: ClipMeta, track: FaceTrack) -> None:
    _TRACKS[str(meta.path)] = track


def blur_outgoing(meta: ClipMeta, t_s: float, frame: np.ndarray) -> np.ndarray:
    """A frame about to leave this machine, with every face in it blurred."""
    track = _TRACKS.get(str(meta.path))
    if track is not None and len(track.t) and abs(track.t[np.argmin(np.abs(track.t - t_s))] - t_s) <= track.hold:
        return blur(frame, track.boxes_at(t_s))
    if not _DETECTOR:
        _DETECTOR.append(FaceDetector())
    return blur(frame, _DETECTOR[0].detect(frame)[0])

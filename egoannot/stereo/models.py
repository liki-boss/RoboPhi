"""Two optional learned models, both run with onnxruntime (no PyTorch):

  SAM 2.1 Tiny (Meta, Apache-2.0; ONNX export from onnx-community)  held-object masks, prompted by the hand:
      a positive point between the fingertips, negative points on the palm and wrist.
  Fast-FoundationStereo (NVIDIA, NVIDIA Open Model Agreement)  learned stereo disparity, used to re-check
      the fingertip-to-surface gap at the boundaries labels rely on.

On a machine with an NVIDIA GPU (onnxruntime-gpu) both use CUDA automatically. On this laptop's CPU they take
seconds per frame (SAM ~5 s, the stereo model ~7 s for a 640 x 128 strip), so the pipeline calls them only on
the frames that decide a label, within a per-minute budget (see verify.py).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

SAM_DIR = Path("models") / "sam2.1_tiny_onnx"
FFS_PATH = Path("models") / "fast_foundationstereo" / "model_dynhw.onnx"
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def _providers() -> list[str]:
    import onnxruntime as ort
    have = ort.get_available_providers()
    return [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in have]


def on_gpu() -> bool:
    try:
        return "CUDAExecutionProvider" in _providers()
    except ImportError:
        return False


def _session(path: Path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), so, providers=_providers())


def sam_available(root: Path = Path(".")) -> bool:
    import importlib.util as u
    return bool(u.find_spec("onnxruntime")) and (root / SAM_DIR / "vision_encoder.onnx").exists() \
        and (root / SAM_DIR / "prompt_encoder_mask_decoder.onnx").exists()


def ffs_available(root: Path = Path(".")) -> bool:
    import importlib.util as u
    return bool(u.find_spec("onnxruntime")) and (root / FFS_PATH).exists()


class HeldObject:
    """SAM 2.1 Tiny on a crop around one hand. segment() -> {"box": [x0,y0,x1,y1] (fractions of the frame),
    "mask": bool array (frame size), "score": float} or None when no object separate from the hand is found."""

    def __init__(self, root: Path = Path(".")) -> None:
        self.enc = _session(root / SAM_DIR / "vision_encoder.onnx")
        self.dec = _session(root / SAM_DIR / "prompt_encoder_mask_decoder.onnx")

    def segment(self, frame_bgr: np.ndarray, kp: np.ndarray, min_score: float = 0.5) -> dict | None:
        """kp: (21, 2) hand keypoints as fractions of the frame."""
        H, W = frame_bgr.shape[:2]
        if kp is None or not np.isfinite(kp).all():
            return None
        px = kp * np.array([W, H])
        (x0, y0), (x1, y1) = px.min(0), px.max(0)
        size = max(96.0, 2.6 * max(x1 - x0, y1 - y0))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        X0, Y0 = int(max(0, cx - size / 2)), int(max(0, cy - size / 2))
        X1, Y1 = int(min(W, cx + size / 2)), int(min(H, cy + size / 2))
        if X1 - X0 < 32 or Y1 - Y0 < 32:
            return None
        crop = frame_bgr[Y0:Y1, X0:X1]
        cw, ch = X1 - X0, Y1 - Y0
        img = cv2.resize(crop, (1024, 1024), interpolation=cv2.INTER_LINEAR)[:, :, ::-1].astype(np.float32) / 255.0
        emb = self.enc.run(None, {"pixel_values": ((img - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)})
        tips = px[[4, 8, 12]]
        grip = tips.mean(0) + 0.35 * (tips.mean(0) - px[[0, 5, 9, 13, 17]].mean(0))   # just beyond the fingertips
        palm = px[[0, 5, 9, 13, 17]].mean(0)
        pts = np.array([grip, px[4] * 0.5 + px[8] * 0.5, palm, px[0]], np.float32)
        lab = np.array([1, 1, 0, 0], np.int64)
        scale = np.array([1024 / cw, 1024 / ch], np.float32)
        out = self.dec.run(None, {"input_points": ((pts - [X0, Y0]) * scale)[None, None].astype(np.float32),
                                  "input_labels": lab[None, None], "input_boxes": np.zeros((1, 0, 4), np.float32),
                                  "image_embeddings.0": emb[0], "image_embeddings.1": emb[1], "image_embeddings.2": emb[2]})
        iou, masks = out[0][0, 0], out[1][0, 0]
        hull = np.zeros((ch, cw), np.uint8)
        cv2.fillConvexPoly(hull, cv2.convexHull((px - [X0, Y0]).astype(np.int32)), 1)
        best = None
        for j in np.argsort(-iou):
            m = cv2.resize(masks[j], (cw, ch), interpolation=cv2.INTER_LINEAR) > 0
            obj = m & (hull == 0)                     # the object, not the hand holding it
            frac = obj.mean()
            if iou[j] < min_score or frac < 0.004 or frac > 0.6:
                continue
            best = (float(iou[j]), obj)
            break
        if best is None:
            return None
        full = np.zeros((H, W), bool)
        full[Y0:Y1, X0:X1] = best[1]
        ys, xs = np.nonzero(full)
        return {"box": [round(float(xs.min()) / W, 4), round(float(ys.min()) / H, 4), round(float(xs.max() + 1) / W, 4),
                        round(float(ys.max() + 1) / H, 4)], "mask": full, "score": round(best[0], 3)}


class LearnedStereo:
    """Fast-FoundationStereo on a horizontal strip of a rectified pair (rows around the hand, full width:
    the match can lie anywhere along the row). Returns depth in metres for the whole frame, NaN outside the strip."""

    def __init__(self, root: Path = Path(".")) -> None:
        self.sess = _session(root / FFS_PATH)

    def depth(self, rl: np.ndarray, rr: np.ndarray, f: float, baseline_m: float, rows: tuple[int, int]) -> np.ndarray:
        h, w = rl.shape[:2]
        w32 = (w // 32) * 32
        a, b = max(0, int(rows[0])), min(h, int(rows[1]))
        need = max(96, int(np.ceil((b - a) / 32)) * 32)
        a = max(0, min(a - (need - (b - a)) // 2, h - need))
        b = min(h, a + need)
        if b - a < 32:
            return np.full((h, w), np.nan, np.float32)
        strip = lambda im: (im[a:b, :w32, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)[None]   # noqa: E731
        disp = self.sess.run(None, {"left_image": strip(rl), "right_image": strip(rr)})[0][0, 0]
        out = np.full((h, w), np.nan, np.float32)
        ok = disp > 0.5
        z = np.full(disp.shape, np.nan, np.float32)
        z[ok] = f * baseline_m / disp[ok]
        out[a:b, :w32] = z
        return out


@lru_cache(maxsize=2)
def held_object(root: str = ".") -> HeldObject:
    return HeldObject(Path(root))


@lru_cache(maxsize=2)
def learned_stereo(root: str = ".") -> LearnedStereo:
    return LearnedStereo(Path(root))

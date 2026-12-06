"""Reading the two eyes together. Frames are addressed by video frame index per eye (from sync.Sync),
so a dropped or extra frame in one eye never shifts the pairing."""
from __future__ import annotations

from typing import Iterator

import cv2
import numpy as np


def _resize(img: np.ndarray, width: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w == width:
        return img
    return cv2.resize(img, (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA)


def _open(path: str, start: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"cannot open {path}")
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    return cap


def read_pair_at(files: dict[str, str], il: int, ir: int, width: int) -> tuple[np.ndarray, np.ndarray] | None:
    """One pair by seeking. Slow far into a Trinet file (one indexed keyframe): use iter_pairs for anything
    but a frame or two near the start."""
    out = []
    for path, i in ((files["video_L"], il), (files["video_R"], ir)):
        cap = _open(path, i)
        ok, img = cap.read()
        cap.release()
        if not ok:
            return None
        out.append(_resize(img, width))
    return out[0], out[1]


class _Seq:
    """A capture that only moves forward, grabbing (not converting) frames it does not need."""

    def __init__(self, path: str, start: int) -> None:
        self.cap = _open(path, start)
        self.pos = start

    def read(self, target: int, want: bool) -> np.ndarray | None:
        while self.pos < target:
            if not self.cap.grab():
                return None
            self.pos += 1
        if not self.cap.grab():
            return None
        self.pos += 1
        if not want:
            return None
        ok, img = self.cap.retrieve()
        return img if ok else None

    def close(self) -> None:
        self.cap.release()


def iter_pairs(files: dict[str, str], iL: np.ndarray, iR: np.ndarray, lo: int, hi: int, width: int,
               analyse_every: int, proxy_every: int = 0) -> Iterator[tuple[int, np.ndarray | None, np.ndarray | None, bool]]:
    """For each pair k in [lo, hi): (k, left, right, analysed). Both eyes are decoded on analysed pairs and on
    every `proxy_every`-th left frame (for the studio's proxy videos). Images are resized to `width`.
    Reads strictly forward: Trinet MP4s index a single keyframe, so every seek decodes from the file start."""
    if hi <= lo:
        return
    L, R = _Seq(files["video_L"], int(iL[lo])), _Seq(files["video_R"], int(iR[lo]))
    try:
        for k in range(lo, hi):
            analysed = (k - lo) % max(1, analyse_every) == 0
            proxy = proxy_every > 0 and int(iL[k]) % proxy_every == 0
            left = L.read(int(iL[k]), analysed or proxy)
            if left is None and (analysed or proxy) and L.pos <= int(iL[k]):
                return  # end of the left video
            right = R.read(int(iR[k]), analysed or proxy)
            yield (k, _resize(left, width) if left is not None else None,
                   _resize(right, width) if right is not None else None, analysed)
    finally:
        L.close()
        R.close()

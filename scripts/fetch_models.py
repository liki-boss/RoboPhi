"""Download the model files the pipeline needs into models/, each checked against a pinned SHA-256.

    python scripts/fetch_models.py            # hand tracker + face detector (always needed)
    python scripts/fetch_models.py --stereo   # also Fast-FoundationStereo (learned-depth check on stereo takes)

Files already present with the right hash are skipped. A file whose hash does not match is kept as *.bad and the
script fails, so a changed upstream file never slips in silently.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (path under models/, url, sha256, licence)
BASE = [
    ("hand_landmarker.task",
     "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
     "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1", "Apache-2.0 (Google MediaPipe)"),
    ("face_detection_yunet_2023mar.onnx",
     "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
     "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4", "Apache-2.0 (OpenCV Zoo, YuNet)"),
]
_FFS = "https://huggingface.co/nvidia/c-fast-foundationstereo/resolve/c71bfc0e017e140d41453d7da632cd5dd6208171"
STEREO = [
    ("fast_foundationstereo/model_dynhw.onnx", f"{_FFS}/onnx/c_fast_foundationstereo_bp2_dynbatch_dynhw.onnx",
     "2c79bbb274dc0aef687a8732b987077e9e3aa26ff9dd653141cda48c57dad5d3", "NVIDIA Open Model Agreement"),
    ("fast_foundationstereo/cfg.yaml", f"{_FFS}/cfg.yaml",
     "d45afe99b176454d5aff416edf16c8da6a99579f8f374b927f37907442a7d6bc", "NVIDIA Open Model Agreement"),
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(rel: str, url: str, want: str, licence: str, models: Path) -> bool:
    dst = models / rel
    if dst.exists() and sha256(dst) == want:
        print(f"ok       {rel}")
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"download {rel}  ({licence})")
    req = urllib.request.Request(url, headers={"User-Agent": "egoannot-fetch-models"})
    with urllib.request.urlopen(req, timeout=120) as r, tmp.open("wb") as f:
        while b := r.read(1 << 20):
            f.write(b)
    got = sha256(tmp)
    if got != want:
        bad = dst.with_suffix(dst.suffix + ".bad")
        tmp.replace(bad)
        print(f"MISMATCH {rel}: expected {want}, got {got} (kept as {bad.name})", file=sys.stderr)
        return False
    tmp.replace(dst)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stereo", action="store_true", help="also fetch Fast-FoundationStereo")
    ap.add_argument("--models", type=Path, default=ROOT / "models")
    a = ap.parse_args()
    ok = all([fetch(*m, a.models) for m in BASE + (STEREO if a.stereo else [])])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

"""Stereo pipeline settings. The parameter panel in the studio edits StereoParams; presets are
yaml files of StereoParams fields in configs/stereo_presets/."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field

from ..config import HandsConfig, SegmentConfig, SheetConfig, VLMConfig


class StereoParams(BaseModel):
    # what is measured
    target_fps: float = 5.0           # frames per second analysed (hands, depth); capped at the camera's rate
    chunk_s: float = 30.0             # the take is worked through in chunks of this length
    start_s: float = 0.0              # where in the take to start
    max_seconds: float = 0.0          # 0 = to the end of the take
    work_width: int = 960             # rectified working width per eye (height follows 16:9)
    # timing and geometry: None = taken from the calibration (the panel shows those values locked)
    exposure_offset_us: Optional[float] = None   # camera-to-IMU time shift, microseconds
    baseline_mm: Optional[float] = None
    focal_px: Optional[float] = None             # at 1920 px width
    # depth
    depth_engine: Literal["sgbm", "sgbm_wls", "off"] = "sgbm"
    depth_width: int = 640            # depth is computed at this rectified width (hands use work_width)
    num_disparities: int = 128        # at depth_width 640 and a 70 mm baseline this reaches ~11 cm from the lens
    depth_preview_fps: float = 2.0    # a 320 px depth preview is stored this often (for the studio and MCAP)
    block_size: int = 5
    keep_full_depth: bool = False     # store full-size depth (large); off = a 320 px preview only
    # models
    pose_model: Literal["mediapipe"] = "mediapipe"
    hand_min_conf: float = 0.3        # tracker threshold; lower than single-camera because the other eye must confirm a weak hand
    recover_hands: bool = True        # search again where stereo says a missed hand must be (finder.py)
    workers: int = 4                  # threads for the per-frame work (both eyes, depth, faces run at the same time)
    object_detector: Literal["none"] = "none"
    segmentation: Literal["none", "sam2.1-tiny"] = "none"   # held-object boxes, EXPERIMENTAL: on Sample 3 most boxes missed the held object
    masks_per_min: float = 12.0       # held-object boxes per minute of video (CPU: ~4 s each); the longest actions first
    depth_check: Literal["off", "ffs"] = "ffs"   # re-check touch edges with Fast-FoundationStereo (skipped when not installed)
    depth_checks_per_min: float = 6.0  # touch edges re-checked per minute of video (CPU: ~8 s each); the most doubtful first
    judge: bool = True                # one batched call per chunk picks among the readings of doubtful hand actions (EgoANT-style)
    judge_below: float = 0.75         # a hand action under this confidence is doubtful
    judge_max_items: int = 8          # at most this many actions per judge call
    # 3D hand checks
    min_depth_m: float = 0.10
    max_depth_m: float = 1.50
    max_row_err_px: float = 6.0       # left/right keypoint row disagreement allowed after rectification (work px)
    bone_tolerance: float = 0.25      # a hand whose bones differ from the take's median by more than this is rejected
    hand_depth: Literal["anchored", "per_point"] = "anchored"   # finger depth: hand model around the stereo palm, or raw per-joint disparity
    # kinematic gate
    proximity_mm: float = 45.0        # fingertip within this of the surface behind it = contact
    hand_speed_drop_mm_s: float = 80.0  # hand slower than this = at rest
    hand_move_mm_s: float = 220.0     # hand faster than this = moving
    grasp_delta_mm: float = 25.0      # change in thumb-index aperture that counts as grasp/release
    imu_spike_ms2: float = 12.5       # |accel - gravity| above this = impact
    head_turn_dps: float = 90.0       # head rotation faster than this = head turn
    # labelling
    vlm_fps: float = 2.0              # frames per second shown to the VLM
    vlm_provider: Literal["gemini", "anthropic", "mock", "none"] = "gemini"
    min_stereo_conf: float = 0.35     # a chunk whose hands were seen in 3D less than this share goes to the strong model
    # exports
    video_codec: Literal["h264", "mp4v"] = "h264"   # studio / Label Studio proxy video
    container: Literal["mcap", "mcap+labelstudio", "labelstudio"] = "mcap+labelstudio"
    jpeg_quality: int = 80
    rerun_export: bool = True         # exports/<take>.rrd for the Rerun viewer (needs rerun-sdk)
    labelstudio_url_prefix: str = "/data/local-files/?d="   # how Label Studio will reach the proxy video


class StereoConfig(BaseModel):
    inbox: list[str] = Field(default_factory=lambda: ["samples_stereo"])
    out_dir: str = "output_stereo"
    params: StereoParams = Field(default_factory=StereoParams)
    hands: HandsConfig = Field(default_factory=lambda: HandsConfig(model_path="models/hand_landmarker.task"))
    vlm: VLMConfig = Field(default_factory=lambda: VLMConfig(cache_dir="output_stereo/.cache/vlm"))
    sheet: SheetConfig = Field(default_factory=SheetConfig)
    segment: SegmentConfig = Field(default_factory=SegmentConfig)


def load_stereo_config(path: str | Path | None = None, params: dict | None = None) -> StereoConfig:
    data: dict = {}
    if path and Path(path).exists():
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    cfg = StereoConfig.model_validate(data)
    if params:
        cfg.params = cfg.params.model_copy(update=StereoParams.model_validate({**cfg.params.model_dump(), **params}).model_dump())
    cfg.vlm.provider = cfg.params.vlm_provider
    return cfg


PRESET_NAME = re.compile(r"^[A-Za-z0-9 _.-]{1,40}$")


def list_presets(folder: Path) -> list[str]:
    return sorted(p.stem for p in folder.glob("*.yaml")) if folder.is_dir() else []


def save_preset(folder: Path, name: str, params: StereoParams) -> Path:
    if not PRESET_NAME.match(name) or name.strip(". ") != name.strip():
        raise ValueError("preset names use letters, digits, spaces, dots, dashes and underscores (up to 40)")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name.strip()}.yaml"
    path.write_text(yaml.safe_dump(params.model_dump(), sort_keys=False), encoding="utf-8")
    return path


def load_preset(folder: Path, name: str) -> StereoParams:
    if not PRESET_NAME.match(name):
        raise ValueError("bad preset name")
    path = folder / f"{name}.yaml"
    if not path.is_file():
        raise FileNotFoundError(name)
    return StereoParams.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")) or {})


def delete_preset(folder: Path, name: str) -> bool:
    if not PRESET_NAME.match(name):
        raise ValueError("bad preset name")
    path = folder / f"{name}.yaml"
    if path.is_file():
        path.unlink()
        return True
    return False

"""Pipeline configuration. Every threshold lives here so a run is reproducible from its config."""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class QCConfig(BaseModel):
    dark_mean: float = 22.0          # mean luma (0-255) below this = dark
    blur_laplacian: float = 12.0     # Laplacian variance below this = blur
    frozen_diff: float = 0.35        # mean abs frame diff below this = frozen
    blocked_std: float = 9.0         # luma std below this (and not dark) = lens blocked
    min_span_s: float = 1.0          # ignore shorter problems
    not_worn_s: float = 20.0         # no hands + near-zero camera motion for this long


class HandsConfig(BaseModel):
    backend: str = "mediapipe"       # mediapipe | precomputed
    model_path: str = ""             # MediaPipe .task file (Tasks API); empty = legacy bundled model
    # What the tracker looks at. "tiles" = two overlapping square halves of the frame, each with its own
    # tracker; "full" = the whole frame; "tiles+full" = all three. The detector shrinks its input to a small
    # square, so in a wide frame hands get tiny: on our samples tiles raised frames-with-a-hand from
    # 54/28/23% to 61/47/41% (garment/packing/retail) with keypoints landing on skin as often, for 1.7x the time.
    views: str = "tiles"
    merge_dist: float = 0.08         # detections whose wrists are closer than this (image heights) are one hand
    min_confidence: float = 0.5
    swap_handedness: bool = False    # checked on real egocentric footage: the Tasks API labels are right as given
    min_hand_area_frac: float = 0.0  # drop hands whose keypoint box is smaller than this share of the image (bystanders)
    max_gap_s: float = 0.3          # gaps up to this are interpolated and flagged
    link_speed: float = 3.0          # a hand moves at most this fast (image heights / s) between sightings of one track
    min_track_s: float = 0.3         # shorter isolated detections are dropped as flicker
    precomputed_path: str = ""       # parquet/json with clip_id, t_s, left/right keypoints


class EventsConfig(BaseModel):
    smooth_s: float = 0.25
    aperture_window_s: float = 0.2
    aperture_delta: float = 0.22     # change in normalised aperture that counts as grasp/release
    move_speed: float = 0.35         # hand speed (image heights / s) that counts as moving
    still_speed: float = 0.12
    min_bout_s: float = 0.25
    nms_s: float = 0.4


class SegmentConfig(BaseModel):
    require_hands: bool = True       # False = annotate all usable footage, tracked hands or not
    idle_gap_s: float = 2.0          # no hands for this long splits activity chunks
    max_chunk_s: float = 60.0        # one VLM call covers at most this much video
    min_segment_s: float = 0.4
    max_segment_s: float = 30.0


class RefineConfig(BaseModel):
    enabled: bool = True             # only matters when analysis_fps is below the video's rate: re-measure each used boundary at full rate
    window_s: float = 0.6            # frames re-tracked on each side of a boundary
    max_shift_s: float = 0.3         # a boundary moves at most this far; otherwise it is kept and flagged


class SlamConfig(BaseModel):
    enabled: bool = False            # run inside `egoannot run`; `egoannot slam` runs it on demand either way
    fps: float = 10.0                # frames per second used for SLAM
    width: int = 640                 # frames are resized to this width
    intrinsics_path: str = "auto"    # camera JSON; "auto" looks for camera_intrinsics.json beside the video
    focal_guess: float = 0.75        # focal length as a share of image width when no intrinsics are found
    max_features: int = 400
    min_features: int = 250          # detect new corners when fewer than this are being tracked
    init_parallax_px: float = 20.0   # median movement between the two views that start a map
    min_init_points: int = 60
    max_init_frames: int = 30        # give up on a starting view after this many frames and try a newer one
    # Placing points needs the camera to move sideways, not just turn. On real workstation footage these
    # stricter settings located 98% of frames instead of 93% and cut the reprojection error from 10.7 to 6.9 px.
    min_angle_deg: float = 2.0       # rays must cross at least this steeply for a point to be placed
    min_init_angle_deg: float = 2.0  # the starting map's points must cross this steeply on median (0 = off)
    cull_px: float = 3.0             # after refinement, drop points seen this far from where the map puts them
    min_tracked: int = 25            # map points a frame must see to be located
    max_lost_frames: int = 3         # this many unlocated frames in a row start a new map
    kf_max_frames: int = 8           # a keyframe at least this often
    kf_track_ratio: float = 0.7      # ... or when the frame sees this share of the last keyframe's points
    kf_parallax_px: float = 18.0     # ... or when the view has shifted this far
    ba_window: int = 7               # keyframes refined together
    ba_iters: int = 10
    max_reproj_px: float = 3.0
    max_point_distance: float = 100.0  # in map units (one unit = median depth at the start)
    hand_margin: float = 1.3         # mask around each hand, as a share of its size
    scale_from_hands: bool = True    # estimate metric scale from the wearer's hand size
    min_scale_samples: int = 30
    max_scale_spread: float = 0.35   # use the hand-size scale only when its samples agree this well (IQR / median)


class SheetConfig(BaseModel):
    fps: float = 2.0
    tile_px: int = 224
    cols: int = 4
    rows: int = 5
    jpeg_quality: int = 80
    draw_hands: bool = True
    draw_candidates: bool = True


class ModelPrice(BaseModel):
    input_per_mtok: float
    output_per_mtok: float


class VLMConfig(BaseModel):
    provider: str = "gemini"         # gemini | anthropic | mock | none
    bulk_model: str = "gemini-3.5-flash"   # best published score on subtask segmentation (WGO-Bench)
    strong_provider: str = ""        # empty = same as provider; "anthropic" gives a cross-family second opinion
    strong_model: str = "gemini-3.5-flash"  # same model, richer input: dense frames + neighbours + measured evidence
    thinking_level: str = ""         # Gemini only: "low" cuts reasoning tokens (most of the bill). Unset = model default
    max_output_tokens: int = 8000
    request_timeout_s: float = 120.0  # a stalled call fails the segment to review instead of hanging the batch
    max_requests: int = 0            # 0 = no limit; N = optional calls (grounding, second opinions) stop after N live requests; -1 = optional calls from cache only
    min_interval_s: float = 0.0      # pause between live requests; 13 keeps a free-tier key under 5 requests a minute
    max_retries: int = 2             # for timeouts, rate limits and server errors only
    retry_backoff_s: float = 2.0
    overload_backoff_s: float = 30.0  # first wait after a "503 high demand" reply; doubles each retry
    batch_discount: float = 1.0      # set 0.5 when running through a batch API
    cache_dir: str = ".cache/vlm"
    # USD per million tokens. Edit to match your contract; used only for the cost ledger.
    prices: dict[str, ModelPrice] = Field(default_factory=lambda: {
        "gemini-3.5-flash": ModelPrice(input_per_mtok=1.50, output_per_mtok=9.00),  # third-party quotes disagree; this is the higher one
        "gemini-3.8-flash": ModelPrice(input_per_mtok=0.75, output_per_mtok=3.75),
        "gemini-3.5-flash-lite": ModelPrice(input_per_mtok=0.30, output_per_mtok=2.50),
        "claude-haiku-5-5": ModelPrice(input_per_mtok=0.10, output_per_mtok=0.50),
        "claude-opus-5-5": ModelPrice(input_per_mtok=4.0, output_per_mtok=20.0),
        "mock": ModelPrice(input_per_mtok=0.0, output_per_mtok=0.0),
    })


class VerifyConfig(BaseModel):
    min_hand_visible_frac: float = 0.4
    event_slack_s: float = 0.75
    max_unusable_frac: float = 0.2
    review_below: float = 0.6
    ground_hands: bool = False       # ask Gemini to locate a hand the tracker missed. Off by default: on real footage about half its hand boxes were off the hand
    ground_frames: int = 3
    ground_width: int = 768
    escalate: bool = True
    max_instruction_words: int = 14


class Config(BaseModel):
    # Frames measured per second (capped at the video's own rate). 30 = every frame of ordinary video:
    # boundaries are then frame-exact with no second pass, and the tracker holds on to hands it would
    # lose at 10. Costs about 1.5x the time of 10.
    analysis_fps: float = 30.0
    analysis_width: int = 640
    max_clip_s: float = 0.0          # 0 = whole file; otherwise only the first N seconds are processed
    qc: QCConfig = Field(default_factory=QCConfig)
    hands: HandsConfig = Field(default_factory=HandsConfig)
    events: EventsConfig = Field(default_factory=EventsConfig)
    segment: SegmentConfig = Field(default_factory=SegmentConfig)
    refine: RefineConfig = Field(default_factory=RefineConfig)
    slam: SlamConfig = Field(default_factory=SlamConfig)
    sheet: SheetConfig = Field(default_factory=SheetConfig)
    vlm: VLMConfig = Field(default_factory=VLMConfig)
    verify: VerifyConfig = Field(default_factory=VerifyConfig)


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> Config:
    data: dict = {}
    if path:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    for dotted, value in (overrides or {}).items():
        node = data
        keys = dotted.split(".")
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = value
    return Config.model_validate(data)

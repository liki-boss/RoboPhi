"""Canonical annotation schema. Every layer the pipeline emits is defined here.

Layers (cheapest first):
  L0 quality      UnusableSpan            deterministic CV
  L1 ego-motion   EgoMotion arrays        deterministic CV
  L2 hands        HandTracks arrays       hand-pose backend (MediaPipe / precomputed)
  L3 events       BoundaryCandidate       deterministic kinematics
  L4 segments     Segment (+ Slots)       VLM picks among L3 candidates, then labels
  L5 hand actions HandAction              VLM, per hand, closed taxonomy
  L6 scene/task   Scene                   VLM, one call per clip
  L7 trust        Check, confidence       deterministic cross-check of L4-L6 against L0-L3
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel, Field

PIPELINE_VERSION = "0.2.0"

UnusableReason = Literal["dark", "blur", "frozen", "blocked", "not_worn"]
Side = Literal["left", "right"]
SIDES: tuple[Side, Side] = ("left", "right")

# Closed per-hand verb taxonomy. "idle" = visible but not acting, "absent" = out of view.
HAND_VERBS = [
    "reach", "grasp", "pinch", "lift", "hold", "move", "place", "insert", "push", "pull",
    "rotate", "open", "close", "press", "pour", "wipe", "cut", "use_tool", "release",
    "idle", "absent", "other",
]
GRASP_VERBS = {"grasp", "pinch", "lift", "pick", "take", "grab"}
RELEASE_VERBS = {"release", "place", "insert", "put", "drop", "pour"}

CandidateKind = Literal["grasp", "release", "hand_enter", "hand_exit", "motion_start", "motion_stop"]
BoundarySource = Literal["kinematic", "chunk_edge", "vlm_free", "fallback", "human"]  # human = moved by a reviewer
# "frame" = re-measured at the video's own frame rate; "kept" = measured at the analysis rate only
# (the event did not reappear when re-measured); "" = not a measured hand event
BoundarySnap = Literal["", "frame", "kept"]


class ClipMeta(BaseModel):
    clip_id: str
    path: str
    duration_s: float
    fps: float
    width: int
    height: int
    n_frames: int
    analysis_fps: float


class UnusableSpan(BaseModel):
    start_s: float
    end_s: float
    reason: UnusableReason


class BoundaryCandidate(BaseModel):
    id: str  # "B12"
    t_s: float
    kind: CandidateKind
    hand: Optional[Side] = None
    strength: float = 0.0


class Slots(BaseModel):
    """Structured form of the instruction. Target and state change are the slots VLMs
    get wrong most often, so they are stored separately and checked separately."""
    verb: str = ""
    object: str = ""
    tool: str = ""
    target: str = ""
    state_change: str = ""


class HandAction(BaseModel):
    side: Side
    verb: str = "absent"
    object: str = ""


class Check(BaseModel):
    name: str
    status: Literal["pass", "warn", "fail"]
    detail: str = ""


class FrameGrounding(BaseModel):
    """Where the wearer's hands and the manipulated object are in one frame.
    Boxes are [x0, y0, x1, y1], image-normalised; None when not visible."""
    t_s: float
    left_hand: Optional[list[float]] = None
    right_hand: Optional[list[float]] = None
    object_name: str = ""
    object_box: Optional[list[float]] = None


class Segment(BaseModel):
    segment_id: str
    start_s: float
    end_s: float
    start_frame: int = -1            # video frame index of the first frame of the step
    end_frame: int = -1              # video frame index one past the last frame of the step
    start_snap: BoundarySnap = ""
    end_snap: BoundarySnap = ""
    instruction: str = ""
    slots: Slots = Field(default_factory=Slots)
    hand_actions: list[HandAction] = Field(default_factory=list)
    start_boundary: str = ""
    end_boundary: str = ""
    boundary_source: BoundarySource = "kinematic"
    model_confidence: float = 0.0
    confidence: float = 0.0
    checks: list[Check] = Field(default_factory=list)
    needs_review: bool = True
    labeler_model: str = ""
    escalated: bool = False
    grounding: list[FrameGrounding] = Field(default_factory=list)
    grounding_model: str = ""


class Scene(BaseModel):
    environment: str = ""
    venue: str = ""
    task: str = ""
    description: str = ""
    objects: list[str] = Field(default_factory=list)
    pii_flags: list[str] = Field(default_factory=list)


class CostEntry(BaseModel):
    stage: str
    model: str
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    usd: float = 0.0
    cached_calls: int = 0


class EpisodeAnnotation(BaseModel):
    pipeline_version: str = PIPELINE_VERSION
    meta: ClipMeta
    unusable: list[UnusableSpan] = Field(default_factory=list)
    candidates: list[BoundaryCandidate] = Field(default_factory=list)
    segments: list[Segment] = Field(default_factory=list)
    scene: Scene = Field(default_factory=Scene)
    hand_backend: str = ""
    stats: dict = Field(default_factory=dict)
    cost: list[CostEntry] = Field(default_factory=list)


@dataclass
class HandTracks:
    """Per-frame hand keypoints on the analysis timeline. NaN where a hand is missing.

    kp:   side -> (N, 21, 2) image-normalised x,y in [0,1]
    kp3d: side -> (N, 21, 3) wrist-relative metres (approximate) or None
    conf: side -> (N,) detector confidence, 0 where missing
    interp: side -> (N,) True where the sample was gap-filled, not observed
    """
    t: np.ndarray
    kp: dict[str, np.ndarray]
    conf: dict[str, np.ndarray]
    kp3d: dict[str, Optional[np.ndarray]] = field(default_factory=dict)
    interp: dict[str, np.ndarray] = field(default_factory=dict)

    @classmethod
    def empty(cls, t: np.ndarray) -> "HandTracks":
        n = len(t)
        return cls(
            t=np.asarray(t, dtype=float),
            kp={s: np.full((n, 21, 2), np.nan) for s in SIDES},
            conf={s: np.zeros(n) for s in SIDES},
            kp3d={s: None for s in SIDES},
            interp={s: np.zeros(n, dtype=bool) for s in SIDES},
        )

    def visible(self, side: str) -> np.ndarray:
        return ~np.isnan(self.kp[side][:, 0, 0])


@dataclass
class EgoMotion:
    """Frame-to-frame camera motion on the analysis timeline (index i = motion from i-1 to i).

    A[i] (2x3) maps a height-normalised point at frame i-1 to where the *static scene*
    would put it at frame i. speed is image-heights per second.
    """
    t: np.ndarray
    A: np.ndarray
    speed: np.ndarray
    valid: np.ndarray

"""L4-L6: segments, per-hand actions and scene, produced by a VLM under tight constraints.

The model never writes a timestamp from scratch. It picks segment boundaries by id from
the kinematic candidates measured in events.py, and everything it returns is validated
here before it is accepted. Anything that fails validation is dropped or repaired, and
if nothing usable comes back the chunk falls back to model-free cuts flagged for review.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from .config import Config
from .events import Chunk, fallback_boundaries
from .schema import HAND_VERBS, BoundaryCandidate, ClipMeta, HandAction, HandTracks, Scene, Segment, Slots
from .sheets import build_sheets, sample_times
from .vlm import VLMRunner

KIND_TEXT = {
    "grasp": "hand closes (possible grasp)", "release": "hand opens (possible release)",
    "hand_enter": "hand enters view", "hand_exit": "hand leaves view",
    "motion_start": "hand starts moving", "motion_stop": "hand comes to rest",
}


class SegOut(BaseModel):
    start: str = Field(description="Boundary id where the step starts: S, a B-id, or T:<seconds> only if no id fits")
    end: str = Field(description="Boundary id where the step ends: a B-id, E, or T:<seconds> only if no id fits")
    instruction: str = Field(description="Imperative phrase for the completed step, e.g. 'place the bracket on the jig'")
    verb: str
    object: str = Field(description="The main object acted on")
    tool: str = Field(description="Tool used, or empty string")
    target: str = Field(description="Destination, surface or direction, or empty string")
    state_change: str = Field(description="What is different afterwards, or empty string")
    left_verb: str = Field(description="One of the allowed hand verbs")
    left_object: str
    right_verb: str = Field(description="One of the allowed hand verbs")
    right_object: str
    confidence: float = Field(description="0 to 1: how sure you are this step and its label are right")


class ChunkOut(BaseModel):
    segments: list[SegOut]


class SceneOut(BaseModel):
    environment: str = Field(description="Broad setting, e.g. 'metal fabrication workshop'")
    venue: str = Field(description="Specific workstation or area")
    task: str = Field(description="The overall task being done, one short imperative phrase")
    description: str = Field(description="Two sentences on what the wearer is doing and with what")
    objects: list[str] = Field(description="Objects and tools the hands interact with")
    pii_flags: list[str] = Field(description="Any of: face, screen, document, id_card, license_plate. Empty if none visible")


class RelabelOut(BaseModel):
    is_manipulation: bool = Field(description="False if no completed manipulation step happens in the current segment")
    instruction: str
    verb: str
    object: str
    tool: str
    target: str
    state_change: str
    left_verb: str
    left_object: str
    right_verb: str
    right_object: str
    confidence: float


SYSTEM = f"""You annotate first-person (head-mounted camera) video of a person doing manual work, to train robots.

The images are contact sheets: small video frames in time order, left to right then top to bottom. \
Each tile shows its timestamp in seconds. Where the hands were tracked, a blue dot marked L sits on the \
wearer's left wrist and an orange dot marked R on the right wrist. Trust those markers over your own \
impression of which hand is which.

A step is one completed manipulation event: something is picked up, put down, moved, opened, closed, \
inserted, or changed with a tool. Do not make separate steps for reaching toward an object, adjusting a \
grip, pulling the hand back, or hesitating; those belong to the step they serve. Leave out time where \
nothing is being manipulated.

Write each instruction as a short imperative phrase a robot could be given, naming the real object and \
where it goes ("insert the screw into the top-left hole"), never describing the person ("the worker picks...").
If you cannot tell what an object is, say what it looks like rather than guessing a specific name.

Allowed hand verbs: {", ".join(HAND_VERBS)}. Use "idle" for a visible hand that is not acting and \
"absent" for a hand that is out of view."""


def _hand_verb(v: str) -> str:
    v = v.strip().lower().replace(" ", "_")
    return v if v in HAND_VERBS else "other"


def _fill_label(seg: Segment, out, model: str) -> None:
    seg.instruction = out.instruction.strip()
    seg.slots = Slots(verb=out.verb.strip().lower(), object=out.object.strip(), tool=out.tool.strip(),
                      target=out.target.strip(), state_change=out.state_change.strip())
    seg.hand_actions = [
        HandAction(side="left", verb=_hand_verb(out.left_verb), object=out.left_object.strip()),
        HandAction(side="right", verb=_hand_verb(out.right_verb), object=out.right_object.strip()),
    ]
    seg.model_confidence = float(min(1.0, max(0.0, out.confidence)))
    seg.labeler_model = model


def describe_scene(runner: VLMRunner, meta: ClipMeta, usable: list[tuple[float, float]], cfg: Config) -> Scene:
    total = sum(e - s for s, e in usable)
    if total <= 0:
        return Scene()
    n = cfg.sheet.cols * cfg.sheet.rows
    times: list[float] = []
    for s, e in usable:  # spread tiles over usable footage in proportion to its length
        times += sample_times(s, e, fps=1.0, max_tiles=max(1, int(round(n * (e - s) / total))))
    sheets = build_sheets(meta, times[:n], None, [], cfg.sheet)
    if not sheets:
        return Scene()
    res = runner.call("scene", cfg.vlm.bulk_model, SYSTEM,
                      "These tiles are spread across one whole recording. Describe the setting and the overall task.",
                      sheets[:1], SceneOut)
    return Scene(**res.data.model_dump()) if res.data else Scene()


def _resolve(token: str, chunk: Chunk, by_id: dict[str, BoundaryCandidate]) -> tuple[float | None, str]:
    token = token.strip()
    key = token.upper()
    if key == "S":
        return chunk.start_s, "chunk_edge"
    if key == "E":
        return chunk.end_s, "chunk_edge"
    if key in by_id:
        return by_id[key].t_s, "kinematic"
    try:
        t = float(key.removeprefix("T:").removesuffix("S"))
    except ValueError:
        return None, ""
    if not (chunk.start_s - 1e-6 <= t <= chunk.end_s + 1e-6):
        return None, ""
    near = min(by_id.values(), key=lambda c: abs(c.t_s - t), default=None)
    if near is not None and abs(near.t_s - t) <= 0.5:  # the model named a time; a measured event is right there
        return near.t_s, "kinematic"
    return min(max(t, chunk.start_s), chunk.end_s), "vlm_free"


def segment_chunk(runner: VLMRunner | None, meta: ClipMeta, chunk: Chunk, tracks: HandTracks,
                  task: str, cfg: Config, prefix: str) -> tuple[list[Segment], list[str]]:
    """Segment and label one activity chunk. Returns (segments, notes on anything rejected)."""
    notes: list[str] = []
    by_id = {c.id: c for c in chunk.candidates}

    def fallback(reason: str) -> list[Segment]:
        notes.append(reason)
        cuts = fallback_boundaries(chunk, cfg.segment.min_segment_s)
        return [Segment(segment_id=f"{prefix}{i:03d}", start_s=round(a, 3), end_s=round(b, 3),
                        boundary_source="fallback") for i, (a, b) in enumerate(zip(cuts, cuts[1:]))]

    if runner is None:
        return fallback("no VLM configured: model-free boundaries, unlabeled"), notes

    times = sample_times(chunk.start_s, chunk.end_s, cfg.sheet.fps)
    sheets = build_sheets(meta, times, tracks, chunk.candidates, cfg.sheet)
    if not sheets:
        return fallback("could not render frames for this chunk"), notes

    lines = [f"S = {chunk.start_s:.1f}s (start of this stretch)"]
    lines += [f"{c.id} = {c.t_s:.1f}s {c.hand or ''} {KIND_TEXT[c.kind]}".replace("  ", " ") for c in chunk.candidates]
    lines.append(f"E = {chunk.end_s:.1f}s (end of this stretch)")
    prompt = (
        f"Overall task: {task or 'unknown'}\n"
        f"This stretch runs from {chunk.start_s:.1f}s to {chunk.end_s:.1f}s at {cfg.sheet.fps:g} tiles per second.\n\n"
        "Measured hand events you can use as step boundaries (a yellow-tagged tile is the first tile after one):\n"
        + "\n".join(lines) + "\n\n"
        "List the completed manipulation steps in this stretch in time order. Give each step's start and end "
        "as boundary ids from the list above. The measured events are far more precise than the tile "
        "timestamps, so use an id whenever one is within about half a second of where the step starts or "
        "ends; write T:<seconds> only when no id is close. Most events are not step boundaries: one step "
        "usually spans several of them. Steps must not overlap."
    )
    res = runner.call("segment", cfg.vlm.bulk_model, SYSTEM, prompt, sheets, ChunkOut)
    if res.data is None:
        return fallback(f"VLM call failed ({res.error}): model-free boundaries, unlabeled"), notes

    proposed = []
    for out in res.data.segments:
        (start, s_src), (end, e_src) = _resolve(out.start, chunk, by_id), _resolve(out.end, chunk, by_id)
        if start is None or end is None:
            notes.append(f"dropped step with unknown boundary ({out.start!r} -> {out.end!r}): {out.instruction!r}")
            continue
        proposed.append((start, end, s_src, e_src, out))
    proposed.sort(key=lambda p: (p[0], p[1]))

    segments: list[Segment] = []
    last_end, last_src = chunk.start_s, "chunk_edge"
    for start, end, s_src, e_src, out in proposed:
        if start < last_end - 1e-6:
            notes.append(f"trimmed overlap at {start:.2f}s: {out.instruction!r}")
            start, s_src = last_end, last_src  # this step now starts where the previous one ended
        if end - start < cfg.segment.min_segment_s:
            notes.append(f"dropped step shorter than {cfg.segment.min_segment_s}s: {out.instruction!r}")
            continue
        seg = Segment(
            segment_id=f"{prefix}{len(segments):03d}", start_s=round(start, 3), end_s=round(end, 3),
            start_boundary=out.start.strip(), end_boundary=out.end.strip(),
            boundary_source="vlm_free" if "vlm_free" in (s_src, e_src) else "kinematic",
        )
        _fill_label(seg, out, cfg.vlm.bulk_model)
        segments.append(seg)
        last_end, last_src = end, e_src
    if not segments:
        if res.data.segments:
            return fallback("every step the VLM returned was invalid: model-free boundaries, unlabeled"), notes
        notes.append("VLM found no manipulation in this stretch")
    return segments, notes


def relabel(runner: VLMRunner, strong_model: str, meta: ClipMeta, seg: Segment, prev: Segment | None,
            nxt: Segment | None, tracks: HandTracks, evidence: str, cfg: Config) -> bool | None:
    """Second opinion from the strong model on a segment that failed verification.

    Shows the segment at higher temporal density with its neighbours for context, plus what
    the deterministic layers measured. Returns False if the model says nothing happens here,
    True if the label was (re)confirmed or corrected, None if the call failed.
    """
    images: list[bytes] = []
    layout = []
    for name, s, tiles in (("previous", prev, 5), ("current", seg, 8), ("next", nxt, 5)):
        if s is None:
            continue
        sheet = build_sheets(meta, sample_times(s.start_s, s.end_s, fps=8.0, max_tiles=tiles), tracks, [],
                             cfg.sheet.model_copy(update={"cols": tiles, "rows": 1, "tile_px": 320 if name == "current" else 224}))
        if sheet:
            images.append(sheet[0])
            layout.append(f"image {len(images)}: {name} step, {s.start_s:.1f}s to {s.end_s:.1f}s"
                          + (f", labelled {s.instruction!r}" if name != "current" and s.instruction else ""))
    if not images:
        return None
    prompt = (
        "A first-pass labeller annotated the CURRENT step below and an automatic check disagreed with it.\n"
        + "\n".join(layout) + "\n\n"
        f"First-pass label for the current step: {seg.instruction!r}\n"
        f"  verb={seg.slots.verb!r} object={seg.slots.object!r} tool={seg.slots.tool!r} "
        f"target={seg.slots.target!r} state_change={seg.slots.state_change!r}\n"
        f"  hands: " + ", ".join(f"{h.side}={h.verb}({h.object})" for h in seg.hand_actions) + "\n\n"
        f"What was measured from hand tracking during the current step:\n{evidence}\n\n"
        "Look at the current step and decide what actually happens in it. Keep the first-pass label where it "
        "is right, fix what is wrong (most often the wrong hand, the wrong object, or the wrong destination), "
        "and label only the current step, not its neighbours. If no manipulation step is completed in it, "
        "set is_manipulation to false."
    )
    res = runner.call("relabel", strong_model, SYSTEM, prompt, images, RelabelOut, optional=True)
    if res.data is None:
        return None
    if not res.data.is_manipulation:
        return False
    _fill_label(seg, res.data, strong_model)
    seg.escalated = True
    return True


class FrameOut(BaseModel):
    left_hand_visible: bool = Field(description="True only if the CAMERA WEARER's own left hand is in this frame")
    left_hand_box: list[int] = Field(description="[ymin, xmin, ymax, xmax] on a 0-1000 scale, or [] if not visible")
    right_hand_visible: bool = Field(description="True only if the CAMERA WEARER's own right hand is in this frame")
    right_hand_box: list[int] = Field(description="[ymin, xmin, ymax, xmax] on a 0-1000 scale, or [] if not visible")
    object_name: str = Field(description="The object being manipulated, or empty string")
    object_box: list[int] = Field(description="[ymin, xmin, ymax, xmax] on a 0-1000 scale, or [] if none")


class GroundOut(BaseModel):
    frames: list[FrameOut]


def _box(raw: list[int], min_area: float = 0.0, max_area: float = 1.0) -> list[float] | None:
    """Gemini box [ymin, xmin, ymax, xmax] on 0-1000 -> [x0, y0, x1, y1] on 0-1, or None if malformed."""
    if len(raw) != 4 or any(not (0 <= v <= 1000) for v in raw):
        return None
    y0, x0, y1, x1 = (v / 1000 for v in raw)
    area = (x1 - x0) * (y1 - y0)
    if x1 <= x0 or y1 <= y0 or not (min_area <= area <= max_area):
        return None
    return [round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)]


def ground_segment(runner: VLMRunner, model: str, meta: ClipMeta, seg: Segment, cfg: Config) -> bool:
    """Ask Gemini where the wearer's hands and the manipulated object are in a few full frames.

    Used when the hand tracker did not see a hand the label names. It is a second, independent
    look (single frames at higher resolution, a pointing task) and it also yields object boxes,
    which the tracker cannot give. Returns False if the call failed.
    """
    import cv2

    from .privacy import blur_outgoing
    from .schema import FrameGrounding
    from .video import frames_at

    times = sample_times(seg.start_s, seg.end_s, fps=100.0, max_tiles=cfg.verify.ground_frames)
    frames = frames_at(meta, times, cfg.verify.ground_width)
    times = [t for t in times if t in frames]
    images = []
    for t in times:
        ok, buf = cv2.imencode(".jpg", blur_outgoing(meta, t, frames[t]), [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            images.append(buf.tobytes())
    if not images or len(images) != len(times):
        return False
    prompt = (
        f"These {len(images)} frames come from one step of a first-person video, labelled {seg.instruction!r}.\n"
        "For each frame, in order, locate the camera wearer's own left hand, their own right hand, and the object "
        "being manipulated. The wearer's hands enter from the bottom or sides of the frame, attached to arms that "
        "lead back toward the camera. Hands of other people in the scene do not count: mark them not visible. "
        "A hand that is partly hidden by the object it holds still counts as visible. "
        f"Return exactly {len(images)} entries."
    )
    res = runner.call("ground", model, SYSTEM, prompt, images, GroundOut, optional=True)
    if res.data is None or len(res.data.frames) != len(times):
        return False
    seg.grounding = [
        FrameGrounding(
            t_s=t,
            # a box under 0.4% of the frame is a bystander or noise; over 70% is not a hand
            left_hand=_box(f.left_hand_box, 0.004, 0.7) if f.left_hand_visible else None,
            right_hand=_box(f.right_hand_box, 0.004, 0.7) if f.right_hand_visible else None,
            object_name=f.object_name.strip(), object_box=_box(f.object_box),
        ) for t, f in zip(times, res.data.frames)]
    seg.grounding_model = model
    return True

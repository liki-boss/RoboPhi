"""L7 trust layer: every claim a VLM makes is checked against what was measured.

A label is only as good as the check that would have caught it being wrong. The VLM says
"right hand picks up the bracket"; the hand tracker knows whether the right hand was in
view, whether it moved, and whether it closed. Disagreement lowers confidence and routes
the segment to the strong model, then to a human. Agreement is what lets the rest ship
without anyone looking at it.
"""
from __future__ import annotations

import numpy as np

from .config import Config
from .events import HandSignals
from .schema import GRASP_VERBS, RELEASE_VERBS, SIDES, BoundaryCandidate, Check, HandTracks, Segment, UnusableSpan

PERSON_OPENERS = ("the person", "the worker", "the wearer", "the user", "someone", "a person", "he ", "she ", "they ", "the man", "the woman")
NOT_ACTING = ("idle", "absent")


def _window(t: np.ndarray, start: float, end: float) -> np.ndarray:
    return (t >= start) & (t < end)


def hand_evidence(seg: Segment, tracks: HandTracks, signals: dict[str, HandSignals],
                  events: list[BoundaryCandidate], slack: float) -> dict[str, dict]:
    """What the deterministic layers measured for each hand during a segment."""
    w = _window(tracks.t, seg.start_s, seg.end_s)
    dt = float(np.median(np.diff(tracks.t))) if len(tracks.t) > 1 else 0.1
    out = {}
    for s in SIDES:
        vis = tracks.visible(s)[w]
        speed = signals[s].speed[w]
        near = [e for e in events if e.hand == s and seg.start_s - slack <= e.t_s <= seg.end_s + slack]
        out[s] = {
            "visible_frac": float(vis.mean()) if len(vis) else 0.0,
            "path": float(np.nansum(speed) * dt) if len(speed) else 0.0,  # image heights travelled
            "grasps": [round(e.t_s, 2) for e in near if e.kind == "grasp"],
            "releases": [round(e.t_s, 2) for e in near if e.kind == "release"],
        }
    return out


def evidence_text(ev: dict[str, dict]) -> str:
    lines = []
    for s in SIDES:
        e = ev[s]
        lines.append(
            f"- {s} hand: in view {e['visible_frac']:.0%} of the step, travelled {e['path']:.2f} image heights, "
            f"closed at {e['grasps'] or 'no time'}, opened at {e['releases'] or 'no time'}")
    return "\n".join(lines)


def verify_segment(seg: Segment, tracks: HandTracks, signals: dict[str, HandSignals],
                   events: list[BoundaryCandidate], unusable: list[UnusableSpan], cfg: Config) -> dict[str, dict]:
    """Run all checks on a segment in place: sets checks, confidence, needs_review. Returns the evidence."""
    v = cfg.verify
    checks: list[Check] = []
    dur = seg.end_s - seg.start_s
    ev = hand_evidence(seg, tracks, signals, events, v.event_slack_s)

    def add(name: str, status: str, detail: str = "") -> None:
        checks.append(Check(name=name, status=status, detail=detail))

    # 1. the footage itself
    bad = sum(max(0.0, min(seg.end_s, u.end_s) - max(seg.start_s, u.start_s)) for u in unusable)
    frac = bad / dur if dur > 0 else 1.0
    add("usable_footage", "fail" if frac > v.max_unusable_frac else "pass",
        f"{frac:.0%} of the step overlaps unusable footage" if frac > 0 else "")

    # 2. duration and boundary provenance
    if dur < cfg.segment.min_segment_s:
        add("duration", "fail", f"{dur:.2f}s is shorter than the minimum")
    elif dur > cfg.segment.max_segment_s:
        add("duration", "warn", f"{dur:.1f}s is unusually long for one step")
    else:
        add("duration", "pass")
    if seg.boundary_source == "vlm_free":
        add("boundary_measured", "warn", "a boundary was written by the model, not snapped to a measured hand event")
    elif seg.boundary_source == "fallback":
        add("boundary_measured", "warn", "model-free boundaries")
    else:
        add("boundary_measured", "pass")

    if "kept" in (seg.start_snap, seg.end_snap):
        add("boundary_frame", "warn", "a boundary's hand event did not reappear when re-measured at full frame rate")
    elif "frame" in (seg.start_snap, seg.end_snap):
        add("boundary_frame", "pass")

    # 3. label form
    words = seg.instruction.split()
    if not words:
        add("label_form", "fail", "no instruction")
    elif seg.instruction.lower().startswith(PERSON_OPENERS):
        add("label_form", "warn", "describes the person instead of giving an instruction")
    elif len(words) > v.max_instruction_words:
        add("label_form", "warn", f"{len(words)} words")
    elif not seg.slots.verb or not seg.slots.object:
        add("label_form", "warn", "verb or object slot is empty")
    else:
        add("label_form", "pass")

    if words:
        claimed = {h.side: h.verb for h in seg.hand_actions}
        acting = [s for s in SIDES if claimed.get(s, "absent") not in NOT_ACTING]

        # 4. a hand said to be acting must be in view; a hand said to be absent must not be
        problems, status = [], "pass"
        for s in SIDES:
            verb, seen = claimed.get(s, "absent"), ev[s]["visible_frac"]
            if verb not in NOT_ACTING and seen < v.min_hand_visible_frac:
                located = sum(getattr(g, f"{s}_hand") is not None for g in seg.grounding)
                if seg.grounding and located * 2 > len(seg.grounding):
                    problems.append(f"{s} hand tracked in only {seen:.0%} of the step, but located by "
                                    f"{seg.grounding_model} in {located} of {len(seg.grounding)} frames")
                    status = "warn" if status == "pass" else status
                else:
                    problems.append(f"{s} hand labelled '{verb}' but tracked in only {seen:.0%} of the step"
                                    + (f" and located in {located} of {len(seg.grounding)} frames" if seg.grounding else ""))
                    status = "fail"
            elif verb == "absent" and seen > 0.8:
                problems.append(f"{s} hand labelled absent but tracked in {seen:.0%} of the step")
                status = "warn" if status == "pass" else status
        add("hand_presence", status, "; ".join(problems))

        # 5. some hand must be doing the step
        add("acting_hand", "pass" if acting else "warn", "" if acting else "no hand is labelled as acting")

        # 6. left/right swap: the hand labelled idle moved far more than the one labelled acting
        if len(acting) == 1:
            a, other = acting[0], ("left" if acting[0] == "right" else "right")
            if ev[other]["visible_frac"] > 0.5 and ev[other]["path"] > 3 * max(ev[a]["path"], 0.02):
                add("hand_assignment", "warn",
                    f"{other} hand moved {ev[other]['path']:.2f} vs {ev[a]['path']:.2f} for the {a} hand labelled as acting")
            else:
                add("hand_assignment", "pass")

        # 7. pick-up / put-down steps should coincide with a hand closing / opening
        verbs = {seg.slots.verb.split()[0] if seg.slots.verb else ""} | {claimed.get(s, "") for s in acting}
        pool = acting or list(SIDES)
        if verbs & GRASP_VERBS and not any(ev[s]["grasps"] for s in pool):
            add("grasp_evidence", "warn", "labelled as a pick-up but no hand was measured closing")
        elif verbs & RELEASE_VERBS and not any(ev[s]["releases"] for s in pool):
            add("grasp_evidence", "warn", "labelled as a put-down but no hand was measured opening")
        else:
            add("grasp_evidence", "pass")

        # 8. the model's own doubt
        add("model_confidence", "warn" if seg.model_confidence < 0.5 else "pass",
            f"model reported {seg.model_confidence:.2f}" if seg.model_confidence < 0.5 else "")

    fails = sum(c.status == "fail" for c in checks)
    warns = sum(c.status == "warn" for c in checks)
    seg.checks = checks
    seg.confidence = round(seg.model_confidence * (0.75 ** warns) * (0.3 ** fails), 3)
    seg.needs_review = fails > 0 or seg.confidence < v.review_below
    return ev

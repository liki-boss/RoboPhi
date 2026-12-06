"""Per-hand action lanes: what the left hand and the right hand are each doing, on their own timelines.

Each hand's lane is cut only at that hand's measured events (its grasp/release, contact, motion start/stop,
entering/leaving view). The model chooses which of those events start and end each action and describes it;
it never invents a time unless no event is near. Gaps the model leaves are filled deterministically:
"out of view" where the hand was not seen, "idle" where it was seen but not acting. Every model action is
checked against what was measured for that hand; a failed check goes to the strong model (budget-aware).

Lane items carry a phrase for people ("picking up the cylinder from the tray") and a verb from the fixed
list plus the object, for training.
"""
from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from ..annotate import SegOut
from ..schema import GRASP_VERBS, HAND_VERBS, RELEASE_VERBS, Check
from ..sheets import build_sheets, sample_times
from .hands3d import NONE

ACTING_EXEMPT = {"idle", "absent", "hold", "other"}
GRASPING = set(GRASP_VERBS)
RELEASING = set(RELEASE_VERBS)
START_KINDS = {"grasp", "contact_start", "motion_start", "hand_enter"}
END_KINDS = {"release", "contact_end", "motion_stop", "hand_exit"}


class HandSegOut(BaseModel):
    start: str = Field(description="Where this hand's action starts: S, one of THIS hand's event ids, or T:<seconds> only if none fits")
    end: str = Field(description="Where it ends: one of THIS hand's event ids, E, or T:<seconds> only if none fits")
    action: str = Field(description="What this hand is doing, present progressive, naming the object: 'picking up the bottle from the shelf'")
    verb: str = Field(description="One of the allowed hand verbs")
    object: str = Field(description="The object this hand acts on, or empty string")
    confidence: float = Field(description="0 to 1: how sure you are")
    alternatives: list[str] = Field(default_factory=list, description=(
        "Up to 2 other readings you weighed for this action, each as 'verb | object | phrase', most likely first; "
        "empty if you are sure"))


class StereoChunkOut(BaseModel):
    segments: list[SegOut]
    left: list[HandSegOut] = Field(description="The wearer's LEFT hand's actions in time order (may be empty)")
    right: list[HandSegOut] = Field(description="The wearer's RIGHT hand's actions in time order (may be empty)")


class HandRelabelOut(BaseModel):
    visible: bool = Field(description="False if this hand is not in view for most of the span")
    action: str = Field(description="What this hand is doing, present progressive, naming the object")
    verb: str = Field(description="One of the allowed hand verbs")
    object: str
    confidence: float


class HandAction(BaseModel):
    id: str
    hand: str
    start_s: float
    end_s: float
    start_frame: int = -1
    end_frame: int = -1
    start_event: str = ""      # measured event id at the start ("" = chunk edge, fill or free time)
    end_event: str = ""
    start_snap: str = ""       # "frame" = re-measured at full frame rate, "kept" = analysis rate
    end_snap: str = ""
    action: str = ""
    verb: str = "other"
    object: str = ""
    source: str = "vlm"        # vlm | fill | measured
    confidence: float = 0.0
    checks: list[Check] = Field(default_factory=list)
    needs_review: bool = False
    labeler_model: str = ""
    escalated: bool = False
    candidates: list[str] = Field(default_factory=list)   # first-pass readings, 'verb | object | phrase' (the first is the one used)
    judged: bool = False       # chosen among the candidates by the judge (judge.py)
    object_box: list[float] = Field(default_factory=list)   # held object (SAM 2.1), fractions of the left frame
    object_score: float = 0.0
    object_t: float = -1.0     # the frame the box is from
    touch_check: dict = Field(default_factory=dict)          # learned-depth check of a touch edge (verify.py)


def load_lanes(out) -> dict:
    """hand_actions.json, or empty lanes if the router has not run."""
    import json
    from pathlib import Path
    p = Path(out) / "hand_actions.json"
    if not p.exists():
        return {"task": "", "left": [], "right": []}
    return json.loads(p.read_text(encoding="utf-8"))


def action_at(lane: list[dict], t: float) -> dict | None:
    """The lane item covering take time t."""
    for x in lane:
        if x["start_s"] <= t < x["end_s"]:
            return x
    return None


def verb_of(v: str) -> str:
    v = (v or "").strip().lower().replace(" ", "_")
    return v if v in HAND_VERBS else "other"


PROMPT = (
    "\n\nAlso describe each hand on its own. For the wearer's LEFT hand and RIGHT hand separately, list what that "
    "hand is doing over this stretch, in time order, as a phrase in the present progressive that names the object "
    "(\"holding the tongs in the flame\", \"picking up a cylinder from the tray\"). Start and end each hand's "
    "actions only at that hand's own event ids (listed under that hand), or at S / E. Leave out spans where the "
    "hand is out of view or doing nothing; those are filled in automatically. A hand's actions must not overlap. "
    "When you are unsure what a hand is doing or holding, give your other readings in alternatives."
)


def event_lines(events: list[dict], text, metric) -> str:
    out = []
    for hand, title in (("left", "LEFT hand events"), ("right", "RIGHT hand events"), (None, "Head / IMU events (either hand may cause them)")):
        evs = [e for e in events if e["hand"] == hand]
        if evs:
            out.append(f"{title}:")
            out += [f"  {e['id']} = {e['t_s']:.1f}s {text[e['kind']]}{metric(e)}" for e in evs]
    return "\n".join(out)


def _seen(h: dict, hand: str) -> np.ndarray:
    return (h[f"mode_{hand}"] != NONE) | ~np.isnan(h[f"kpL_{hand}"][:, 0, 0]) | ~np.isnan(h[f"kpR_{hand}"][:, 0, 0])


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def fill(a: float, b: float, hand: str, h: dict, sig: dict, p, label_moving: bool = False) -> list[HandAction]:
    """Deterministic lane items for [a, b): out of view / idle (/ moving, unlabelled, when no model ran)."""
    t = h["t"]
    m = (t >= a) & (t < b)
    if b - a < 1e-3:
        return []
    if not m.any():
        return [HandAction(id="", hand=hand, start_s=a, end_s=b, action="out of view", verb="absent", source="fill", confidence=1.0)]
    idx = np.where(m)[0]
    seen = _seen(h, hand)[idx]
    sp = sig.get(f"speed_{hand}")
    moving = (np.nan_to_num(sp[idx]) > p.hand_speed_drop_mm_s) if (sp is not None and label_moving) else np.zeros(len(idx), bool)
    state = np.where(~seen, 0, np.where(moving, 2, 1))
    # tiny runs (one or two samples) are tracker blinks: merge them into the neighbour
    out: list[HandAction] = []
    k = 0
    while k < len(state):
        j = k
        while j < len(state) and state[j] == state[k]:
            j += 1
        s0 = a if k == 0 else float(t[idx[k]])
        s1 = b if j >= len(state) else float(t[idx[j]])
        label = {0: ("out of view", "absent"), 1: ("idle", "idle"), 2: ("moving (unlabelled)", "other")}[int(state[k])]
        if out and (out[-1].action == label[0] or s1 - s0 < 0.4):
            out[-1].end_s = s1
        else:
            out.append(HandAction(id="", hand=hand, start_s=s0, end_s=s1, action=label[0], verb=label[1],
                                  source="fill" if state[k] != 2 else "measured", confidence=1.0 if state[k] != 2 else 0.3,
                                  needs_review=state[k] == 2))
        k = j
    return out


def build_lane(c: dict, hand: str, items: list[HandSegOut], events: list[dict], resolve, h: dict, sig: dict, p,
               model: str, min_s: float = 0.3) -> tuple[list[HandAction], list[str]]:
    """Resolve the model's items for one hand to times, trim overlaps, fill the gaps."""
    notes: list[str] = []
    own = {e["id"]: e for e in events if e["hand"] in (hand, None)}
    proposed = []
    for o in items:
        a, sa = resolve(o.start, own)
        b, sb = resolve(o.end, own)
        if a is None or b is None:
            notes.append(f"{hand}: dropped action with an unknown boundary ({o.start!r} -> {o.end!r})")
            continue
        proposed.append((a, b, o, _event_at(a, sa, own), _event_at(b, sb, own)))
    proposed.sort(key=lambda x: (x[0], x[1]))
    lane: list[HandAction] = []
    last = c["start_s"]
    for a, b, o, ea, eb in proposed:
        if a < last - 1e-6:
            a, ea = last, ""
        if b - a < min_s:
            continue
        if a > last + 1e-6:
            lane += fill(last, a, hand, h, sig, p)
        first = f"{verb_of(o.verb)} | {o.object.strip()} | {o.action.strip()}"
        alts = [a.strip() for a in (o.alternatives or [])[:2] if a and a.strip() and a.strip().lower() != first.lower()]
        lane.append(HandAction(id="", hand=hand, start_s=a, end_s=b, start_event=ea, end_event=eb,
                               action=o.action.strip(), verb=verb_of(o.verb), object=o.object.strip(), source="vlm",
                               confidence=float(min(1.0, max(0.0, o.confidence))), labeler_model=model,
                               candidates=[first] + alts))
        last = b
    if last < c["end_s"] - 1e-6:
        lane += fill(last, c["end_s"], hand, h, sig, p)
    return lane, notes


def _event_at(t: float, src: str, own: dict) -> str:
    """The id of this hand's event at time t, when the boundary resolved onto one."""
    if src != "kinematic":
        return ""
    return next((k for k, e in own.items() if abs(e["t_s"] - t) < 1e-6), "")


def check_action(x: HandAction, h: dict, sig: dict, events: list[dict], p) -> None:
    """Measured checks for one hand's action, then confidence and needs_review. Filled items are not checked."""
    if x.source == "fill":
        return
    t = h["t"]
    m = (t >= x.start_s) & (t < x.end_s)
    n = max(1, int(m.sum()))
    vis = float(_seen(h, x.hand)[m].sum()) / n if m.any() else 0.0
    own = [e for e in events if e["hand"] == x.hand and x.start_s - 0.5 <= e["t_s"] <= x.end_s + 0.5]
    checks = []
    if x.verb == "absent":
        checks.append(Check(name="out_of_view", status="pass" if vis < 0.3 else "warn", detail=f"hand seen in {vis:.0%} of frames"))
    else:
        checks.append(Check(name="hand_visible", status="pass" if vis >= 0.4 else "warn" if vis >= 0.15 else "fail",
                            detail=f"{vis:.0%} of frames"))
    if x.verb == "idle" and x.source == "vlm":
        # the model says the hand rests; the eyes say whether it did
        sp = sig.get(f"speed_{x.hand}")
        vals = sp[m] if (sp is not None and m.any()) else np.zeros(0)
        vals = vals[np.isfinite(vals)]
        share = float((vals > p.hand_move_mm_s).mean()) if len(vals) >= 3 else 0.0
        checks.append(Check(name="idle_measured", status="fail" if share > 0.3 else "pass",
                            detail=f"moving fast in {share:.0%} of the frames measured in 3D"))
    if x.verb not in ACTING_EXEMPT:
        sp = sig.get(f"speed_{x.hand}")
        moved = bool(sp is not None and m.any() and np.nanmax(np.where(m, sp, np.nan), initial=0) > p.hand_speed_drop_mm_s)
        checks.append(Check(name="hand_acts", status="pass" if (moved or own) else "fail",
                            detail="moved or had an event" if (moved or own) else "labelled as acting but not measured moving and no event"))
    if x.verb in GRASPING:
        ok = any(e["kind"] in START_KINDS for e in own)
        checks.append(Check(name="grasp_measured", status="pass" if ok else "warn",
                            detail="a grasp, contact or motion start was measured" if ok else "no grasp, contact or motion start measured for this hand"))
    if x.verb in RELEASING:
        ok = any(e["kind"] in END_KINDS and abs(e["t_s"] - x.end_s) <= 0.75 for e in own)
        checks.append(Check(name="release_measured", status="pass" if ok else "warn",
                            detail="a release, contact end or stop was measured at the end" if ok else "no release measured near the end"))
    if x.touch_check:
        checks.append(Check(name="touch_confirmed", status="pass" if x.touch_check.get("agrees", True) else "warn",
                            detail=x.touch_check.get("detail", "")))
    checks.append(Check(name="boundaries_measured", status="pass" if x.start_event and x.end_event else "warn",
                        detail=f"{'both ends' if x.start_event and x.end_event else 'an end is not'} at this hand's measured events"))
    x.checks = checks
    fails = sum(c.status == "fail" for c in checks)
    warns = sum(c.status == "warn" for c in checks)
    x.confidence = round(max(0.0, x.confidence - 0.25 * fails - 0.1 * warns), 3) if x.source == "vlm" else x.confidence
    x.needs_review = fails > 0 or (x.source == "vlm" and x.confidence < 0.6) or x.source == "measured"


def _norm(a: str) -> str:
    return " ".join(a.lower().split())


def cross_hand_check(lanes: dict, sig: dict, far_m: float = 0.35) -> int:
    """Both hands given the same action for the same stretch while their palms were measured far apart: the model
    most likely copied one hand's action to the other. Both get a failed check (so both are looked at again).
    Holding one large object with both hands keeps the palms closer than far_m. Returns the number flagged."""
    left, right = lanes.get("left", []), lanes.get("right", [])
    pl, pr, t = sig.get("palm_left"), sig.get("palm_right"), sig.get("t")
    if pl is None or pr is None or t is None:
        return 0
    flagged = 0
    for a in left:
        if a.source != "vlm" or a.verb in ("idle", "absent"):
            continue
        for b in right:
            if b.source != "vlm" or _norm(a.action) != _norm(b.action):
                continue
            lo, hi = max(a.start_s, b.start_s), min(a.end_s, b.end_s)
            if hi - lo < 0.5 * min(a.end_s - a.start_s, b.end_s - b.start_s):
                continue
            m = (t >= lo) & (t < hi)
            d = np.linalg.norm(pl[m].astype(float) - pr[m].astype(float), axis=1)
            d = d[np.isfinite(d)]
            if len(d) < 3 or float(np.median(d)) <= far_m:
                continue
            for x in (a, b):
                if any(c.name == "same_as_other_hand" for c in x.checks):
                    continue
                x.checks.append(Check(name="same_as_other_hand", status="fail",
                                      detail=f"both hands labelled {a.action!r} but measured {np.median(d) * 100:.0f} cm apart"))
                x.confidence = round(max(0.0, x.confidence - 0.25), 3)
                x.needs_review = True
                flagged += 1
    return flagged


def hand_evidence(x: HandAction, sig: dict, events: list[dict], text, metric) -> str:
    m = (sig["t"] >= x.start_s) & (sig["t"] < x.end_s)
    sp, ap = sig[f"speed_{x.hand}"][m], sig[f"aperture_{x.hand}"][m]
    lines = [f"{x.hand} hand: " + (f"peak speed {np.nanmax(sp):.0f} mm/s" if np.isfinite(sp).any() else "not seen in 3D")
             + (f", thumb-index gap {np.nanmin(ap):.0f}-{np.nanmax(ap):.0f} mm" if np.isfinite(ap).any() else "")]
    lines += [f"{e['t_s']:.2f}s {text[e['kind']]}{metric(e)}" for e in events
              if e["hand"] == x.hand and x.start_s - 0.5 <= e["t_s"] <= x.end_s + 0.5]
    return "\n".join(lines)


def relabel_hand(runner, model: str, meta, x: HandAction, tracks, evidence: str, system: str, sheet_cfg) -> bool | None:
    """Strong-model second opinion on one hand's action. None if the call failed or the budget is spent."""
    times = sample_times(x.start_s, x.end_s, fps=6.0, max_tiles=8)
    sheets = build_sheets(meta, times, tracks, [], sheet_cfg.model_copy(update={"cols": min(8, len(times)), "rows": 1, "tile_px": 320}))
    if not sheets:
        return None
    side = x.hand.upper()
    prompt = (f"These tiles run from {x.start_s:.1f}s to {x.end_s:.1f}s. Look only at the wearer's {side} hand "
              f"(marked {side[0]}).\nA first pass said it was {x.action!r} (verb {x.verb!r}, object {x.object!r}), "
              f"and a measurement disagreed.\nWhat was measured for this hand:\n{evidence}\n\n"
              f"Say what the {side} hand is doing in this span. If it is out of view for most of it, set visible to false.")
    res = runner.call("hand_relabel", model, system, prompt, sheets, HandRelabelOut, optional=True)
    if res.data is None:
        return None
    if not res.data.visible:
        x.action, x.verb, x.object = "out of view", "absent", ""
    else:
        x.action, x.verb, x.object = res.data.action.strip(), verb_of(res.data.verb), res.data.object.strip()
    x.confidence = float(min(1.0, max(0.0, res.data.confidence)))
    x.labeler_model, x.escalated = model, True
    return True

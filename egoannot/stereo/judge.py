"""Two ideas from EgoANT (MIT, github.com/ShuaiZhou302/EgoANT), at the cost of at most one extra call per chunk.

EgoANT segments a whole episode first, then labels, then has a selector choose among several label candidates.
Here:
  outline   the take-wide scene call (made anyway) also returns an ordered outline of the steps; every chunk's
            labelling call sees it, so the same step is named the same way across chunks.
  candidates the labelling call returns, per hand action, up to two other readings it weighed (same call, a few
            more output tokens).
  judge     per chunk, the hand actions that are uncertain (low confidence, a failed or warned check, or real
            alternatives) go to ONE call: each with a strip of denser frames, its readings and what was measured.
            The judge picks a reading or writes its own. Actions the first pass was sure of and the measurements
            agree with are never sent, and one batched call replaces the per-action second-opinion calls.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from ..schema import Scene
from ..sheets import build_sheets, sample_times
from .handlanes import HandAction, verb_of


class OutlineStep(BaseModel):
    t_s: float = Field(description="About when this step starts, seconds (read it off the tile timestamps)")
    step: str = Field(description="Imperative phrase for the step, e.g. 'load a cylinder into the heater'")


class OutlineOut(BaseModel):
    environment: str
    venue: str
    task: str = Field(description="The overall task in a few words")
    description: str
    objects: list[str]
    pii_flags: list[str]
    steps: list[OutlineStep] = Field(description="The main steps across the whole recording, in time order (repeats listed once with their first time)")


def outline_take(runner, model: str, system: str, meta, start_s: float, end_s: float, sheet_cfg) -> tuple[Scene, list[dict]]:
    """One call over tiles spread across the whole span: the scene and an outline of its steps."""
    per = sheet_cfg.cols * sheet_cfg.rows
    span = max(1e-3, end_s - start_s)
    n = int(min(2 * per, max(per, span / 10.0)))          # 20-40 tiles: one or two sheets
    sheets = build_sheets(meta, sample_times(start_s, end_s, fps=n / span, max_tiles=n), None, [], sheet_cfg)
    if not sheets:
        return Scene(), []
    res = runner.call("scene", model, system,
                      "These timestamped tiles are spread across one whole recording, in order. Describe the setting and "
                      "the overall task, and outline the main manipulation steps in time order with about when each starts.",
                      sheets, OutlineOut)
    if res.data is None:
        return Scene(), []
    d = res.data.model_dump()
    steps = [{"t_s": round(float(x["t_s"]), 1), "step": x["step"].strip()} for x in d.pop("steps", []) if x.get("step")]
    return Scene(**d), steps


def outline_text(steps: list[dict]) -> str:
    """The outline as names only. Tested on Sample 7: given with times, the model treated it as a schedule and left
    whole chunks without steps, so only the distinct step names go to the chunks (for consistent naming)."""
    names, seen = [], set()
    for s in steps:
        k = " ".join(s["step"].lower().split())
        if k and k not in seen:
            seen.add(k)
            names.append(s["step"])
    if not names:
        return ""
    return ("Kinds of step a first look at the whole recording found (reuse these names for the same kind of step). "
            "This is not a schedule or a count: list every step you see in this stretch, including kinds not named here:\n"
            + "\n".join(f"  - {n}" for n in names) + "\n\n")


class JudgeItem(BaseModel):
    n: int = Field(description="The item number")
    choice: int = Field(description="0 = reading 0, 1 = reading 1, ...; -1 = none of the readings fits (then give your own)")
    action: str = Field(description="The chosen or corrected phrase, present progressive, naming the object")
    verb: str = Field(description="One of the allowed hand verbs")
    object: str
    confidence: float = Field(description="0 to 1")


class JudgeOut(BaseModel):
    items: list[JudgeItem]


def needs_judge(x: HandAction, below: float) -> bool:
    if x.source != "vlm":
        return False
    if any(c.status in ("fail", "warn") and c.name not in ("boundaries_measured",) for c in x.checks):
        return True
    return x.confidence < below or (len(x.candidates) > 1 and x.confidence < 0.9)


def pick(lanes: dict, below: float, max_items: int) -> list[HandAction]:
    """The chunk's actions worth a second look, most doubtful first."""
    cand = [x for lane in lanes.values() for x in lane if needs_judge(x, below)]
    fails = lambda x: sum(c.status == "fail" for c in x.checks)  # noqa: E731
    cand.sort(key=lambda x: (-fails(x), x.confidence))
    return cand[:max_items]


def _parse(reading: str) -> tuple[str, str, str]:
    parts = [p.strip() for p in reading.split("|")]
    if len(parts) >= 3:
        return verb_of(parts[0]), parts[1], " | ".join(parts[2:])
    return "other", "", reading.strip()


def judge_chunk(runner, model: str, system: str, meta, items: list[HandAction], tracks, evidence, sheet_cfg,
                context: str = "") -> int:
    """One call for this chunk's doubtful hand actions. evidence(x) -> text of what was measured. Returns how many
    items were judged (0 if the call failed or was skipped for budget)."""
    if not items:
        return 0
    images, blocks, by_n = [], [], {}
    for x in items:
        times = sample_times(x.start_s, x.end_s, fps=4.0, max_tiles=6)
        sheet = build_sheets(meta, times, tracks, [], sheet_cfg.model_copy(update={"cols": len(times), "rows": 1, "tile_px": 288}))
        if not sheet:
            continue
        images.append(sheet[0])
        readings = x.candidates or [f"{x.verb} | {x.object} | {x.action}"]
        flagged = [f"{c.name}: {c.detail}" for c in x.checks if c.status in ("fail", "warn") and c.name != "boundaries_measured"]
        blocks.append(f"Item {len(images)} (image {len(images)}): the wearer's {x.hand.upper()} hand (marked {x.hand[0].upper()}), "
                      f"{x.start_s:.1f}s to {x.end_s:.1f}s.\n"
                      + "".join(f"  reading {i}: {r}\n" for i, r in enumerate(readings))
                      + f"  measured: {evidence(x)}\n"
                      + (f"  checks that disagreed: {'; '.join(flagged)}\n" if flagged else ""))
        by_n[len(images)] = x
    if not images:
        return 0
    prompt = (context + "Each item below is one hand's action from a first labelling pass, with the readings it weighed "
              "(as 'verb | object | phrase') and what the stereo camera measured. Each image is a strip of frames across "
              "that action. For every item, look only at the named hand, and choose the reading that matches what that "
              "hand is doing and holding; if none does, set choice to -1 and write the right one. Measurements are "
              "exact about when the hand moved or touched something, not about what the object is.\n\n" + "\n".join(blocks))
    res = runner.call("hand_judge", model, system, prompt, images, JudgeOut, optional=True)
    if res.data is None:
        return 0
    done = 0
    for j in res.data.items:
        x = by_n.get(j.n)
        if x is None:
            continue
        readings = x.candidates or [f"{x.verb} | {x.object} | {x.action}"]
        if 0 <= j.choice < len(readings):
            v, o, a = _parse(readings[j.choice])
        else:
            v, o, a = verb_of(j.verb), j.object.strip(), j.action.strip()
        if not a:
            continue
        x.verb, x.object, x.action = v, o, a
        x.confidence = float(min(1.0, max(0.0, j.confidence)))
        x.judged, x.labeler_model = True, model
        done += 1
    return done

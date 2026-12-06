"""Human review, and the label hierarchy built on top of it.

A reviewer's decisions live in review.json next to the clip's annotation.json, which is never changed:
the machine's output stays as it was produced, and every save of the review is kept as a version
(review_history/v<n>.json) that can be restored. `apply_review` gives the steps as reviewed; everything
downstream (the studio's views, the dataset tables, LeRobot and MCAP exports) reads that, so a rejected
step is left out and a moved boundary or corrected instruction is what gets exported.

A reviewer can also add a step the machine missed ("added", ids h1, h2, ...). An added step is a base
step like the machine's: the same decisions and corrections apply to it, and rejecting it removes it.

`hierarchy` groups the reviewed steps the way robot-learning datasets expect:
  atomic actions  per hand, inside a step: verb and object, from the hand's first grasp to its last release
  steps           the reviewed steps
  episodes        runs of steps without a long gap or unusable footage between them, each "ready" or
                  "needs a look" with the reasons
  tasks           the task each episode belongs to (the clip's task unless the reviewer renamed it)
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from .schema import Check, EpisodeAnnotation, Segment

REVIEW = "review.json"
HISTORY = "review_history"
DECISIONS = ("accepted", "rejected")
ADDED_ID = re.compile(r"^h\d{1,6}$")


def empty_review() -> dict:
    return {"version": 0, "saved": 0.0, "steps": {}, "tasks": {}, "added": {}}


def load_review(clip_dir: str | Path) -> dict:
    p = Path(clip_dir) / REVIEW
    if not p.exists():
        return empty_review()
    r = json.loads(p.read_text(encoding="utf-8"))
    return {**empty_review(), **r}


def clean_review(r: dict, ann: EpisodeAnnotation) -> dict:
    """Keep only well-formed entries for steps that exist; times inside the clip, start before end."""
    dur = ann.meta.duration_s
    added = {}
    for hid, e in (r.get("added") or {}).items():
        if not ADDED_ID.match(str(hid)) or not isinstance(e, dict):
            continue
        if not all(isinstance(e.get(k), (int, float)) for k in ("start_s", "end_s")):
            continue
        a, b = round(min(max(float(e["start_s"]), 0.0), dur), 3), round(min(max(float(e["end_s"]), 0.0), dur), 3)
        if b - a < 0.05:
            continue
        ins = e.get("instruction") if isinstance(e.get("instruction"), str) else ""
        added[hid] = {"start_s": a, "end_s": b, "instruction": ins.strip()[:300]}
    ids = {s.segment_id for s in ann.segments} | set(added)
    steps = {}
    for sid, e in (r.get("steps") or {}).items():
        if sid not in ids or not isinstance(e, dict):
            continue
        out = {}
        if e.get("decision") in DECISIONS:
            out["decision"] = e["decision"]
        if isinstance(e.get("instruction"), str) and e["instruction"].strip():
            out["instruction"] = e["instruction"].strip()[:300]
        for k in ("start_s", "end_s"):
            if isinstance(e.get(k), (int, float)):
                out[k] = round(min(max(float(e[k]), 0.0), ann.meta.duration_s), 3)
        if "start_s" in out and "end_s" in out and out["end_s"] <= out["start_s"]:
            out.pop("start_s"), out.pop("end_s")
        if isinstance(e.get("note"), str) and e["note"].strip():
            out["note"] = e["note"].strip()[:500]
        if out:
            steps[sid] = out
    tasks = {k: v.strip()[:200] for k, v in (r.get("tasks") or {}).items() if isinstance(v, str) and v.strip()}
    return {"steps": steps, "tasks": tasks, "added": added}


def save_review(clip_dir: str | Path, ann: EpisodeAnnotation, r: dict, base_version: int | None = None) -> dict:
    """Save a new version. If `base_version` is given and is not the current version, nothing is saved and
    a ValueError says so (someone else saved in between)."""
    clip_dir = Path(clip_dir)
    cur = load_review(clip_dir)
    if base_version is not None and base_version != cur["version"]:
        raise ValueError(f"the review was saved elsewhere (version {cur['version']}); reload to see it")
    new = {"version": cur["version"] + 1, "saved": time.time(), **clean_review(r, ann)}
    (clip_dir / HISTORY).mkdir(exist_ok=True)
    (clip_dir / HISTORY / f"v{new['version']}.json").write_text(json.dumps(new, indent=1), encoding="utf-8")
    tmp = clip_dir / (REVIEW + ".tmp")
    tmp.write_text(json.dumps(new, indent=1), encoding="utf-8")
    tmp.replace(clip_dir / REVIEW)
    return new


def review_versions(clip_dir: str | Path) -> list[dict]:
    out = []
    for p in sorted((Path(clip_dir) / HISTORY).glob("v*.json"), key=lambda p: int(p.stem[1:])):
        r = json.loads(p.read_text(encoding="utf-8"))
        steps = r.get("steps", {})
        out.append({"version": r["version"], "saved": r["saved"],
                    "accepted": sum(e.get("decision") == "accepted" for e in steps.values()),
                    "rejected": sum(e.get("decision") == "rejected" for e in steps.values()),
                    "edited": sum(any(k in e for k in ("instruction", "start_s", "end_s")) for e in steps.values()),
                    "added": len(r.get("added") or {})})
    return out


def restore_version(clip_dir: str | Path, ann: EpisodeAnnotation, version: int) -> dict:
    p = Path(clip_dir) / HISTORY / f"v{int(version)}.json"
    if not p.exists():
        raise FileNotFoundError(f"no saved version {version}")
    return save_review(clip_dir, ann, json.loads(p.read_text(encoding="utf-8")))


def added_segments(ann: EpisodeAnnotation, r: dict | None) -> list[Segment]:
    """The steps a reviewer added, as segments (before any later corrections to them)."""
    fps = ann.meta.fps
    return [Segment(segment_id=hid, start_s=e["start_s"], end_s=e["end_s"], start_frame=int(round(e["start_s"] * fps)),
                    end_frame=int(round(e["end_s"] * fps)), instruction=e.get("instruction", ""), boundary_source="human",
                    confidence=1.0, needs_review=False, labeler_model="person",
                    checks=[Check(name="human_added", status="pass", detail="Added by a reviewer: the machine missed this step.")])
            for hid, e in ((r or {}).get("added") or {}).items()]


def apply_review(ann: EpisodeAnnotation, r: dict | None) -> list[Segment]:
    """The steps as reviewed: rejected steps left out, corrections applied, accepted steps marked so,
    and the steps a reviewer added put in."""
    steps = (r or {}).get("steps", {})
    fps = ann.meta.fps
    out = []
    for seg in [*ann.segments, *added_segments(ann, r)]:
        e = steps.get(seg.segment_id, {})
        if e.get("decision") == "rejected":
            continue
        s = seg.model_copy(deep=True)
        if "instruction" in e:
            s.instruction = e["instruction"]
        if "start_s" in e or "end_s" in e:
            s.start_s, s.end_s = e.get("start_s", s.start_s), e.get("end_s", s.end_s)
            s.start_frame, s.end_frame = int(round(s.start_s * fps)), int(round(s.end_s * fps))
            s.boundary_source = "human"
        if e.get("decision") == "accepted":
            s.needs_review = False
            s.checks = [*s.checks, Check(name="human_review", status="pass", detail="Accepted by a reviewer.")]
        out.append(s)
    return sorted(out, key=lambda s: s.start_s)


def is_ready(s: Segment) -> bool:
    return bool(s.instruction) and not s.needs_review


def hierarchy(ann: EpisodeAnnotation, segments: list[Segment], r: dict | None = None, max_gap_s: float = 3.0) -> dict:
    """Atomic actions per hand, episodes and tasks over the (reviewed) steps."""
    tasks_named = (r or {}).get("tasks", {})
    unusable = [(u.start_s, u.end_s) for u in ann.unusable]
    episodes, cur = [], []

    def close():
        if not cur:
            return
        eid = f"e{len(episodes)}"
        not_ready = [s for s in cur if not is_ready(s)]
        reasons = []
        unl = [s for s in not_ready if not s.instruction]
        rev = [s for s in not_ready if s.instruction]
        if rev:
            names = sorted({c.name.replace("_", " ") for s in rev for c in s.checks if c.status != "pass"})
            reasons.append(f"{len(rev)} step{'s' if len(rev) > 1 else ''} to review" + (f" ({', '.join(names[:3])})" if names else ""))
        if unl:
            reasons.append(f"{len(unl)} unlabelled step{'s' if len(unl) > 1 else ''}")
        episodes.append({"id": eid, "start_s": cur[0].start_s, "end_s": cur[-1].end_s, "steps": [s.segment_id for s in cur],
                         "status": "ready" if not not_ready else "needs a look", "reasons": reasons,
                         "task": tasks_named.get(eid) or ann.scene.task or "task"})

    for s in segments:
        if cur:
            gap = s.start_s - cur[-1].end_s
            broken = any(a < s.start_s and b > cur[-1].end_s for a, b in unusable)
            if gap > max_gap_s or broken:
                close()
                cur = []
        cur.append(s)
    close()

    tasks = []
    for e in episodes:
        if not tasks or tasks[-1]["name"] != e["task"]:
            tasks.append({"name": e["task"], "episodes": []})
        tasks[-1]["episodes"].append(e["id"])

    atomic = []
    for s in segments:
        for h in s.hand_actions:
            if h.verb in ("", "absent", "idle"):
                continue
            ev = [c for c in ann.candidates if c.hand == h.side and s.start_s <= c.t_s <= s.end_s]
            grasps = [c.t_s for c in ev if c.kind == "grasp"]
            releases = [c.t_s for c in ev if c.kind == "release"]
            a = grasps[0] if grasps else s.start_s
            b = releases[-1] if releases and releases[-1] > a else s.end_s
            atomic.append({"step": s.segment_id, "side": h.side, "verb": h.verb, "object": h.object,
                           "start_s": round(a, 3), "end_s": round(b, 3),
                           "from": "grasp" if grasps else "step start", "to": "release" if releases and releases[-1] > a else "step end"})
    return {"episodes": episodes, "tasks": tasks, "atomic": atomic}

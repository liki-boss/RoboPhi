"""Gold labels made by a person, and how the machine is scored against them.

A clip's gold lives in gold.json next to its annotation.json:

  steps   frozen from a complete human review: every machine step accepted or rejected (and corrected
          where wrong), plus the steps the reviewer added because the machine missed them. Each gold step
          records where it came from, so the score can say how often the machine's words were kept.
  hands   a spot check on N frames spread evenly through the usable footage, fixed the first time they
          are asked for so re-running the pipeline is scored on the same frames. For each frame and each
          hand: is it in view, and where are the wrist and the five fingertips (a point can be marked
          hidden, when it is out of view or covered, and is then not scored). A frame can be answered from
          the machine's points (quicker, but a point nobody moved scores as perfect) or from scratch
          without seeing them; errors from scratch are reported on their own as the unbiased figure.

Scoring always uses the machine's own output (annotation.json and perception.npz), never the reviewed
steps, so it measures the pipeline. Gold made by correcting the machine leans towards the machine
(a reviewer may leave a nearly right edge alone), so these numbers are an upper bound until a second
person labels a share of clips from scratch.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .metrics import boundary_f1, evaluate
from .review import apply_review
from .schema import SIDES, EpisodeAnnotation

GOLD = "gold.json"
POINTS = (0, 4, 8, 12, 16, 20)  # MediaPipe indices: wrist, thumb, index, middle, ring and little fingertips
POINT_NAMES = ("wrist", "thumb tip", "index tip", "middle tip", "ring tip", "little tip")
N_FRAMES = 20


def load_gold(clip_dir: str | Path) -> dict:
    p = Path(clip_dir) / GOLD
    g = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return {"steps": g.get("steps"), "frames": g.get("frames"), "hands": g.get("hands") or {}}


def _save(clip_dir: str | Path, g: dict) -> None:
    p = Path(clip_dir) / GOLD
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(g, indent=1), encoding="utf-8")
    tmp.replace(p)


# ---------------------------------------------------------------- steps
def undecided(ann: EpisodeAnnotation, review: dict) -> list[str]:
    """Machine steps the reviewer has not accepted or rejected yet."""
    steps = review.get("steps", {})
    return [s.segment_id for s in ann.segments if steps.get(s.segment_id, {}).get("decision") not in ("accepted", "rejected")]


def freeze_steps(clip_dir: str | Path, ann: EpisodeAnnotation, review: dict) -> dict:
    """Make the current saved review the clip's gold steps. Refused (ValueError) while any machine step
    is undecided or a kept step has no instruction: gold has to be a complete answer."""
    left = undecided(ann, review)
    if left:
        raise ValueError(f"{len(left)} step{'s' if len(left) != 1 else ''} still to accept or reject")
    segs = apply_review(ann, review)
    blank = [s.segment_id for s in segs if not s.instruction]
    if blank:
        raise ValueError(f"{len(blank)} kept step{'s' if len(blank) != 1 else ''} without an instruction")
    entries, added = review.get("steps", {}), review.get("added", {})
    items = []
    for s in segs:
        e = entries.get(s.segment_id, {})
        items.append({"id": s.segment_id, "start_s": s.start_s, "end_s": s.end_s, "label": s.instruction,
                      "source": "added" if s.segment_id in added else "machine",
                      "label_changed": s.segment_id not in added and "instruction" in e,
                      "edges_moved": s.segment_id not in added and ("start_s" in e or "end_s" in e)})
    g = load_gold(clip_dir)
    g["steps"] = {"review_version": review.get("version", 0), "made": time.time(), "machine_steps": len(ann.segments),
                  "rejected": sum(entries.get(s.segment_id, {}).get("decision") == "rejected" for s in ann.segments),
                  "items": items}
    _save(clip_dir, g)
    return g["steps"]


# ---------------------------------------------------------------- hands
def sample_frames(ann: EpisodeAnnotation, t: np.ndarray, n: int = N_FRAMES) -> list[dict]:
    """N analysed frames spread evenly through the usable footage (deterministic)."""
    t = np.asarray(t, float)
    bad = np.zeros(len(t), bool)
    for u in ann.unusable:
        bad |= (t >= u.start_s) & (t < u.end_s)
    ok = np.flatnonzero(~bad)
    if not len(ok):
        return []
    picks = []
    for k in range(n):
        target = (k + 0.5) / n * ann.meta.duration_s
        j = int(ok[np.argmin(np.abs(t[ok] - target))])
        if j not in picks:
            picks.append(j)
    return [{"i": i, "t_s": round(float(t[j]), 4), "frame": int(round(t[j] * ann.meta.fps))} for i, j in enumerate(picks)]


def hand_frames(clip_dir: str | Path, ann: EpisodeAnnotation, t: np.ndarray) -> list[dict]:
    """The clip's spot-check frames, fixed in gold.json the first time they are asked for."""
    g = load_gold(clip_dir)
    if not g["frames"]:
        g["frames"] = sample_frames(ann, t)
        _save(clip_dir, g)
    return g["frames"]


def machine_points(tracks, t_s: float) -> dict[str, list | None]:
    """The machine's wrist and fingertips (normalised x, y) at the analysed frame nearest t_s."""
    j = int(np.argmin(np.abs(np.asarray(tracks.t) - t_s)))
    out = {}
    for s in SIDES:
        kp = tracks.kp[s][j]
        out[s] = None if np.isnan(kp[0, 0]) else np.round(kp[list(POINTS)], 4).tolist()
    return out


def clean_hand(e) -> dict:
    """One hand's answer: {"visible": bool, "points": [[x, y, hidden], ...6] or None}."""
    if not isinstance(e, dict) or not isinstance(e.get("visible"), bool):
        raise ValueError("each hand needs visible: true or false")
    if not e["visible"]:
        return {"visible": False, "points": None}
    pts = e.get("points")
    if not isinstance(pts, list) or len(pts) != len(POINTS):
        raise ValueError(f"a visible hand needs {len(POINTS)} points: {', '.join(POINT_NAMES)}")
    clean = []
    for p in pts:
        if not isinstance(p, list) or len(p) < 2 or not all(isinstance(v, (int, float)) for v in p[:2]):
            raise ValueError("a point is [x, y] or [x, y, hidden]")
        clean.append([round(min(max(float(p[0]), 0.0), 1.0), 4), round(min(max(float(p[1]), 0.0), 1.0), 4), bool(p[2]) if len(p) > 2 else False])
    return {"visible": True, "points": clean}


def save_hand_answer(clip_dir: str | Path, i: int, answer: dict) -> dict:
    g = load_gold(clip_dir)
    if not g["frames"] or not any(f["i"] == i for f in g["frames"]):
        raise KeyError(f"no spot-check frame {i}")
    g["hands"][str(i)] = {s: clean_hand(answer.get(s)) for s in SIDES} | {"from_machine": bool(answer.get("from_machine", True)), "saved": time.time()}
    _save(clip_dir, g)
    return g["hands"][str(i)]


# ---------------------------------------------------------------- scoring
def score_hands(ann: EpisodeAnnotation, gold: dict, tracks) -> dict:
    """Counts and pixel errors for one clip's checked frames (pixels of the original video)."""
    W, H = ann.meta.width, ann.meta.height
    res = {"frames": 0, "tp": 0, "fn": 0, "fp": 0, "tn": 0, "swapped": 0, "errors": [], "rel": [], "per_point": [[] for _ in POINTS],
           "scratch_frames": 0, "scratch_errors": []}
    for f in gold.get("frames") or []:
        a = (gold.get("hands") or {}).get(str(f["i"]))
        if not a:
            continue
        res["frames"] += 1
        scratch = not a.get("from_machine", True)
        res["scratch_frames"] += scratch
        m = machine_points(tracks, f["t_s"])
        for s in SIDES:
            g, mp = a[s], m[s]
            if g["visible"] and mp is not None:
                res["tp"] += 1
                gp, pp = np.array([p[:2] for p in g["points"]]) * (W, H), np.array(mp) * (W, H)
                length = float(np.linalg.norm(gp[3] - gp[0])) or 1.0  # wrist to middle fingertip
                for k, p in enumerate(g["points"]):
                    if p[2]:
                        continue
                    e = float(np.linalg.norm(gp[k] - pp[k]))
                    res["errors"].append(e)
                    if scratch:
                        res["scratch_errors"].append(e)
                    res["rel"].append(e / length)
                    res["per_point"][k].append(e)
            elif g["visible"]:
                res["fn"] += 1
                other = m["right" if s == "left" else "left"]
                gw = np.array(g["points"][0][:2]) * (W, H)
                if other is not None and not a["right" if s == "left" else "left"]["visible"] \
                        and np.linalg.norm(np.array(other[0]) * (W, H) - gw) < 0.1 * max(W, H):
                    res["swapped"] += 1  # found, but called the other hand
            elif mp is not None:
                res["fp"] += 1
            else:
                res["tn"] += 1
    return res


def _hand_summary(acc: dict) -> dict:
    e, rel, se = sorted(acc["errors"]), acc["rel"], sorted(acc["scratch_errors"])
    q = lambda v, p: round(v[min(len(v) - 1, int(p * len(v)))], 1) if v else None  # noqa: E731
    tp, fn, fp = acc["tp"], acc["fn"], acc["fp"]
    return {
        "frames_checked": acc["frames"], "hands_in_view": tp + fn,
        "found": round(tp / (tp + fn), 4) if tp + fn else None,                # recall
        "false_hands": round(fp / (tp + fp), 4) if tp + fp else None,          # share of the machine's hands that were not there
        "swapped_sides": acc["swapped"],
        "point_error_px": {"median": q(e, 0.5), "p90": q(e, 0.9), "points": len(e)},
        "point_error_px_from_scratch": {"median": q(se, 0.5), "p90": q(se, 0.9), "points": len(se), "frames": acc["scratch_frames"]},
        "within_10pct_of_hand": round(sum(r <= 0.10 for r in rel) / len(rel), 4) if rel else None,
        "within_20pct_of_hand": round(sum(r <= 0.20 for r in rel) / len(rel), 4) if rel else None,
        "per_point_median_px": {n: q(sorted(v), 0.5) for n, v in zip(POINT_NAMES, acc["per_point"])},
    }


def evaluate_gold(out_dir: str | Path, include_review: bool = True) -> dict:
    """Score every clip in `out_dir` that has gold against the machine's own output."""
    from .pipeline import load_perception
    out_dir = Path(out_dir)
    pred, gold_steps, per_clip = {}, {}, []
    fps_all, labels = [], {"machine_steps": 0, "rejected": 0, "kept": 0, "label_kept": 0, "edges_moved": 0, "added": 0}
    hand_acc = {"frames": 0, "tp": 0, "fn": 0, "fp": 0, "tn": 0, "swapped": 0, "errors": [], "rel": [], "per_point": [[] for _ in POINTS],
                "scratch_frames": 0, "scratch_errors": []}
    b03 = {"tp": 0, "pred": 0, "gold": 0}
    for p in sorted(out_dir.glob("*/annotation.json")):
        g = load_gold(p.parent)
        if not g["steps"] and not g["hands"]:
            continue
        ann = EpisodeAnnotation.model_validate_json(p.read_text(encoding="utf-8"))
        cid = ann.meta.clip_id
        row = {"clip": cid}
        if g["steps"]:
            ps = [s.model_dump() for s in ann.segments if include_review or not s.needs_review]
            gs = g["steps"]["items"]
            pred[cid], gold_steps[cid] = ps, gs
            fps_all.append(ann.meta.fps)
            b = boundary_f1(sorted({t for s in ps for t in (s["start_s"], s["end_s"])}), sorted({t for s in gs for t in (s["start_s"], s["end_s"])}), tol_s=0.3)
            for k in b03:
                b03[k] += b[k]
            kept = [x for x in gs if x["source"] == "machine"]
            labels["machine_steps"] += g["steps"]["machine_steps"]
            labels["rejected"] += g["steps"]["rejected"]
            labels["kept"] += len(kept)
            labels["label_kept"] += sum(not x["label_changed"] for x in kept)
            labels["edges_moved"] += sum(x["edges_moved"] for x in kept)
            labels["added"] += sum(x["source"] == "added" for x in gs)
            row["steps"] = evaluate({cid: ps}, {cid: gs}, fps=ann.meta.fps)["segment"]
        if g["hands"] and (p.parent / "perception.npz").exists():
            tracks = load_perception(p.parent / "perception.npz")[0]
            h = score_hands(ann, g, tracks)
            for k in ("frames", "tp", "fn", "fp", "tn", "swapped", "scratch_frames"):
                hand_acc[k] += h[k]
            hand_acc["errors"] += h["errors"]
            hand_acc["scratch_errors"] += h["scratch_errors"]
            hand_acc["rel"] += h["rel"]
            for k in range(len(POINTS)):
                hand_acc["per_point"][k] += h["per_point"][k]
            row["hands"] = _hand_summary(h)
        per_clip.append(row)
    steps = None
    if gold_steps:
        steps = evaluate(pred, gold_steps, fps=float(np.median(fps_all)))
        r = lambda a, b: round(a / b, 4) if b else None  # noqa: E731
        steps["boundary_0.3s"] = {**b03, "precision": r(b03["tp"], b03["pred"]), "recall": r(b03["tp"], b03["gold"])}
        steps["labels"] = {**labels, "kept_rate": r(labels["kept"], labels["machine_steps"]),
                           "label_kept_rate": r(labels["label_kept"], labels["kept"]),
                           "missed_rate": r(labels["added"], labels["kept"] + labels["added"])}
    return {"clips": len(per_clip), "steps": steps, "hands": _hand_summary(hand_acc) if hand_acc["frames"] else None,
            "per_clip": per_clip,
            "note": "Gold made by correcting the machine leans towards it; treat these as upper bounds until a share of clips is labelled from scratch."}

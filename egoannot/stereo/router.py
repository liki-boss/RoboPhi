"""Stage 7, VLM Router: decides, chunk by chunk, what each stretch of the take needs, and logs why.

  idle      no hands and no hand events                -> labelled idle, no model call
  label     activity                                    -> the bulk VLM picks steps among the measured event ids
  escalate  a step failed a measured check, or the chunk's hands were mostly not seen in 3D
                                                        -> the strong model gives a second opinion (budget-aware)
  no_vlm    no model configured                         -> steps cut at grasp/release/contact events, unlabelled

Every frame sent out is face-blurred first (privacy.blur_outgoing via sheets.build_sheets). Frames for the
model come from the left proxy video (faces already burned in), which can be seeked: the Trinet originals index
one keyframe, so every seek there decodes from the start of a 6 GB file.
After labelling, the boundaries the steps actually use are re-measured at the camera's full frame rate, chunk
by chunk on another thread while the model labels the next chunk.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..annotate import SYSTEM, _fill_label, _resolve, relabel
from ..events import Chunk
from ..privacy import load_faces, register
from ..schema import (SIDES, BoundaryCandidate, Check, ClipMeta, EpisodeAnnotation, HandTracks, Scene, Segment)
from ..sheets import build_sheets, sample_times
from ..vlm import VLMRunner, make_client
from .kinematics import HAND_KINDS, KIND_TEXT
from .hands3d import NONE, STEREO
from .judge import judge_chunk, outline_take, outline_text, pick as pick_for_judge
from .handlanes import (PROMPT as HAND_PROMPT, HandAction, StereoChunkOut, build_lane, check_action, cross_hand_check,
                        event_lines, fill, hand_evidence, relabel_hand)

MONO_KINDS = {"grasp", "release", "hand_enter", "hand_exit", "motion_start", "motion_stop"}  # kinds the main schema knows


def take_meta(take_id: str, files: dict, sync, params) -> ClipMeta:
    from .sync import video_frames
    n, fps, w, h = video_frames(files["video_L"])
    fps = sync.fps or fps
    return ClipMeta(clip_id=take_id, path=str(Path(files["video_L"]).resolve()), duration_s=round(n / fps, 3), fps=fps,
                    width=w, height=h, n_frames=n, analysis_fps=min(params.target_fps, fps))


def sheet_meta(meta: ClipMeta, out: Path) -> ClipMeta:
    """The clip as the VLM's frame reader should open it: the left proxy when it covers the take from its
    start frame for frame (so take time t is proxy frame t * proxy fps), else the original."""
    pj, pv = out / "proxy.json", out / "proxy_L.mp4"
    if not (pj.exists() and pv.exists()):
        return meta
    d = json.loads(pj.read_text(encoding="utf-8"))
    t, fps = np.asarray(d.get("t", []), float), float(d.get("fps") or 0)
    if not len(t) or fps <= 0 or np.max(np.abs(t - np.arange(len(t)) / fps)) > 0.5 / fps:
        return meta
    w = int(d.get("width") or 640)
    return meta.model_copy(update={"path": str(pv.resolve()), "fps": fps, "n_frames": len(t), "width": w,
                                   "height": int(round(w * meta.height / meta.width))})


def hand_tracks(h: dict, rect=None) -> HandTracks:
    """Left-eye 2D hands in the main pipeline's shape (for drawing on frames sent to the VLM). Where the left
    eye missed a hand that the right eye placed in 3D, the hand is projected into the left eye, so the model
    still sees which hand is which."""
    tr = HandTracks.empty(h["t"])
    for s in SIDES:
        kp = h[f"kpL_{s}"].astype(float).copy()
        if rect is not None:
            X = h[f"X_{s}"].astype(float)
            miss = np.isnan(kp[:, 0, 0]) & np.isfinite(X[:, 0]).all(1)
            if miss.any():
                w, hh = rect.size
                for i in np.where(miss)[0]:
                    raw = rect.raw_points(rect.project(X[i]), 0)
                    kp[i] = raw / np.array([w, hh])
        tr.kp[s] = kp
        tr.conf[s] = np.where(np.isnan(kp[:, 0, 0]), 0.0, np.maximum(h[f"conf_{s}"], 0.5)).astype(float)
    return tr


def _cand(e: dict) -> BoundaryCandidate:
    return BoundaryCandidate.model_construct(id=e["id"], t_s=e["t_s"], kind=e["kind"], hand=e["hand"], strength=e["strength"])


def _metric(e: dict) -> str:
    v = e.get("value") or {}
    if "aperture_before_mm" in v and v["aperture_before_mm"] is not None and v.get("aperture_after_mm") is not None:
        return f" (thumb-index gap {v['aperture_before_mm']:.0f} -> {v['aperture_after_mm']:.0f} mm)"
    if v.get("gap_mm") is not None:
        return f" (fingertip {v['gap_mm']:.0f} mm from the surface)"
    if v.get("accel_ms2") is not None:
        return f" ({v['accel_ms2']:.1f} m/s2 jolt)"
    if v.get("speed_mm_s") is not None:
        return f" ({v['speed_mm_s']:.0f} mm/s)"
    return ""


def _resolver(c: dict):
    """token, {id: event} -> (time, source), through the main pipeline's id resolution."""
    chunk = Chunk(c["start_s"], c["end_s"], [])

    def resolve(token: str, evs: dict):
        return _resolve(token, chunk, {k: _cand(e) for k, e in evs.items()})
    return resolve


def label_chunk(runner: VLMRunner, meta: ClipMeta, c: dict, events: list[dict], tracks: HandTracks, task: str,
                cfg, prefix: str, context: str = "") -> tuple[list[Segment], dict, list[str], str | None]:
    """Bulk-model labelling of one chunk: steps, and each hand's actions in the same call.
    Returns (segments, {"left": [...], "right": [...]} raw hand items, notes, error)."""
    p = cfg.params
    chunk = Chunk(c["start_s"], c["end_s"], [_cand(e) for e in events])
    by_id = {e["id"]: _cand(e) for e in events}
    times = sample_times(c["start_s"], c["end_s"], p.vlm_fps)
    sheets = build_sheets(meta, times, tracks, chunk.candidates, cfg.sheet.model_copy(update={"fps": p.vlm_fps}))
    if not sheets:
        return [], {}, ["could not render frames for this chunk"], "no frames"
    lines = [f"S = {c['start_s']:.1f}s (start of this stretch)", event_lines(events, KIND_TEXT, _metric),
             f"E = {c['end_s']:.1f}s (end of this stretch)"]
    prompt = (
        f"Overall task: {task or 'unknown'}\n"
        + context +
        f"This stretch runs from {c['start_s']:.1f}s to {c['end_s']:.1f}s at {p.vlm_fps:g} tiles per second.\n"
        "It was filmed with a head-mounted stereo camera, so hand distances below are measured in millimetres.\n\n"
        "Measured events you can use as step boundaries (a yellow-tagged tile is the first tile after one):\n"
        + "\n".join(lines) + "\n\n"
        "List the completed manipulation steps in this stretch in time order. Give each step's start and end "
        "as boundary ids from the list above. The measured events are far more precise than the tile "
        "timestamps, so use an id whenever one is within about half a second of where the step starts or "
        "ends; write T:<seconds> only when no id is close. Most events are not step boundaries: one step "
        "usually spans several of them. Steps must not overlap."
        + HAND_PROMPT
    )
    res = runner.call("segment", cfg.vlm.bulk_model, SYSTEM, prompt, sheets, StereoChunkOut)
    if res.data is None:
        return [], {}, [f"VLM call failed: {res.error}"], res.error or "failed"
    notes, segs = [], []
    proposed = []
    for o in res.data.segments:
        (a, sa), (b, sb) = _resolve(o.start, chunk, by_id), _resolve(o.end, chunk, by_id)
        if a is None or b is None:
            notes.append(f"dropped step with unknown boundary ({o.start!r} -> {o.end!r})")
            continue
        proposed.append((a, b, sa, sb, o))
    proposed.sort(key=lambda x: (x[0], x[1]))
    last = c["start_s"]
    for a, b, sa, sb, o in proposed:
        if a < last - 1e-6:
            a = last
        if b - a < cfg.segment.min_segment_s:
            notes.append(f"dropped step shorter than {cfg.segment.min_segment_s}s: {o.instruction!r}")
            continue
        seg = Segment(segment_id=f"{prefix}{len(segs):03d}", start_s=round(a, 3), end_s=round(b, 3),
                      start_boundary=o.start.strip(), end_boundary=o.end.strip(),
                      boundary_source="vlm_free" if "vlm_free" in (sa, sb) else "kinematic")
        _fill_label(seg, o, cfg.vlm.bulk_model)
        segs.append(seg)
        last = b
    if not segs and not res.data.segments:
        notes.append("VLM found no manipulation in this stretch")
    return segs, {"left": res.data.left, "right": res.data.right}, notes, None


def fallback_steps(c: dict, events: list[dict], min_s: float, prefix: str) -> list[Segment]:
    """Model-free cuts at grasps and releases, at least 1.5 s apart (unlabelled, for review)."""
    min_s = max(min_s, 1.5)
    cuts = [c["start_s"]]
    for e in sorted(events, key=lambda e: e["t_s"]):
        if e["kind"] in ("grasp", "release") and e["t_s"] - cuts[-1] >= min_s:
            cuts.append(e["t_s"])
    cuts.append(c["end_s"])
    cuts = sorted(set(cuts))
    segs = []
    for a, b in zip(cuts, cuts[1:]):
        if b - a >= min_s:
            segs.append(Segment(segment_id=f"{prefix}{len(segs):03d}", start_s=a, end_s=b, boundary_source="fallback"))
    return segs


def check_segment(seg: Segment, h: dict, sig: dict, events: list[dict], p) -> None:
    """Measured checks on a labelled step (each pass / warn / fail), then confidence and needs_review."""
    t = h["t"]
    m = (t >= seg.start_s) & (t < seg.end_s)
    n = max(1, int(m.sum()))
    seen = np.zeros(int(m.sum()), bool)
    stereo = np.zeros(int(m.sum()), bool)
    for s in SIDES:
        mode = h[f"mode_{s}"][m]
        seen |= (mode != NONE) | ~np.isnan(h[f"kpL_{s}"][m][:, 0, 0])
        stereo |= mode == STEREO
    checks = []
    vis = float(seen.sum()) / n
    checks.append(Check(name="hands_visible", status="pass" if vis >= 0.4 else "warn", detail=f"{vis:.0%} of frames"))
    st = float(stereo.sum()) / max(1, seen.sum())
    checks.append(Check(name="stereo_3d", status="pass" if st >= p.min_stereo_conf else "warn", detail=f"{st:.0%} of hand frames in 3D"))
    ev_t = np.array([e["t_s"] for e in events]) if events else np.zeros(0)
    near = lambda x: bool(len(ev_t) and np.min(np.abs(ev_t - x)) <= 0.75)  # noqa: E731
    both = near(seg.start_s) and near(seg.end_s)
    checks.append(Check(name="boundaries_measured", status="pass" if both else "warn",
                        detail="both ends at measured events" if both else "an end is not near a measured event"))
    acting = [a.side for a in seg.hand_actions if a.verb not in ("idle", "absent", "other")]
    for side in acting:
        sp = sig.get(f"speed_{side}")
        moved = sp is not None and np.nanmax(np.where(m, sp, np.nan), initial=0) > p.hand_speed_drop_mm_s if sp is not None else False
        had = any(e["hand"] == side and seg.start_s - 0.5 <= e["t_s"] <= seg.end_s + 0.5 for e in events)
        ok = bool(moved or had)
        checks.append(Check(name=f"{side}_hand_acts", status="pass" if ok else "fail",
                            detail="moved or had an event" if ok else f"label says the {side} hand acts but it was not measured moving"))
    words = len(seg.instruction.split())
    if seg.labeler_model:
        checks.append(Check(name="instruction", status="pass" if 0 < words <= 14 else "fail", detail=f"{words} words"))
    seg.checks = checks
    fails = sum(c.status == "fail" for c in checks)
    warns = sum(c.status == "warn" for c in checks)
    base = seg.model_confidence if seg.labeler_model else 0.3
    seg.confidence = round(max(0.0, base - 0.25 * fails - 0.1 * warns), 3)
    seg.needs_review = fails > 0 or seg.confidence < 0.6 or not seg.labeler_model


def evidence(seg: Segment, sig: dict, events: list[dict]) -> str:
    lines = []
    m = (sig["t"] >= seg.start_s) & (sig["t"] < seg.end_s)
    for s in SIDES:
        sp = sig[f"speed_{s}"][m]
        ap = sig[f"aperture_{s}"][m]
        if np.isfinite(sp).any():
            lines.append(f"{s} hand: peak speed {np.nanmax(sp):.0f} mm/s" +
                         (f", thumb-index gap {np.nanmin(ap):.0f}-{np.nanmax(ap):.0f} mm" if np.isfinite(ap).any() else ""))
        else:
            lines.append(f"{s} hand: not seen in 3D")
    for e in events:
        if seg.start_s - 0.5 <= e["t_s"] <= seg.end_s + 0.5:
            lines.append(f"{e['t_s']:.2f}s {e['hand'] or ''} {KIND_TEXT[e['kind']]}{_metric(e)}")
    return "\n".join(lines)


def action_at_t(lane: list[HandAction], t: float) -> HandAction | None:
    for x in lane:
        if x.start_s - 1e-6 <= t < x.end_s + 1e-6:
            return x
    return None


def merge_lane(lane: list[HandAction]) -> list[HandAction]:
    """Join neighbours that say the same thing (a fill or an action that runs across a chunk edge) and number the items."""
    out: list[HandAction] = []
    for x in lane:
        prev = out[-1] if out else None
        same = (prev is not None and abs(prev.end_s - x.start_s) < 1e-3 and prev.action == x.action and prev.verb == x.verb
                and prev.object == x.object and prev.source == x.source)
        if same:
            prev.end_s, prev.end_event, prev.end_snap = x.end_s, x.end_event, x.end_snap
            prev.checks += [c for c in x.checks if c not in prev.checks]
            prev.needs_review = prev.needs_review or x.needs_review
            prev.confidence = min(prev.confidence, x.confidence)
        else:
            out.append(x)
    for k, x in enumerate(out):
        x.id = f"{x.hand[0].upper()}{k:04d}"
    return out


def snap_lane(lane: list[HandAction], ev_by_id: dict, snaps: dict, fps: float) -> None:
    """Move each edge that sits on a measured event to its re-measured frame, keep the lane gap-free, set frames."""
    def snapped(eid: str, t: float) -> tuple[float, str]:
        e = ev_by_id.get(eid)
        if e is None:
            return t, ""
        if e["kind"] in ("impact", "head_turn"):
            return t, "frame"
        return snaps.get(eid, (t, "kept"))
    for x in lane:
        x.start_s, x.start_snap = snapped(x.start_event, x.start_s)
        x.end_s, x.end_snap = snapped(x.end_event, x.end_s)
    for a, b in zip(lane, lane[1:]):          # neighbours share their edge; the measured side wins
        t = b.start_s if b.start_event else a.end_s
        a.end_s = b.start_s = t
        if b.start_event and not a.end_event:
            a.end_snap = b.start_snap
        elif a.end_event and not b.start_event:
            b.start_snap = a.end_snap
    for x in lane:
        x.start_s, x.end_s = round(x.start_s, 4), round(max(x.end_s, x.start_s), 4)
        x.start_frame = int(round(x.start_s * fps))
        x.end_frame = max(x.start_frame + 1, int(round(x.end_s * fps)))


def _wanted(segs: list[Segment], lanes: dict, by_t: dict, ev_by_id: dict) -> list[dict]:
    """The events the steps and the hands' actions start or end at."""
    out = []
    for s in segs:
        for t in (s.start_s, s.end_s):
            e = by_t.get(round(t, 4))
            if e is not None:
                out.append(e)
    for lane in lanes.values():
        for x in lane:
            out += [ev_by_id[k] for k in (x.start_event, x.end_event) if k in ev_by_id]
    return out


def run_router(out: Path, take_id: str, files: dict, sync, cfg, h: dict, task: str = "", progress=None,
               refine=None, client=None) -> dict:
    """refine: a refine.Refiner (fed chunk by chunk, measured on its own thread) or a callable(events) -> snaps."""
    p = cfg.params
    ev_doc = json.loads((out / "events.json").read_text(encoding="utf-8"))
    events, chunks = ev_doc["events"], ev_doc["chunks"]
    with np.load(out / "signals.npz", allow_pickle=False) as z:
        sig = {k: z[k] for k in z.files}
    meta = take_meta(take_id, files, sync, p)
    smeta = sheet_meta(meta, out)       # what the VLM's frames are read from
    faces = load_faces(out)
    if faces is not None:
        register(meta, faces)
        register(smeta, faces)
    rect = cal = None
    if (out / "calibration_used.json").exists():
        from .calib import load_used, make_rectifier
        cal = load_used(out)
        rect = make_rectifier(cal, int(h["work_size"][0]) if "work_size" in h else p.work_width, maps=False)
    from .models import ffs_available
    cal_ok = (json.loads((out / "calibration_used.json").read_text(encoding="utf-8")).get("robophi", {}).get("check", {}).get("verdict") in ("OK", "CHECK")
              if cal is not None else False)
    # the learned matcher needs well-rectified eyes like any matcher: no verdict from a take that failed its calibration check
    touch_on = p.depth_check == "ffs" and cal_ok and ffs_available() and (out / "proxy.json").exists()
    budget_left = {"touch": 0.0, "masks": 0.0}       # per-minute budgets, carried over from chunk to chunk
    tracks = hand_tracks(h, rect)
    by_t = {round(e["t_s"], 4): e for e in events}
    ev_by_id = {e["id"]: e for e in events}
    streaming = refine is not None and hasattr(refine, "submit")
    if client is None and cfg.vlm.provider != "none":
        client = make_client(cfg.vlm.provider, cfg.vlm.request_timeout_s, cfg.vlm.thinking_level)
    runner = VLMRunner(client, cfg.vlm) if client is not None else None
    log: list[dict] = []
    scene = Scene()
    outline: list[dict] = []
    if runner is not None and chunks:
        # EgoANT-style first look at the whole take (the scene call, which was made anyway, now also outlines the steps)
        scene, outline = outline_take(runner, cfg.vlm.bulk_model, SYSTEM, smeta, chunks[0]["start_s"], chunks[-1]["end_s"], cfg.sheet)
    task = task or scene.task
    octx = outline_text(outline)
    totals = {"judged": 0, "judge_calls": 0, "touch_checked": 0, "touch_disputed": 0, "objects_asked": 0}
    segments: list[Segment] = []
    lanes: dict[str, list[HandAction]] = {side: [] for side in SIDES}
    for i, c in enumerate(chunks):
        evs = [e for e in events if c["start_s"] <= e["t_s"] < c["end_s"]]
        entry = {"chunk": c["id"], "start_s": c["start_s"], "end_s": c["end_s"], "hands_seen": c["hands_seen"],
                 "stereo_share": c["stereo_share"], "events": len(evs)}
        prefix = f"c{c['id']:03d}_"
        if not c["active"]:
            entry.update(decision="idle", reason=f"hands seen in {c['hands_seen']:.0%} of frames and no hand events")
            for side in SIDES:
                lanes[side] += fill(c["start_s"], c["end_s"], side, h, sig, p)
            log.append(entry)
            if progress:
                progress(i + 1, len(chunks))
            continue
        raw_hands: dict = {}
        if runner is None:
            segs, err = fallback_steps(c, evs, cfg.segment.min_segment_s, prefix), "no model"
            entry.update(decision="no_vlm", reason="no model configured: cut at grasp/release/contact events", steps=len(segs))
        else:
            segs, raw_hands, notes, err = label_chunk(runner, smeta, c, evs, tracks, task, cfg, prefix, octx)
            if err:
                segs = fallback_steps(c, evs, cfg.segment.min_segment_s, prefix)
            entry.update(decision="label", reason="activity: bulk model chose steps among measured events" if not err else f"model failed ({err}): cut at events",
                         steps=len(segs), notes=notes)
        for s in segs:
            check_segment(s, h, sig, evs, p)
        # each hand's own lane
        chunk_lanes: dict[str, list[HandAction]] = {}
        for side in SIDES:
            if err or runner is None:
                chunk_lanes[side] = fill(c["start_s"], c["end_s"], side, h, sig, p, label_moving=True)
            else:
                chunk_lanes[side], hn = build_lane(c, side, raw_hands.get(side, []), evs, _resolver(c), h, sig, p, cfg.vlm.bulk_model)
                entry.setdefault("notes", []).extend(hn)
            for x in chunk_lanes[side]:
                check_action(x, h, sig, evs, p)
        cross_hand_check(chunk_lanes, sig)
        minutes = (c["end_s"] - c["start_s"]) / 60.0
        if touch_on and runner is not None and not err:
            # learned-depth second opinion on the touch edges these labels use, most doubtful first, within budget
            budget_left["touch"] += p.depth_checks_per_min * minutes
            used = {k for sd in SIDES for x in chunk_lanes[sd] if x.source == "vlm" for k in (x.start_event, x.end_event)}
            used |= {sg.start_boundary.strip().upper() for sg in segs} | {sg.end_boundary.strip().upper() for sg in segs}
            from .verify import check_touches, touch_events
            chosen = touch_events([e for e in evs if e["id"] in used], h, p, int(budget_left["touch"]))
            got = check_touches(out, cal, h, chosen, p)
            budget_left["touch"] -= len(chosen)
            totals["touch_checked"] += len(got)
            totals["touch_disputed"] += sum(not v["agrees"] for v in got.values())
            entry["touch_checks"] = {k: v["agrees"] for k, v in got.items()}
            for sd in SIDES:
                for x in chunk_lanes[sd]:
                    for k in (x.start_event, x.end_event):
                        if k in got and (not x.touch_check or not got[k]["agrees"]):
                            x.touch_check = {"event": k, **got[k]}
                    if x.touch_check:
                        check_action(x, h, sig, evs, p)
            for sg in segs:
                for k in (sg.start_boundary.strip().upper(), sg.end_boundary.strip().upper()):
                    if k in got and not any(ch.name == "touch_confirmed" for ch in sg.checks):
                        sg.checks.append(Check(name="touch_confirmed", status="pass" if got[k]["agrees"] else "warn", detail=got[k]["detail"]))
                        if not got[k]["agrees"]:
                            sg.confidence = round(max(0.0, sg.confidence - 0.1), 3)
                            sg.needs_review = sg.needs_review or sg.confidence < 0.6
        hand_esc = hand_skip = 0
        judged_now = 0
        if runner is not None and not err and p.judge:
            # EgoANT-style selector: one call for this chunk's doubtful hand actions
            doubtful = pick_for_judge(chunk_lanes, p.judge_below, p.judge_max_items)
            if doubtful:
                judged_now = judge_chunk(runner, cfg.vlm.strong_model, SYSTEM, smeta, doubtful, tracks,
                                         lambda x: hand_evidence(x, sig, evs, KIND_TEXT, _metric), cfg.sheet, octx)
                totals["judge_calls"] += 1
                totals["judged"] += judged_now
                entry["judged"] = judged_now
                for x in doubtful:
                    if x.judged:
                        check_action(x, h, sig, evs, p)
                        x.escalated = True
        if runner is not None and not err and (not p.judge or not judged_now):
            for side in SIDES:
                for x in chunk_lanes[side]:
                    if x.source == "vlm" and not x.judged and any(ch.status == "fail" for ch in x.checks):
                        ok = relabel_hand(runner, cfg.vlm.strong_model, smeta, x, tracks,
                                          hand_evidence(x, sig, evs, KIND_TEXT, _metric) + "\nWhy it was flagged: "
                                          + "; ".join(ch.detail for ch in x.checks if ch.status == "fail"), SYSTEM, cfg.sheet)
                        if ok is None:
                            hand_skip += 1
                        else:
                            hand_esc += 1
                            check_action(x, h, sig, evs, p)
        for side in SIDES:
            lanes[side] += chunk_lanes[side]
        entry.update(hand_actions=sum(1 for sd in SIDES for x in chunk_lanes[sd] if x.source == "vlm"),
                     hand_review=sum(1 for sd in SIDES for x in chunk_lanes[sd] if x.needs_review))
        if runner is not None:
            low3d = c["stereo_share"] < p.min_stereo_conf
            escalated, dropped, skipped = 0, 0, 0
            keep = []
            for j, s in enumerate(segs):
                failed = any(ch.status == "fail" for ch in s.checks)
                # few hands in 3D means less measured evidence, not a wrong label: only doubtful steps get a second look
                if s.labeler_model and (failed or (low3d and s.confidence < p.judge_below)):
                    ok = relabel(runner, cfg.vlm.strong_model, smeta, s, segs[j - 1] if j else None,
                                 segs[j + 1] if j + 1 < len(segs) else None, tracks, evidence(s, sig, evs), cfg)
                    if ok is None:
                        skipped += 1
                    elif ok is False:
                        dropped += 1
                        continue
                    else:
                        escalated += 1
                        check_segment(s, h, sig, evs, p)
                keep.append(s)
            segs = keep
            if escalated or dropped or skipped or hand_esc or hand_skip or judged_now:
                why = "hands mostly not seen in 3D" if low3d else "a measured check failed"
                parts = []
                if escalated or dropped:
                    parts.append(f"reviewed {escalated + dropped} step(s)" + (f", dropped {dropped}" if dropped else ""))
                if hand_esc:
                    parts.append(f"re-described {hand_esc} hand action(s)")
                if judged_now:
                    parts.append(f"judged {judged_now} doubtful hand action(s) in one call")
                if skipped or hand_skip:
                    parts.append(f"{skipped + hand_skip} skipped (request budget or failure)")
                entry.update(decision="escalate", reason=f"{why}: strong model " + "; ".join(parts),
                             escalated=escalated, dropped=dropped, skipped=skipped + hand_skip, hand_escalated=hand_esc)
        segments += segs
        if streaming:
            # measure this chunk's boundaries while the model works on the next; events near the chunk's end wait,
            # because the next chunk's brackets can reach back into those frames
            objs = []
            if p.segmentation != "none":
                from .verify import object_requests
                budget_left["masks"] += p.masks_per_min * minutes
                objs = object_requests(chunk_lanes, h, int(budget_left["masks"]))
                budget_left["masks"] -= len(objs)
                totals["objects_asked"] += len(objs)
            refine.submit(_wanted(segs, chunk_lanes, by_t, ev_by_id), hold_from=c["end_s"] - 1.0, objects=objs)
        entry["steps"] = len(segs)
        entry["needs_review"] = sum(s.needs_review for s in segs)
        log.append(entry)
        if progress:
            progress(i + 1, len(chunks))
    # exact frames for the boundaries the steps use
    fps = sync.fps
    for side in SIDES:
        lanes[side] = merge_lane(lanes[side])
    objects: dict = {}
    if streaming:
        snaps = refine.finish()
        objects = getattr(refine, "objects", {}) or {}
    else:
        wanted = _wanted(segments, lanes, by_t, ev_by_id)
        snaps = refine(wanted) if (refine is not None and wanted) else {}
    for s in segments:
        for end in ("start", "end"):
            t = getattr(s, f"{end}_s")
            e = by_t.get(round(t, 4))
            new_t, snap = t, ""
            if e is not None:
                if e["kind"] in ("impact", "head_turn"):
                    snap = "frame"   # IMU events are measured at 400 Hz already
                elif e["id"] in snaps:
                    new_t, snap = snaps[e["id"]]
            setattr(s, f"{end}_s", round(new_t, 4))
            setattr(s, f"{end}_snap", snap)
        s.start_frame = int(round(s.start_s * fps))
        s.end_frame = max(s.start_frame + 1, int(round(s.end_s * fps)))
    for side in SIDES:
        snap_lane(lanes[side], ev_by_id, snaps, fps)
    for o in objects.values():               # held-object boxes onto the action they were taken in
        x = action_at_t(lanes[o["hand"]], o["t"])
        if x is not None and x.source == "vlm" and o["score"] >= x.object_score:
            x.object_box, x.object_score, x.object_t = o["box"], o["score"], o["t"]
    hand_doc = {"task": task, "fps": fps, "verbs_note": "verb is from the fixed hand-verb list; action is the free phrase",
                **{side: [x.model_dump() for x in lanes[side]] for side in SIDES}}
    (out / "hand_actions.json").write_text(json.dumps(hand_doc, indent=1), encoding="utf-8")
    ann = EpisodeAnnotation(meta=meta, segments=segments, scene=scene, hand_backend="mediapipe-stereo",
                            candidates=[BoundaryCandidate(id=e["id"], t_s=e["t_s"], kind=e["kind"], hand=e["hand"], strength=e["strength"])
                                        for e in events if e["kind"] in MONO_KINDS],
                            stats={"pipeline": "stereo", "chunks": len(chunks), "outline": outline,
                                   "second_opinions": {**totals, "objects_found": len(objects)}, "router": {d: sum(1 for x in log if x.get("decision") == d)
                                                                                           for d in ("idle", "label", "escalate", "no_vlm")},
                                   "vlm_live_calls": runner.live_calls if runner else 0, "vlm_skipped": runner.skipped if runner else 0},
                            cost=runner.costs() if runner else [])
    (out / "annotation.json").write_text(ann.model_dump_json(indent=1), encoding="utf-8")
    with (out / "router_log.jsonl").open("w", encoding="utf-8") as f:
        for e in log:
            f.write(json.dumps(e) + "\n")
    return {"steps": len(segments), "needs_review": sum(s.needs_review for s in segments),
            "hand_actions": {side: sum(1 for x in lanes[side] if x.source == "vlm") for side in SIDES},
            "hand_review": sum(1 for side in SIDES for x in lanes[side] if x.needs_review), **ann.stats["router"],
            "second_opinions": ann.stats["second_opinions"], "usd": round(sum(c.usd for c in ann.cost), 4)}

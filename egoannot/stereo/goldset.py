"""Gold labels for stereo takes, and scoring the machine against them.

Three kinds of gold, each made by a person in the Stereo tab:
  steps         the single-camera review format and freeze (egoannot/review.py, egoannot/gold.py) on the
                take's own annotation.json; stored in the take's gold.json
  hand actions  every model-made action in the left and right lanes accepted, corrected or rejected, missed
                actions added; stored in gold_stereo.json["hand_actions"]
  3D hands      on 20 fixed frames, the wrist and five fingertips clicked in BOTH eyes. The two clicks of a
                point are triangulated with the take's calibration, so the gold is metric and the machine's 3D
                hands are scored in millimetres. Stored in gold_stereo.json["frames"] / ["hands3d"]

The machine's ORIGINAL output is always what is scored (hand_actions.json, hands3d.npz, annotation.json),
never the reviewed version. Gold made by correcting the machine leans towards it, so answers made from
scratch are reported on their own.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import cv2
import numpy as np

from ..metrics import match_segments
from ..schema import HAND_VERBS, SIDES
from .hands3d import MONO, NONE, STEREO

GOLD_STEREO = "gold_stereo.json"
HAND_REVIEW = "hand_review.json"
FRAMES_DIR = "gold_frames"
POINTS = (0, 4, 8, 12, 16, 20)
POINT_NAMES = ("wrist", "thumb tip", "index tip", "middle tip", "ring tip", "little tip")
N_FRAMES = 20
FRAME_WIDTH = 1280
LANE_ID = re.compile(r"^[LR]\d{4}$")
ADDED_ID = re.compile(r"^a\d{1,6}$")
NOT_ACTING = ("idle", "absent")


def _read(p: Path, default):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write(p: Path, data) -> None:
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(p)


def load_sgold(out: Path) -> dict:
    g = _read(Path(out) / GOLD_STEREO, {})
    return {"hand_actions": g.get("hand_actions"), "frames": g.get("frames"), "hands3d": g.get("hands3d") or {}}


def save_sgold(out: Path, g: dict) -> None:
    _write(Path(out) / GOLD_STEREO, g)


# ---------------------------------------------------------------- hand-action review and gold
def lanes_of(out: Path) -> dict:
    return _read(Path(out) / "hand_actions.json", {"task": "", "left": [], "right": []})


def model_items(lanes: dict) -> dict[str, dict]:
    """The lane items a person has to decide on: the ones a model (or the motion fallback) made."""
    return {x["id"]: x for s in SIDES for x in lanes.get(s, []) if x.get("source") in ("vlm", "measured")}


def load_hand_review(out: Path) -> dict:
    return {"version": 0, "saved": 0.0, "items": {}, "added": {}, **_read(Path(out) / HAND_REVIEW, {})}


def _times(e: dict, dur: float) -> tuple[float, float] | None:
    if not all(isinstance(e.get(k), (int, float)) for k in ("start_s", "end_s")):
        return None
    a, b = round(min(max(float(e["start_s"]), 0.0), dur), 4), round(min(max(float(e["end_s"]), 0.0), dur), 4)
    return (a, b) if b - a >= 0.05 else None


def clean_hand_review(r: dict, lanes: dict, dur: float) -> dict:
    ids = model_items(lanes)
    items = {}
    for k, e in (r.get("items") or {}).items():
        if k not in ids or not isinstance(e, dict):
            continue
        o = {}
        if e.get("decision") in ("accepted", "rejected"):
            o["decision"] = e["decision"]
        if isinstance(e.get("action"), str) and e["action"].strip():
            o["action"] = e["action"].strip()[:200]
        if e.get("verb") in HAND_VERBS:
            o["verb"] = e["verb"]
        if isinstance(e.get("object"), str):
            o["object"] = e["object"].strip()[:100]
        tt = _times(e, dur)
        if tt:
            o["start_s"], o["end_s"] = tt
        if o:
            items[k] = o
    added = {}
    for k, e in (r.get("added") or {}).items():
        if not ADDED_ID.match(str(k)) or not isinstance(e, dict) or e.get("hand") not in SIDES:
            continue
        tt = _times(e, dur)
        if not tt:
            continue
        added[k] = {"hand": e["hand"], "start_s": tt[0], "end_s": tt[1],
                    "action": (e.get("action") or "").strip()[:200] if isinstance(e.get("action"), str) else "",
                    "verb": e["verb"] if e.get("verb") in HAND_VERBS else "other",
                    "object": (e.get("object") or "").strip()[:100] if isinstance(e.get("object"), str) else ""}
    return {"items": items, "added": added}


def save_hand_review(out: Path, lanes: dict, r: dict, dur: float, base_version: int | None = None) -> dict:
    cur = load_hand_review(out)
    if base_version is not None and base_version != cur["version"]:
        raise ValueError(f"the hand review was saved elsewhere (version {cur['version']}); reload to see it")
    new = {"version": cur["version"] + 1, "saved": time.time(), **clean_hand_review(r, lanes, dur)}
    _write(Path(out) / HAND_REVIEW, new)
    return new


def hand_undecided(lanes: dict, r: dict) -> list[str]:
    return [k for k in model_items(lanes) if (r.get("items", {}).get(k) or {}).get("decision") not in ("accepted", "rejected")]


def reviewed_lanes(lanes: dict, r: dict) -> dict[str, list[dict]]:
    """Each hand's ACTING items after review: kept model items with their corrections, plus added ones."""
    out = {s: [] for s in SIDES}
    entries = r.get("items", {})
    for k, x in model_items(lanes).items():
        e = entries.get(k, {})
        if e.get("decision") == "rejected":
            continue
        y = {**x, **{f: e[f] for f in ("action", "verb", "object", "start_s", "end_s") if f in e}}
        if y["verb"] in NOT_ACTING:
            continue
        out[x["hand"]].append({"id": k, "start_s": y["start_s"], "end_s": y["end_s"], "action": y["action"], "verb": y["verb"],
                               "object": y["object"], "source": "machine",
                               "label_changed": "action" in e and e["action"] != x["action"],
                               "verb_changed": "verb" in e and e["verb"] != x["verb"],
                               "object_changed": "object" in e and e["object"] != x["object"],
                               "edges_moved": "start_s" in e or "end_s" in e})
    for k, a in r.get("added", {}).items():
        if a["verb"] not in NOT_ACTING:
            out[a["hand"]].append({"id": k, **{f: a[f] for f in ("start_s", "end_s", "action", "verb", "object")}, "source": "added",
                                   "label_changed": False, "verb_changed": False, "object_changed": False, "edges_moved": False})
    for s in SIDES:
        out[s].sort(key=lambda x: x["start_s"])
    return out


def freeze_hand_actions(out: Path, lanes: dict, r: dict) -> dict:
    left = hand_undecided(lanes, r)
    if left:
        raise ValueError(f"{len(left)} hand action{'s' if len(left) != 1 else ''} still to accept or reject")
    rl = reviewed_lanes(lanes, r)
    blank = [x["id"] for s in SIDES for x in rl[s] if not x["action"]]
    if blank:
        raise ValueError(f"{len(blank)} kept hand action{'s' if len(blank) != 1 else ''} without a description")
    g = load_sgold(out)
    items = model_items(lanes)
    g["hand_actions"] = {"review_version": r.get("version", 0), "made": time.time(),
                         "machine_actions": sum(1 for x in items.values() if x["verb"] not in NOT_ACTING),
                         "rejected": sum((r["items"].get(k) or {}).get("decision") == "rejected" for k in items),
                         "items": rl}
    save_sgold(out, g)
    return g["hand_actions"]


# ---------------------------------------------------------------- 3D hand frames
def pick_frames(h: dict, n: int = N_FRAMES) -> list[dict]:
    """n analysed frames spread evenly through the processed range (deterministic)."""
    t = np.asarray(h["t"], float)
    if not len(t):
        return []
    picks: list[int] = []
    for k in range(n):
        target = t[0] + (k + 0.5) / n * (t[-1] - t[0])
        j = int(np.argmin(np.abs(t - target)))
        if j not in picks:
            picks.append(j)
    return [{"i": i, "row": j, "t_s": round(float(t[j]), 4), "pair": int(h["k"][j])} for i, j in enumerate(picks)]


def extract_frames(out: Path, files: dict, sync, frames: list[dict], width: int = FRAME_WIDTH) -> None:
    """Both eyes of each check frame as JPEGs (faces blurred), in ONE forward pass over the originals."""
    from ..privacy import FaceDetector, blur
    from .frames import _resize, _Seq
    d = Path(out) / FRAMES_DIR
    d.mkdir(exist_ok=True)
    need = sorted((f for f in frames if not ((d / f"{f['i']:02d}_L.jpg").exists() and (d / f"{f['i']:02d}_R.jpg").exists())),
                  key=lambda f: f["pair"])
    if not need:
        return
    det = FaceDetector()
    k0 = need[0]["pair"]
    L, R = _Seq(files["video_L"], int(sync.iL[k0])), _Seq(files["video_R"], int(sync.iR[k0]))
    try:
        for f in need:
            k = f["pair"]
            for eye, seq, idx in (("L", L, sync.iL), ("R", R, sync.iR)):
                img = seq.read(int(idx[k]), True)
                if img is None:
                    raise IOError(f"could not read frame {k} of the {eye} eye")
                img = _resize(img, width)
                cv2.imwrite(str(d / f"{f['i']:02d}_{eye}.jpg"), blur(img, det.detect(img)[0]), [cv2.IMWRITE_JPEG_QUALITY, 92])
    finally:
        L.close()
        R.close()


def check_frames(out: Path, h: dict) -> list[dict]:
    """The take's 3D check frames, fixed in gold_stereo.json the first time they are asked for."""
    g = load_sgold(out)
    if not g["frames"]:
        g["frames"] = pick_frames(h)
        save_sgold(out, g)
    return g["frames"]


def machine_frame(h: dict, row: int) -> dict:
    """The machine's wrist and fingertips at a check frame: 2D per eye (normalised raw coords), 3D, mode."""
    out = {}
    for s in SIDES:
        mode = int(h[f"mode_{s}"][row])
        kl, kr, X = h[f"kpL_{s}"][row], h[f"kpR_{s}"][row], h[f"X_{s}"][row]
        out[s] = {"mode": ["none", "stereo", "mono", "rejected"][mode],
                  "L": None if np.isnan(kl[0, 0]) else np.round(kl[list(POINTS)], 4).tolist(),
                  "R": None if np.isnan(kr[0, 0]) else np.round(kr[list(POINTS)], 4).tolist(),
                  "X": np.round(X[list(POINTS)], 4).tolist() if mode in (STEREO, MONO) and not np.isnan(X[list(POINTS)]).all() else None}
    return out


def _pt(v) -> list | None:
    if v is None:
        return None
    if not isinstance(v, (list, tuple)) or len(v) != 2 or not all(isinstance(x, (int, float)) for x in v):
        raise ValueError("an eye's point is [x, y] (fractions of the image) or null when that eye cannot see it")
    return [round(min(max(float(v[0]), 0.0), 1.0), 5), round(min(max(float(v[1]), 0.0), 1.0), 5)]


def clean_hand3d(e) -> dict:
    """{"visible": bool, "points": [{"L": [x,y]|null, "R": [x,y]|null}, ...6]}"""
    if not isinstance(e, dict) or not isinstance(e.get("visible"), bool):
        raise ValueError("each hand needs visible: true or false")
    if not e["visible"]:
        return {"visible": False, "points": None}
    pts = e.get("points")
    if not isinstance(pts, list) or len(pts) != len(POINTS):
        raise ValueError(f"a visible hand needs {len(POINTS)} points: {', '.join(POINT_NAMES)}")
    return {"visible": True, "points": [{"L": _pt((p or {}).get("L")), "R": _pt((p or {}).get("R"))} for p in pts]}


def gold_points3d(rect, hand: dict) -> list[dict | None]:
    """Triangulate each point clicked in both eyes. Returns per point {X (m, rectified left frame), row_px} or None."""
    out: list[dict | None] = []
    w, hgt = rect.size
    for p in hand["points"] if hand.get("visible") else []:
        if not p["L"] or not p["R"]:
            out.append(None)
            continue
        a = rect.points(np.array([p["L"]]) * [w, hgt], 0)[0]
        b = rect.points(np.array([p["R"]]) * [w, hgt], 1)[0]
        X = rect.triangulate(np.array([a[0]]), np.array([(a[1] + b[1]) / 2]), np.array([b[0]]))[0]
        out.append(None if np.isnan(X).any() else {"X": np.round(X, 5).tolist(), "row_px": round(float(abs(a[1] - b[1])), 2)})
    return out


def save_answer3d(out: Path, i: int, answer: dict, rect) -> dict:
    g = load_sgold(out)
    if not g["frames"] or not any(f["i"] == i for f in g["frames"]):
        raise KeyError(f"no check frame {i}")
    a = {s: clean_hand3d(answer.get(s)) for s in SIDES}
    for s in SIDES:
        a[s]["X"] = gold_points3d(rect, a[s]) if a[s]["visible"] else None
    a.update(from_machine=bool(answer.get("from_machine", True)), saved=time.time())
    g["hands3d"][str(i)] = a
    save_sgold(out, g)
    return a


def epipolar(cal, eye: str, x: float, y: float, z_min: float = 0.1, z_max: float = 1.5, n: int = 48) -> list[list[float]]:
    """Where a point clicked in one eye can appear in the other eye (a curve, as the lenses are fisheye):
    its ray, sampled from z_min to z_max metres, projected into the other eye. Normalised raw coordinates."""
    W, H = cal.size
    src, dst = (0, 1) if eye == "L" else (1, 0)
    ray = cv2.fisheye.undistortPoints(np.array([[[x * W, y * H]]], np.float64), cal.K[src], cal.D[src]).reshape(2)
    zs = np.geomspace(z_min, z_max, n)
    P = np.c_[ray[0] * zs, ray[1] * zs, zs]
    if src == 0:
        Pd = P @ cal.R.T + cal.T                  # cam0 -> cam1
    else:
        Pd = (P - cal.T) @ cal.R                  # cam1 -> cam0
    Pd = Pd[Pd[:, 2] > 1e-3]
    uv = cv2.fisheye.projectPoints(Pd.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), cal.K[dst], cal.D[dst])[0].reshape(-1, 2)
    keep = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    return np.round(uv[keep] / [W, H], 5).tolist()


# ---------------------------------------------------------------- scoring
def _words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (s or "").lower()) if w not in {"the", "a", "an", "of", "to", "from", "into", "in", "on"}}


def _same_object(a: str, b: str) -> bool:
    wa, wb = _words(a), _words(b)
    if not wa and not wb:
        return True
    return bool(wa and wb) and (wa <= wb or wb <= wa or len(wa & wb) / len(wa | wb) >= 0.5)


def score_hand_actions(lanes: dict, gold: dict, fps: float) -> dict:
    """Machine lanes (original) against the gold lanes, per hand and together."""
    acc = {"pred": 0, "gold": 0, "tp": 0, "verb_ok": 0, "object_ok": 0, "edge_ms": [], "frames": 0, "frames_agree": 0}
    for s in SIDES:
        pred = [x for x in lanes.get(s, []) if x.get("verb") not in NOT_ACTING]
        gl = gold["items"].get(s, [])
        acc["pred"] += len(pred)
        acc["gold"] += len(gl)
        for i, j, _ in match_segments([(x["start_s"], x["end_s"]) for x in pred], [(x["start_s"], x["end_s"]) for x in gl], 0.5):
            p, g = pred[i], gl[j]
            acc["tp"] += 1
            acc["verb_ok"] += p["verb"] == g["verb"]
            acc["object_ok"] += _same_object(p["object"], g["object"])
            acc["edge_ms"] += [abs(p["start_s"] - g["start_s"]) * 1000, abs(p["end_s"] - g["end_s"]) * 1000]
        # frame by frame over the gold span: does the machine say the same verb (or nothing) as the gold?
        span = [x for x in lanes.get(s, [])] + gl
        if span:
            t0, t1 = min(x["start_s"] for x in span), max(x["end_s"] for x in span)
            for t in np.arange(t0, t1, 1.0 / fps):
                pv = next((x["verb"] for x in pred if x["start_s"] <= t < x["end_s"]), "none")
                gv = next((x["verb"] for x in gl if x["start_s"] <= t < x["end_s"]), "none")
                acc["frames"] += 1
                acc["frames_agree"] += pv == gv
    return acc


def _summary_actions(acc: dict, labels: dict, fps: float) -> dict:
    r = lambda a, b: round(a / b, 4) if b else None  # noqa: E731
    p, g, tp = acc["pred"], acc["gold"], acc["tp"]
    pr, rc = r(tp, p), r(tp, g)
    e = np.asarray(acc["edge_ms"], float)
    return {"pred": p, "gold": g, "matched": tp, "precision": pr, "recall": rc,
            "f1": round(2 * pr * rc / (pr + rc), 4) if pr and rc else 0.0,
            "verb_accuracy": r(acc["verb_ok"], tp), "object_accuracy": r(acc["object_ok"], tp),
            "frame_verb_agreement": r(acc["frames_agree"], acc["frames"]),
            "edge_error_ms": {"median": round(float(np.median(e)), 1) if len(e) else None,
                              "within_1_frame": r(int((e <= 1000 / fps + 1e-6).sum()), len(e)),
                              "within_100ms": r(int((e <= 100).sum()), len(e)), "within_300ms": r(int((e <= 300).sum()), len(e))},
            "labels": {**labels, "kept_rate": r(labels["kept"], labels["machine_actions"]),
                       "description_kept_rate": r(labels["description_kept"], labels["kept"]),
                       "missed_rate": r(labels["added"], labels["kept"] + labels["added"])}}


def score_hands3d(h: dict, g: dict) -> dict:
    """Per check frame and hand: found / missed / false / swapped, and errors of the machine's points."""
    acc = {"frames": 0, "tp": 0, "fn": 0, "fp": 0, "tn": 0, "swapped": 0, "mm": [], "mm_stereo": [], "mm_mono": [],
           "depth_mm": [], "px_L": [], "px_R": [], "per_point": [[] for _ in POINTS], "scratch_mm": [], "scratch_frames": 0}
    rows = {f["i"]: f for f in g["frames"] or []}
    for key, ans in g["hands3d"].items():
        f = rows.get(int(key))
        if f is None:
            continue
        acc["frames"] += 1
        acc["scratch_frames"] += not ans.get("from_machine", True)
        m = machine_frame(h, f["row"])
        for s in SIDES:
            gv, mv = ans[s]["visible"], m[s]["mode"] != "none"
            acc["tp" if gv and mv else "fn" if gv else "fp" if mv else "tn"] += 1
            if not (gv and mv):
                continue
            other = SIDES[1 - SIDES.index(s)]
            gL = [p["L"] for p in ans[s]["points"]]
            mL = m[s]["L"]
            if mL is not None and ans[other]["visible"]:
                oL = [p["L"] for p in ans[other]["points"]]
                ds = [np.hypot(*np.subtract(a, b)) for a, b in zip(mL, gL) if b]
                do = [np.hypot(*np.subtract(a, b)) for a, b in zip(mL, oL) if b]
                if ds and do and np.median(do) < np.median(ds):   # the machine's hand sits on the other gold hand
                    acc["swapped"] += 1
                    continue
            for eye, W in (("L", 1920), ("R", 1920)):
                mp = m[s][eye]
                if mp is None:
                    continue
                for a, p in zip(mp, ans[s]["points"]):
                    if p[eye]:
                        acc[f"px_{eye}"].append(float(np.hypot((a[0] - p[eye][0]) * W, (a[1] - p[eye][1]) * W * 9 / 16)))
            if m[s]["X"] is None or not ans[s].get("X"):
                continue
            for k, (mx, gx) in enumerate(zip(m[s]["X"], ans[s]["X"])):
                if gx is None or mx is None or np.isnan(mx).any():
                    continue
                err = float(np.linalg.norm(np.subtract(mx, gx["X"]))) * 1000
                acc["mm"].append(err)
                acc[f"mm_{m[s]['mode']}"].append(err)
                acc["depth_mm"].append(abs(mx[2] - gx["X"][2]) * 1000)
                acc["per_point"][k].append(err)
                if not ans.get("from_machine", True):
                    acc["scratch_mm"].append(err)
    return acc


def _summary3d(acc: dict) -> dict:
    r = lambda a, b: round(a / b, 4) if b else None  # noqa: E731
    med = lambda v: round(float(np.median(v)), 1) if len(v) else None  # noqa: E731
    mm = np.asarray(acc["mm"], float)
    return {"frames": acc["frames"], "found": r(acc["tp"], acc["tp"] + acc["fn"]), "false_hands": acc["fp"], "missed": acc["fn"],
            "swapped": acc["swapped"], "point_error_mm": med(mm), "point_error_mm_stereo": med(acc["mm_stereo"]),
            "point_error_mm_one_eye": med(acc["mm_mono"]), "depth_error_mm": med(acc["depth_mm"]),
            "within_10mm": r(int((mm <= 10).sum()), len(mm)), "within_20mm": r(int((mm <= 20).sum()), len(mm)),
            "pixel_error_left": med(acc["px_L"]), "pixel_error_right": med(acc["px_R"]),
            "per_point_mm": {n: med(v) for n, v in zip(POINT_NAMES, acc["per_point"])},
            "points": int(len(mm)), "scratch_frames": acc["scratch_frames"], "point_error_mm_from_scratch": med(acc["scratch_mm"])}


def evaluate_stereo_gold(out_root: Path) -> dict:
    """Score every stereo take that has gold."""
    from ..gold import evaluate_gold
    out_root = Path(out_root)
    steps = evaluate_gold(out_root)
    act = {"pred": 0, "gold": 0, "tp": 0, "verb_ok": 0, "object_ok": 0, "edge_ms": [], "frames": 0, "frames_agree": 0}
    labels = {"machine_actions": 0, "rejected": 0, "kept": 0, "description_kept": 0, "added": 0}
    h3 = None
    has_actions = False
    per_take, fps = [], 30.0
    for d in sorted(p for p in out_root.iterdir() if p.is_dir() and (p / GOLD_STEREO).exists()):
        g = load_sgold(d)
        row = {"take": d.name}
        if g["hand_actions"]:
            has_actions = True
            lanes = lanes_of(d)
            fps = float(lanes.get("fps") or fps)
            a = score_hand_actions(lanes, g["hand_actions"], fps)
            for k in act:
                act[k] += a[k]
            kept = [x for s in SIDES for x in g["hand_actions"]["items"][s] if x["source"] == "machine"]
            lab = {"machine_actions": g["hand_actions"]["machine_actions"], "rejected": g["hand_actions"]["rejected"], "kept": len(kept),
                   "description_kept": sum(not x["label_changed"] for x in kept),
                   "added": sum(x["source"] == "added" for s in SIDES for x in g["hand_actions"]["items"][s])}
            for k in labels:
                labels[k] += lab[k]
            row["hand_actions"] = _summary_actions(a, lab, fps)
        if g["hands3d"] and (d / "hands3d.npz").exists():
            with np.load(d / "hands3d.npz", allow_pickle=False) as z:
                h = {k: z[k] for k in z.files}
            s3 = score_hands3d(h, g)
            if h3 is None:
                h3 = {k: ([[] for _ in POINTS] if k == "per_point" else [] if isinstance(v, list) else 0) for k, v in s3.items()}
            for k, v in s3.items():
                if k == "per_point":
                    for j in range(len(POINTS)):
                        h3[k][j] += v[j]
                else:
                    h3[k] += v
            row["hands3d"] = _summary3d(s3)
        per_take.append(row)
    return {"takes": len(per_take), "steps": steps["steps"], "hand_actions": _summary_actions(act, labels, fps) if has_actions else None,
            "hands3d": _summary3d(h3) if h3 else None, "per_take": per_take,
            "note": "Gold made by correcting the machine leans towards it; treat these as upper bounds until some takes are labelled from scratch."}

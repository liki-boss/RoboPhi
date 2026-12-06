"""Second opinions from the learned models, spent only where a label depends on them (budgeted per minute).

touch edges   a step or hand action that starts or ends at a contact event rests on "the fingertip reached /
              left the surface". The stereo matcher (SGBM) decided that; Fast-FoundationStereo re-measures the
              fingertip-to-surface gap on the event's frame (both proxies, rectified, a strip around the hand).
              The edges nearest the trigger (the most doubtful) are checked first. A disagreement does not move the
              edge: it becomes a warned check, which sends the action to the judge and shows it in review.
held objects  which hand actions get a SAM 2.1 object box (the box itself is made in refine.Refiner's pass over
              the originals, which reads those frames anyway).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .calib import make_rectifier
from .depth import surface_gap_mm
from .hands3d import STEREO

CONTACT = ("contact_start", "contact_end")


class ProxyPair:
    """Both eyes' proxy videos (seekable, faces already blurred), read by take time."""

    def __init__(self, out: Path) -> None:
        d = json.loads((out / "proxy.json").read_text(encoding="utf-8"))
        self.t = np.asarray(d["t"], float)
        self.caps = {e: cv2.VideoCapture(str(out / f"proxy_{e}.mp4")) for e in "LR"}

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray] | None:
        j = int(np.argmin(np.abs(self.t - t))) if len(self.t) else -1
        if j < 0 or abs(self.t[j] - t) > 0.04:
            return None
        out = []
        for e in "LR":
            c = self.caps[e]
            c.set(cv2.CAP_PROP_POS_FRAMES, j)
            ok, img = c.read()
            if not ok:
                return None
            out.append(img)
        return out[0], out[1]

    def close(self) -> None:
        for c in self.caps.values():
            c.release()


def touch_events(events: list[dict], h: dict, p, budget: int) -> list[dict]:
    """The contact events worth a learned-depth check, most doubtful first (SGBM gap closest to the trigger)."""
    cand = []
    for e in events:
        if e["kind"] not in CONTACT or not e.get("hand"):
            continue
        row = int(np.argmin(np.abs(h["t"] - e["t_s"])))
        if abs(h["t"][row] - e["t_s"]) > 1e-3 or h[f"mode_{e['hand']}"][row] != STEREO:
            continue
        g = float(h[f"gap_{e['hand']}"][row])
        cand.append((abs(g - p.proximity_mm) if np.isfinite(g) else 0.0, row, g, e))
    cand.sort(key=lambda c: c[0])
    return [{**e, "_row": row, "_gap": g} for _, row, g, e in cand[:max(0, budget)]]


def check_touches(out: Path, cal, h: dict, events: list[dict], p, root: Path = Path(".")) -> dict[str, dict]:
    """{event id: {"agrees", "gap_learned_mm", "gap_sgbm_mm", "detail"}} for the given (already chosen) events."""
    from .models import learned_stereo
    if not events or not (out / "proxy.json").exists():
        return {}
    model = learned_stereo(str(root))
    pair = ProxyPair(out)
    res: dict[str, dict] = {}
    try:
        drect = None
        for e in events:
            got = pair.at(e["t_s"])
            if got is None:
                continue
            left, right = got
            if drect is None:
                drect = make_rectifier(cal, left.shape[1])
            rl, rr = drect.rectify(left, right)
            X = h[f"X_{e['hand']}"][e["_row"]].astype(float)
            uv = drect.project(X)
            ok = np.isfinite(uv).all(1)
            if ok.sum() < 3:
                continue
            v0, v1 = float(uv[ok, 1].min()), float(uv[ok, 1].max())
            depth = model.depth(rl, rr, drect.f, drect.baseline_m, (v0 - 40, v1 + 40))
            gap = surface_gap_mm(depth, drect, X[[4, 8, 12]], X)
            if not np.isfinite(gap) or not (-30.0 <= gap <= 400.0):
                continue            # a fingertip far behind the surface, or half a metre in front of it: the match failed, no verdict
            touching = gap < p.proximity_mm
            agrees = touching == (e["kind"] == "contact_start")
            res[e["id"]] = {"agrees": bool(agrees), "gap_learned_mm": round(float(gap), 1), "gap_sgbm_mm": round(float(e["_gap"]), 1),
                            "detail": f"learned stereo depth: fingertip {gap:.0f} mm from the surface on the edge frame "
                                      f"(SGBM {e['_gap']:.0f} mm, trigger {p.proximity_mm:.0f} mm)"
                                      + ("" if agrees else ": the touch is not confirmed")}
    finally:
        pair.close()
    return res


def object_requests(lanes: dict, h: dict, budget: int) -> list[tuple[float, str, str]]:
    """(time, hand, key) for the hand actions that get a held-object box: manipulation verbs, longest first,
    at the analysed frame nearest each action's middle where the left eye saw that hand."""
    cand = []
    for side, lane in lanes.items():
        seen = ~np.isnan(h[f"kpL_{side}"][:, 0, 0])
        for x in lane:
            if x.source != "vlm" or x.verb in ("idle", "absent", "other"):
                continue
            m = (h["t"] >= x.start_s) & (h["t"] < x.end_s) & seen
            if not m.any():
                continue
            idx = np.where(m)[0]
            mid = (x.start_s + x.end_s) / 2
            i = idx[int(np.argmin(np.abs(h["t"][idx] - mid)))]
            cand.append((x.end_s - x.start_s, float(h["t"][i]), side, f"{side}@{x.start_s:.3f}"))
    cand.sort(key=lambda c: -c[0])
    return [(t, side, key) for _, t, side, key in cand[:max(0, budget)]]

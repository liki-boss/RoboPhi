"""Stage 6, Kinematic Gate: metric events from 3D hands, depth and the IMU. Deterministic, no model.

Signals (per hand, on the analysed frames):
  speed      palm speed in mm/s with the head's rotation removed (IMU gyro): a hand held still while the
             head turns does not count as moving
  aperture   thumb tip to index tip, mm
  gap        how far the nearest fingertip is in front of the surface around it, mm (from depth)
IMU signals (400 Hz): |accel - gravity| for impacts, |gyro| for head turns; gravity also gives "up".

Events: grasp / release (aperture), contact_start / contact_end (gap under the proximity trigger),
motion_start / motion_stop (speed), hand_enter / hand_exit, impact (IMU spike), head_turn (gyro).
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

from ..hands import _runs
from ..schema import SIDES
from .hands3d import MONO, NONE, PALM, STEREO

HAND_KINDS = ("grasp", "release", "hand_enter", "hand_exit", "motion_start", "motion_stop", "contact_start", "contact_end")
KIND_TEXT = {
    "grasp": "hand closes (aperture drops)", "release": "hand opens (aperture rises)",
    "hand_enter": "hand enters view", "hand_exit": "hand leaves view",
    "motion_start": "hand starts moving", "motion_stop": "hand comes to rest",
    "contact_start": "fingertip touches a surface/object", "contact_end": "fingertip leaves the surface/object",
    "impact": "jolt measured by the head IMU (something set down or struck)", "head_turn": "wearer turns the head",
}
PRIORITY = {"grasp": 3, "release": 3, "contact_start": 3, "contact_end": 3, "hand_enter": 2, "hand_exit": 2,
            "motion_start": 1, "motion_stop": 1, "impact": 2, "head_turn": 0}


def _smooth(x: np.ndarray, win: int) -> np.ndarray:
    if win <= 1 or not len(x):
        return x.astype(float).copy()
    k = np.ones(win)
    ok = np.isfinite(x)
    num = np.convolve(np.where(ok, x, 0.0), k, mode="same")
    den = np.convolve(ok.astype(float), k, mode="same")
    out = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
    out[~ok] = np.nan
    return out


def _fill_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
    """Close False runs of up to max_gap samples that sit between True runs."""
    out = mask.copy()
    for a, b in _runs(~mask):
        if a > 0 and b < len(mask) and b - a <= max_gap:
            out[a:b] = True
    return out


def _hysteresis(x: np.ndarray, on_below: float, off_above: float, hold: int) -> np.ndarray:
    """True once x stays below on_below for `hold` samples; False again once it stays above off_above
    (or unknown) for `hold` samples. Unknown samples keep the current state for up to `hold` samples."""
    out = np.zeros(len(x), bool)
    state, run, unknown = False, 0, 0
    for i, v in enumerate(x):
        if not np.isfinite(v):
            unknown += 1
            if unknown > hold:
                state, run = False, 0
            out[i] = state
            continue
        unknown = 0
        if not state:
            run = run + 1 if v < on_below else 0
            if run >= hold:
                state, run = True, 0
                out[max(0, i - hold + 1):i + 1] = True
        else:
            run = run + 1 if v > off_above else 0
            if run >= hold:
                state, run = False, 0
                out[max(0, i - hold + 1):i + 1] = False
                continue
        out[i] = state
    return out


def imu_signals(imu: dict, R_rect_imu: np.ndarray) -> dict:
    """Gravity (low-passed accel), dynamic acceleration magnitude, angular speed; vectors in the rectified frame."""
    t = imu["t"]
    if len(t) < 10:
        return {"t": t, "dyn": np.zeros(len(t)), "gyro_dps": np.zeros(len(t)), "g": np.zeros((len(t), 3)), "w": np.zeros((len(t), 3))}
    rate = (len(t) - 1) / max(t[-1] - t[0], 1e-6)
    win = max(3, int(rate))  # one second
    acc = imu["accel"].astype(float)
    g = np.stack([_smooth(acc[:, i], win) for i in range(3)], 1)
    dyn = np.linalg.norm(acc - g, axis=1)
    gyro = imu["gyro"].astype(float)
    return {"t": t, "dyn": dyn, "gyro_dps": np.degrees(np.linalg.norm(gyro, axis=1)),
            "g": g @ R_rect_imu.T, "w": gyro @ R_rect_imu.T}


def hand_signals(h: dict, side: str, imu_sig: dict | None, smooth_n: int = 3) -> dict:
    t = h["t"]
    X = h[f"X_{side}"].astype(float)
    mode = h[f"mode_{side}"]
    # speed and contact only from hands both eyes placed: a one-eye hand's distance comes from the depth map,
    # which jumps between the hand and what is behind it, and would fake motion and touches
    has3d = mode == STEREO
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # frames with no hand are all-NaN on purpose
        palm = np.where(has3d[:, None], np.nanmean(X[:, PALM], axis=1), np.nan)
    palm = np.stack([_smooth(palm[:, i], smooth_n) for i in range(3)], 1)
    v = np.gradient(palm, t, axis=0) if len(t) > 2 else np.zeros_like(palm)
    if imu_sig is not None and len(imu_sig["t"]) > 10:
        w = np.stack([np.interp(t, imu_sig["t"], imu_sig["w"][:, i]) for i in range(3)], 1)
        v = v + np.cross(w, palm)   # a point fixed in the world appears to move by -w x p as the head turns
    speed = np.linalg.norm(v, axis=1) * 1000.0
    aperture = np.where(mode == STEREO, np.linalg.norm(X[:, 4] - X[:, 8], axis=1) * 1000.0, np.nan)
    seen = (mode != NONE) | ~np.isnan(h[f"kpL_{side}"][:, 0, 0]) | ~np.isnan(h[f"kpR_{side}"][:, 0, 0])
    return {"palm": palm, "speed": _smooth(speed, smooth_n), "aperture": _smooth(aperture, smooth_n),
            "gap": np.where(mode == STEREO, h[f"gap_{side}"], np.nan).astype(float), "seen": seen, "stereo": mode == STEREO}


def _event(kind: str, t: float, hand: str | None, strength: float, **value) -> dict:
    return {"t_s": round(float(t), 4), "kind": kind, "hand": hand, "strength": round(float(strength), 3),
            "value": {k: (round(float(v), 1) if isinstance(v, (int, float, np.floating)) and np.isfinite(v) else None) for k, v in value.items()}}


def detect_hand_events(t: np.ndarray, sig: dict, side: str, p) -> list[dict]:
    ev: list[dict] = []
    if len(t) < 3:
        return ev
    dt = float(np.median(np.diff(t)))
    min_run = max(1, int(round(0.25 / dt)))
    seen = _fill_gaps(sig["seen"], max(1, int(round(0.4 / dt))))   # a tracker blink is not the hand leaving
    for a, b in _runs(seen):
        if b - a < max(min_run, int(round(0.5 / dt))):
            continue
        if a > 0:
            ev.append(_event("hand_enter", t[a], side, 0.6))
        if b < len(t):
            ev.append(_event("hand_exit", t[b - 1], side, 0.6))
    # motion with hysteresis
    sp = sig["speed"]
    moving = False
    still_n = 0
    for i in range(len(t)):
        s = sp[i]
        if not np.isfinite(s):
            continue
        if not moving and s > p.hand_move_mm_s:
            moving, still_n = True, 0
            ev.append(_event("motion_start", t[i], side, min(1.0, s / (2 * p.hand_move_mm_s)), speed_mm_s=s))
        elif moving:
            still_n = still_n + 1 if s < p.hand_speed_drop_mm_s else 0
            if still_n >= min_run:
                moving = False
                j = i - still_n + 1
                ev.append(_event("motion_stop", t[j], side, 0.5, speed_mm_s=sp[j]))
    # aperture change over a ~0.4 s window
    ap = sig["aperture"]
    half = max(1, int(round(0.2 / dt)))
    if np.isfinite(ap).sum() > 2 * half + 2:
        d = np.full(len(t), np.nan)
        d[half:-half] = ap[2 * half:] - ap[:-2 * half]
        for kind, sign in (("grasp", -1), ("release", 1)):
            x = sign * d
            cand = np.where(np.isfinite(x) & (x > p.grasp_delta_mm))[0]
            for a, b in _runs(np.isin(np.arange(len(t)), cand)):
                i = a + int(np.nanargmax(x[a:b]))
                ev.append(_event(kind, t[i], side, min(1.0, x[i] / (3 * p.grasp_delta_mm)),
                                 aperture_before_mm=ap[max(0, i - half)], aperture_after_mm=ap[min(len(t) - 1, i + half)]))
    # contact from the depth gap
    gap = sig["gap"]
    contact = _hysteresis(gap, p.proximity_mm, 1.5 * p.proximity_mm, max(1, int(round(0.3 / dt))))
    contact = _fill_gaps(contact, max(1, int(round(0.4 / dt))))
    for a, b in _runs(contact):
        if b - a < max(1, int(round(0.3 / dt))):
            continue
        ev.append(_event("contact_start", t[a], side, 0.7, gap_mm=float(np.nanmin(gap[a:b]))))
        if b < len(t):
            ev.append(_event("contact_end", t[b], side, 0.6, gap_mm=gap[b] if np.isfinite(gap[b]) else np.nan))
    return ev


def detect_imu_events(sig: dict, p, t0: float, t1: float) -> list[dict]:
    ev: list[dict] = []
    t = sig["t"]
    if len(t) < 10:
        return ev
    inside = (t >= t0) & (t <= t1)
    spike = inside & (sig["dyn"] > p.imu_spike_ms2)
    last = -1e9
    for a, b in _runs(spike):
        i = a + int(np.argmax(sig["dyn"][a:b]))
        if t[i] - last >= 0.5:
            ev.append(_event("impact", t[i], None, min(1.0, sig["dyn"][i] / (2 * p.imu_spike_ms2)), accel_ms2=sig["dyn"][i]))
            last = t[i]
    rate = (len(t) - 1) / max(t[-1] - t[0], 1e-6)
    turn = inside & (sig["gyro_dps"] > p.head_turn_dps)
    for a, b in _runs(turn):
        if (b - a) / rate >= 0.15:
            ev.append(_event("head_turn", t[a], None, min(1.0, float(sig["gyro_dps"][a:b].max()) / (3 * p.head_turn_dps)),
                             peak_dps=float(sig["gyro_dps"][a:b].max())))
    return ev


def nms(events: list[dict], window_s: float = 0.4) -> list[dict]:
    """Same kind on the same hand within window_s: keep the strongest."""
    keep: list[dict] = []
    for e in sorted(events, key=lambda e: (-PRIORITY.get(e["kind"], 0), -e["strength"])):
        if all(not (k["kind"] == e["kind"] and k["hand"] == e["hand"] and abs(k["t_s"] - e["t_s"]) < window_s) for k in keep):
            keep.append(e)
    keep.sort(key=lambda e: e["t_s"])
    for i, e in enumerate(keep, 1):
        e["id"] = f"B{i}"
    return keep


def chunk_stats(chunks: list[dict], t: np.ndarray, sigs: dict, events: list[dict]) -> list[dict]:
    out = []
    for c in chunks:
        m = (t >= c["start_s"]) & (t < c["end_s"])
        n = int(m.sum())
        seen = np.zeros(n, bool)
        stereo = np.zeros(n, bool)
        for s in SIDES:
            seen |= sigs[s]["seen"][m]
            stereo |= sigs[s]["stereo"][m]
        evs = [e for e in events if c["start_s"] <= e["t_s"] < c["end_s"]]
        hand_ev = [e for e in evs if e["kind"] in HAND_KINDS or e["kind"] == "impact"]
        out.append({**c, "frames": n, "hands_seen": round(float(seen.mean()), 3) if n else 0.0,
                    "stereo_share": round(float(stereo.sum() / max(1, seen.sum())), 3),
                    "events": len(evs), "kinds": {k: sum(1 for e in evs if e["kind"] == k) for k in sorted({e["kind"] for e in evs})},
                    "active": bool(n and (seen.mean() >= 0.05 or hand_ev))})
    return out


def run_gate(out: Path, h: dict, imu: dict | None, R_rect_imu: np.ndarray, p, chunks_doc: dict) -> dict:
    t = h["t"]
    isig = imu_signals(imu, R_rect_imu) if imu is not None else None
    sigs = {s: hand_signals(h, s, isig) for s in SIDES}
    events: list[dict] = []
    for s in SIDES:
        events += detect_hand_events(t, sigs[s], s, p)
    if isig is not None:
        events += detect_imu_events(isig, p, chunks_doc["start_s"], chunks_doc["end_s"])
    events = nms(events)
    chunks = chunk_stats(chunks_doc["chunks"], t, sigs, events)
    sv = {"t": t}
    for s in SIDES:
        for k in ("speed", "aperture", "gap"):
            sv[f"{k}_{s}"] = sigs[s][k].astype(np.float32)
        sv[f"palm_{s}"] = sigs[s]["palm"].astype(np.float32)
    if isig is not None and len(isig["t"]):
        step = max(1, int(round((len(isig["t"]) - 1) / max(isig["t"][-1] - isig["t"][0], 1e-6) / 50)))  # ~50 Hz for display
        sv.update(imu_t=isig["t"][::step], imu_dyn=isig["dyn"][::step].astype(np.float32),
                  imu_gyro_dps=isig["gyro_dps"][::step].astype(np.float32))
        g = np.stack([np.interp(t, isig["t"], isig["g"][:, i]) for i in range(3)], 1) if len(t) else np.zeros((0, 3))
        sv["gravity"] = (g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)).astype(np.float32)
    np.savez_compressed(out / "signals.npz", **sv)
    doc = {"events": events, "chunks": chunks, "counts": {k: sum(1 for e in events if e["kind"] == k) for k in KIND_TEXT}}
    (out / "events.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return {"events": len(events), "active_chunks": sum(c["active"] for c in chunks), "chunks": len(chunks)}

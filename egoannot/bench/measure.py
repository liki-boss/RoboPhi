"""Turning a processed stereo take into visual questions whose answers were measured, not labelled.

Every task comes from the analysed frames of a take the stereo pipeline has run on (hands3d.npz, signals.npz):
a question about the wearer's hands that the stereo camera answered in millimetres. Only clear-cut cases are
kept, because a benchmark answer must be right, not merely likely:

  - the take's calibration check passed (verdict OK);
  - every frame a task uses has the hand placed by BOTH eyes and past the bone-length check (mode STEREO);
  - the measurement sits well away from the decision line, and the neighbouring analysed frames agree
    (a single noisy frame never makes a task);
  - tasks of one kind are spaced in time, and the answers are balanced so guessing the common answer scores
    no better than chance.

Five kinds of task, each a different visual skill. Only depth, motion and grip are built by default: they come from
the triangulated hand alone. contact and timing rest on the fingertip-to-surface gap, which goes wrong where the
surface behind the fingertips has an edge (a hand resting on a knee measured 10 cm "away" because the ring behind the
fingertips reached the floor past the knee; checked by eye on Sample 7), so they are experimental (--families):
  contact  one frame:      are the fingertips on the surface behind them?            (gap, mm)
  timing   a strip:        in which image does the hand first touch / first let go?   (gap per frame)
  depth    one frame:      which hand is closer to the camera?                        (3D palm distance)
  motion   a short clip:   which hand moved more?                                     (palm speed, head turn removed)
  grip     two frames:     in which image is this hand's grip wider?                  (thumb-index distance)
"""
from __future__ import annotations

import bisect
import json
import random
import warnings
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..stereo.hands3d import PALM, STEREO

SIDES = ("left", "right")
FAMILIES = ("contact", "timing", "depth", "motion", "grip")
DEFAULT_FAMILIES = ("depth", "motion", "grip")


@dataclass
class BenchParams:
    """Decision margins. Each is far from the pipeline's own trigger, so measurement noise cannot flip an answer."""
    families: tuple[str, ...] = DEFAULT_FAMILIES
    max_per_family: int = 40
    min_spacing_s: float = 2.0          # between two tasks of the same kind (and same hand where it applies)
    # contact: fingertip-to-surface gap; the pipeline's touch trigger is 45 mm
    touch_mm: float = 15.0              # touching: centre frame under this ...
    touch_neighbour_mm: float = 30.0    # ... and the frames either side under this
    apart_mm: float = 100.0             # not touching: centre frame over this ...
    apart_neighbour_mm: float = 70.0    # ... and the frames either side over this
    # ... and every one under this: a larger "gap" usually means the hand is raised (often holding something, which
    # a viewer would call touching) or the depth ring caught far background at an edge; neither is clear-cut
    apart_max_mm: float = 400.0
    # touching: no frame below this either. A fingertip far *behind* the ring around it means something nearer the
    # camera (the other hand, an arm, a large held part) filled the ring: not a clean touch
    touch_min_mm: float = -30.0
    # timing: a strip of consecutive analysed frames with exactly one clean crossing
    timing_tiles: int = 8
    timing_touch_mm: float = 25.0       # every frame after the crossing under this
    timing_apart_mm: float = 60.0       # every frame before it over this
    # depth: palm distance from the camera
    depth_diff_m: float = 0.08
    depth_neighbour_diff_m: float = 0.05
    # motion: mean palm speed over a short clip (head rotation removed)
    motion_frames: int = 5
    motion_ratio: float = 3.0
    motion_min_mm_s: float = 150.0
    # grip: thumb tip to index tip
    grip_diff_mm: float = 25.0
    grip_stable_mm: float = 10.0        # each frame's aperture within this of its neighbours (no mid-motion frames)
    grip_gap_s: tuple[float, float] = (2.0, 15.0)
    # sharp images only: the head's turn rate (gyro, the largest within +-0.1 s of the frame) under this for every
    # image a task uses; a fast head turn smears the whole frame (median on Sample 7: 9 deg/s, 95th percentile 78)
    head_turn_max_dps: float = 30.0


@dataclass
class Candidate:
    family: str
    ks: list[int]                       # pair indices of the images, in the order shown (image 1, 2, ...)
    t: list[float]                      # their take times
    kind: str                           # "choice" | "index"
    answer: str | int
    options: list[str] = field(default_factory=list)
    hand: str | None = None
    variant: str = ""
    measured: dict = field(default_factory=dict)

    @property
    def t0(self) -> float:
        return min(self.t)

    @property
    def label(self):
        return self.answer


class TakeData:
    """The analysed frames of one processed take and the signals measured on them."""

    def __init__(self, out: Path) -> None:
        self.out = Path(out)
        h = np.load(self.out / "hands3d.npz")
        s = np.load(self.out / "signals.npz")
        self.t = h["t"].astype(float)
        self.k = h["k"].astype(int)
        if len(s["t"]) != len(self.t) or not np.allclose(s["t"], self.t):
            raise ValueError(f"{self.out}: signals.npz and hands3d.npz are on different frames")
        self.mode = {sd: h[f"mode_{sd}"] for sd in SIDES}
        self.X = {sd: h[f"X_{sd}"].astype(float) for sd in SIDES}
        self.gap = {sd: s[f"gap_{sd}"].astype(float) for sd in SIDES}
        self.speed = {sd: s[f"speed_{sd}"].astype(float) for sd in SIDES}
        self.aperture = {sd: s[f"aperture_{sd}"].astype(float) for sd in SIDES}
        cal = json.loads((self.out / "calibration_used.json").read_text(encoding="utf-8"))
        self.calibration = cal.get("robophi", {}).get("check", {})
        self.take_id = json.loads((self.out / "pipeline_state.json").read_text(encoding="utf-8")).get("take_id", self.out.name)
        dt = np.diff(self.t)
        self.step_s = float(np.median(dt)) if len(dt) else 0.0
        self.head_dps = self._head_turn(s)

    def _head_turn(self, s, half: float = 0.1) -> np.ndarray | None:
        """The head's largest turn rate within +-half seconds of each analysed frame (None without IMU)."""
        if "imu_t" not in s.files or not len(s["imu_t"]):
            return None
        it, g = s["imu_t"].astype(float), np.abs(s["imu_gyro_dps"].astype(float))
        a, b = np.searchsorted(it, self.t - half), np.searchsorted(it, self.t + half, side="right")
        return np.array([g[i:j].max() if j > i else np.nan for i, j in zip(a, b)])

    def steady(self, times: list[float], max_dps: float) -> bool:
        """The head was steady at every one of these frames (unknown counts as not steady)."""
        if self.head_dps is None:
            return True
        idx = np.clip(np.searchsorted(self.t, np.asarray(times) - 1e-6), 0, self.n - 1)
        v = self.head_dps[idx]
        return bool(np.isfinite(v).all() and (v < max_dps).all())

    @property
    def n(self) -> int:
        return len(self.t)

    def stereo(self, side: str) -> np.ndarray:
        return self.mode[side] == STEREO

    def palm_distance(self, side: str) -> np.ndarray:
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)       # frames with no hand: NaN, as intended
            return np.linalg.norm(np.nanmean(self.X[side][:, PALM], axis=1), axis=1)

    def contiguous(self, i: int, j: int) -> bool:
        """Frames i..j (inclusive) are consecutive analysed frames with no gap in time."""
        if i < 0 or j >= self.n:
            return False
        return bool(np.all(np.diff(self.t[i:j + 1]) < 1.5 * self.step_s))


# ---------------------------------------------------------------- candidate finders
def _contact(td: TakeData, p: BenchParams) -> list[Candidate]:
    out = []
    for sd in SIDES:
        st, g = td.stereo(sd), td.gap[sd]
        for i in range(1, td.n - 1):
            if not (td.contiguous(i - 1, i + 1) and st[i - 1:i + 2].all() and np.isfinite(g[i - 1:i + 2]).all()):
                continue
            nb = g[[i - 1, i + 1]]
            if g[i] < p.touch_mm and (nb < p.touch_neighbour_mm).all() and (g[i - 1:i + 2] > p.touch_min_mm).all():
                ans = "yes"
            elif g[i] > p.apart_mm and (nb > p.apart_neighbour_mm).all() and (g[i - 1:i + 2] < p.apart_max_mm).all():
                ans = "no"
            else:
                continue
            out.append(Candidate("contact", [int(td.k[i])], [float(td.t[i])], "choice", ans, ["yes", "no"], sd,
                                 measured={"gap_mm": round(float(g[i]), 1), "neighbour_gaps_mm": [round(float(x), 1) for x in nb]}))
    return out


def _timing(td: TakeData, p: BenchParams) -> list[Candidate]:
    """Every (crossing, window) pair; the selector keeps one window per crossing."""
    n, out = p.timing_tiles, []
    for sd in SIDES:
        st, g = td.stereo(sd), td.gap[sd]
        for w in range(0, td.n - n + 1):
            if not (td.contiguous(w, w + n - 1) and st[w:w + n].all() and np.isfinite(g[w:w + n]).all()):
                continue
            seg = g[w:w + n]
            if (seg > p.apart_max_mm).any() or (seg < p.touch_min_mm).any():
                continue
            for j in range(2, n - 1):           # at least two frames on each side: one noisy frame never decides it
                before, after = seg[:j], seg[j:]
                if (before > p.timing_apart_mm).all() and (after < p.timing_touch_mm).all():
                    variant = "touch"
                elif (before < p.timing_touch_mm).all() and (after > p.timing_apart_mm).all():
                    variant = "release"
                else:
                    continue
                out.append(Candidate("timing", [int(x) for x in td.k[w:w + n]], [float(x) for x in td.t[w:w + n]], "index",
                                     j + 1, [], sd, variant,
                                     measured={"gaps_mm": [round(float(x), 1) for x in seg], "crossing_t_s": float(td.t[w + j])}))
    return out


def _depth(td: TakeData, p: BenchParams) -> list[Candidate]:
    out = []
    both = td.stereo("left") & td.stereo("right")
    dl, dr = td.palm_distance("left"), td.palm_distance("right")
    diff = dl - dr                                    # > 0: right hand closer
    for i in range(1, td.n - 1):
        if not (td.contiguous(i - 1, i + 1) and both[i - 1:i + 2].all() and np.isfinite(diff[i - 1:i + 2]).all()):
            continue
        d, nb = diff[i], diff[[i - 1, i + 1]]
        if abs(d) < p.depth_diff_m or not (np.sign(nb) == np.sign(d)).all() or (np.abs(nb) < p.depth_neighbour_diff_m).any():
            continue
        out.append(Candidate("depth", [int(td.k[i])], [float(td.t[i])], "choice", "right" if d > 0 else "left",
                             ["left", "right"], None,
                             measured={"palm_distance_m": {"left": round(float(dl[i]), 3), "right": round(float(dr[i]), 3)}}))
    return out


def _motion(td: TakeData, p: BenchParams) -> list[Candidate]:
    n, out = p.motion_frames, []
    both = td.stereo("left") & td.stereo("right")
    sl, sr = td.speed["left"], td.speed["right"]
    for w in range(0, td.n - n + 1):
        if not (td.contiguous(w, w + n - 1) and both[w:w + n].all()):
            continue
        a, b = sl[w:w + n], sr[w:w + n]
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            continue
        ma, mb = float(a.mean()), float(b.mean())
        fast, slow = max(ma, mb), min(ma, mb)
        if fast < p.motion_min_mm_s or fast < p.motion_ratio * max(slow, 1.0):
            continue
        out.append(Candidate("motion", [int(x) for x in td.k[w:w + n]], [float(x) for x in td.t[w:w + n]], "choice",
                             "left" if ma > mb else "right", ["left", "right"], None,
                             measured={"mean_speed_mm_s": {"left": round(ma, 1), "right": round(mb, 1)}}))
    return out


def _grip(td: TakeData, p: BenchParams) -> list[Candidate]:
    out = []
    lo, hi = p.grip_gap_s
    for sd in SIDES:
        st, ap = td.stereo(sd), td.aperture[sd]
        ok = []
        for i in range(1, td.n - 1):
            w = ap[i - 1:i + 2]
            if td.contiguous(i - 1, i + 1) and st[i - 1:i + 2].all() and np.isfinite(w).all() and w.max() - w.min() < p.grip_stable_mm:
                ok.append(i)
        for a_i, a in enumerate(ok):
            for b in ok[a_i + 1:]:
                dt = td.t[b] - td.t[a]
                if dt < lo:
                    continue
                if dt > hi:
                    break
                if abs(ap[a] - ap[b]) >= p.grip_diff_mm:
                    out.append(Candidate("grip", [int(td.k[a]), int(td.k[b])], [float(td.t[a]), float(td.t[b])], "index",
                                         1 if ap[a] > ap[b] else 2, [], sd,
                                         measured={"aperture_mm": [round(float(ap[a]), 1), round(float(ap[b]), 1)]}))
    return out


FINDERS = {"contact": _contact, "timing": _timing, "depth": _depth, "motion": _motion, "grip": _grip}


# ---------------------------------------------------------------- selection
def _rng(take_id: str, family: str) -> random.Random:
    return random.Random(zlib.crc32(f"{take_id}:{family}".encode()))


def _spaced(cands: list[Candidate], spacing: float) -> list[Candidate]:
    """Greedy in time: no two kept candidates (of the same hand, where there is one) within `spacing` seconds,
    counting every image they use."""
    kept: list[Candidate] = []
    used: dict = {}                                   # hand -> sorted image times of kept candidates
    for c in sorted(cands, key=lambda c: (c.t0, c.hand or "", str(c.answer))):
        times = used.setdefault(c.hand, [])
        clash = False
        for x in c.t:
            i = bisect.bisect_left(times, x)
            if (i < len(times) and times[i] - x < spacing) or (i > 0 and x - times[i - 1] < spacing):
                clash = True
                break
        if not clash:
            kept.append(c)
            for x in c.t:
                bisect.insort(times, x)
    return kept


def _balanced(cands: list[Candidate], rng: random.Random, cap: int) -> list[Candidate]:
    """Equal numbers of each answer (the smallest class sets the count), at most `cap` in all."""
    by: dict = {}
    for c in cands:
        by.setdefault(c.label, []).append(c)
    if len(by) < 2:
        return []
    per = min(min(len(v) for v in by.values()), max(1, cap // len(by)))
    keep = []
    for lab in sorted(by, key=str):
        keep += rng.sample(by[lab], per)
    return sorted(keep, key=lambda c: c.t0)


def _select_timing(cands: list[Candidate], p: BenchParams, rng: random.Random) -> list[Candidate]:
    """One window per crossing, choosing the window so that the answer's position is spread evenly over the strip,
    then touch / release balanced."""
    by_cross: dict = {}
    for c in cands:
        by_cross.setdefault((c.hand, c.variant, c.measured["crossing_t_s"]), []).append(c)
    used = {j: 0 for j in range(3, p.timing_tiles)}
    picked = []
    for key in sorted(by_cross, key=lambda k: (k[2], k[0], k[1])):
        opts = by_cross[key]
        least = min(used[c.answer] for c in opts)
        pool = [c for c in opts if used[c.answer] == least]
        c = rng.choice(sorted(pool, key=lambda c: c.answer))
        used[c.answer] += 1
        picked.append(c)
    spaced = _spaced(picked, p.min_spacing_s)
    by: dict = {}
    for c in spaced:
        by.setdefault(c.variant, []).append(c)
    if len(by) == 2:
        per = min(min(len(v) for v in by.values()), max(1, p.max_per_family // 2))
        spaced = sorted(rng.sample(by["touch"], per) + rng.sample(by["release"], per), key=lambda c: c.t0)
    else:
        spaced = spaced[:p.max_per_family]
    return spaced


def _select_grip(cands: list[Candidate], p: BenchParams, rng: random.Random) -> list[Candidate]:
    """The two images' order is ours to choose, so balance it: half the tasks show the wider grip first."""
    spaced = _spaced(cands, p.min_spacing_s)
    keep = sorted(rng.sample(spaced, min(len(spaced), p.max_per_family)), key=lambda c: c.t0)
    order = list(range(len(keep)))
    rng.shuffle(order)
    for n, i in enumerate(order):
        c = keep[i]
        wider_first = n < (len(keep) + 1) // 2
        ap = c.measured["aperture_mm"]
        if (ap[0] > ap[1]) != wider_first:
            c.ks, c.t, c.measured["aperture_mm"] = c.ks[::-1], c.t[::-1], ap[::-1]
        c.answer = 1 if c.measured["aperture_mm"][0] > c.measured["aperture_mm"][1] else 2
    return keep


def find_tasks(td: TakeData, p: BenchParams) -> tuple[dict[str, list[Candidate]], dict]:
    """The selected candidates per family, and a report of how many survived each step."""
    report: dict = {"take_id": td.take_id, "analysed_frames": td.n, "calibration": td.calibration, "families": {},
                    "params": {k: v for k, v in p.__dict__.items()}, "blur_gate": td.head_dps is not None}
    if td.calibration.get("verdict") != "OK":
        report["skipped"] = f"calibration check verdict {td.calibration.get('verdict')!r}: no measured answers are trusted"
        return {f: [] for f in p.families}, report
    chosen = {}
    for fam in p.families:
        rng = _rng(td.take_id, fam)
        found = FINDERS[fam](td, p)
        cands = [c for c in found if td.steady(c.t, p.head_turn_max_dps)]
        if fam == "timing":
            sel = _select_timing(cands, p, rng)
            spaced_n = None
        elif fam == "grip":
            sel = _select_grip(cands, p, rng)
            spaced_n = None
        else:
            spaced = _spaced(cands, p.min_spacing_s)
            spaced_n = len(spaced)
            sel = _balanced(spaced, rng, p.max_per_family)
        chosen[fam] = sel
        counts: dict = {}
        for c in sel:
            counts[str(c.variant + ":" if c.variant else "") + str(c.answer)] = counts.get(str(c.variant + ":" if c.variant else "") + str(c.answer), 0) + 1
        report["families"][fam] = {"candidates": len(found), "head_steady": len(cands), "after_spacing": spaced_n,
                                   "selected": len(sel), "answers": counts}
    return chosen, report

"""Stage 1, SD Watcher: find Trinet Stereo takes in inbox folders and register them once complete.

A take is the set of files the camera writes for one recording:
  take0006_L.mp4  take0006_R.mp4  take0006_L.vts  take0006_R.vts  take0006.imu  [take0006.tel] [info.json] [calibration.json]
Downloads often add a suffix to the videos (take0006_L-002.mp4), so the eye files are matched by prefix.
A take is "copying" while any of its files is still growing, and "ready" once nothing changed for `settle_s`.
"""
from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

TAKE_FILE = re.compile(r"^(?P<base>take\d{2,6})(?:_(?P<eye>[LR]))?(?P<rest>[^.]*)\.(?P<ext>mp4|vts|imu|tel)$", re.I)
REQUIRED = ("video_L", "video_R")
# without these a take still runs, with less: a missing .vts borrows the other eye's timing (pairing by video
# position), no .vts at all uses the video's frame rate, no .imu means no IMU events and no head-motion removal
LIMITED = ("vts_L", "vts_R", "imu")
SAFE_ID = re.compile(r"[^a-z0-9_-]+")


@dataclass
class Take:
    take_id: str
    folder: str
    base: str
    files: dict[str, str] = field(default_factory=dict)   # role -> path
    sizes: dict[str, int] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    limited: list[str] = field(default_factory=list)   # optional files that are absent (the take runs with less)
    status: str = "incomplete"   # incomplete | copying | ready
    info: dict = field(default_factory=dict)
    seen_at: float = 0.0
    changed_at: float = 0.0
    mtime: float = 0.0            # newest modification time among the take's files

    def view(self) -> dict:
        d = asdict(self)
        d["size_gb"] = round(sum(self.sizes.values()) / 1e9, 2)
        return d


def take_id_for(folder: Path, base: str) -> str:
    return SAFE_ID.sub("-", f"{folder.name}-{base}".lower()).strip("-")[:80]


def scan_folder(folder: Path) -> list[Take]:
    """Takes whose files sit directly in `folder` (one level, no recursion into subfolders)."""
    groups: dict[str, dict[str, Path]] = {}
    try:
        entries = list(folder.iterdir())
    except OSError:
        return []
    for p in entries:
        if not p.is_file():
            continue
        m = TAKE_FILE.match(p.name)
        if not m:
            continue
        base, eye, ext, rest = m["base"].lower(), (m["eye"] or "").upper(), m["ext"].lower(), m["rest"]
        g = groups.setdefault(base, {})
        if ext in ("mp4", "vts") and eye:
            role = f"{'video' if ext == 'mp4' else 'vts'}_{eye}"
            # prefer the plain name over a download copy (take0006_L.mp4 over take0006_L-002.mp4)
            if role not in g or (not rest and g[role].stem.lower() != f"{base}_{eye.lower()}"):
                g[role] = p
        elif ext in ("imu", "tel") and not eye and not rest:
            g[ext] = p
    takes = []
    for base, g in groups.items():
        for extra, name in (("info", "info.json"), ("calibration", "calibration.json"), ("meta", f"{base}.json")):
            if (folder / name).is_file():
                g[extra] = folder / name
        t = Take(take_id=take_id_for(folder, base), folder=str(folder), base=base,
                 files={k: str(v) for k, v in g.items()})
        t.missing = [r for r in REQUIRED if r not in g]
        t.limited = [r for r in LIMITED if r not in g]
        t.status = "incomplete" if t.missing else "ready"   # the watcher refines this to "copying" while files grow
        try:
            stats = {k: Path(v).stat() for k, v in t.files.items()}
        except OSError:
            continue
        t.sizes = {k: st.st_size for k, st in stats.items()}
        t.mtime = max((st.st_mtime for st in stats.values()), default=0.0)
        if "info" in g:
            try:
                t.info = json.loads(Path(g["info"]).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                t.info = {}
        takes.append(t)
    return takes


def candidate_folders(roots: list[Path]) -> list[Path]:
    """Each root and its immediate subfolders (an SD card's take folder, or samples_stereo/sample_07)."""
    out = []
    for r in roots:
        if not r.is_dir():
            continue
        out.append(r)
        try:
            out += sorted(p for p in r.iterdir() if p.is_dir() and not p.name.startswith("."))
        except OSError:
            pass
    return out


class TakeWatcher:
    """Polls the inbox folders. Status settles to "ready" once a take's files stop changing."""

    def __init__(self, roots: list[Path], registry: Path, settle_s: float = 10.0, interval_s: float = 5.0) -> None:
        self.roots = [Path(r) for r in roots]
        self.registry = registry
        self.settle_s, self.interval_s = settle_s, interval_s
        self.takes: dict[str, Take] = {}
        self.extra: list[Path] = []          # folders added by hand
        self.last_scan = 0.0
        self.lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._load()

    def _load(self) -> None:
        try:
            data = json.loads(self.registry.read_text(encoding="utf-8"))
            self.extra = [Path(p) for p in data.get("extra", [])]
            for d in data.get("takes", []):
                d.pop("size_gb", None)
                t = Take(**d)
                self.takes[t.take_id] = t
        except (OSError, ValueError, TypeError):
            pass

    def _save(self) -> None:
        self.registry.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.registry.with_suffix(".tmp")
        tmp.write_text(json.dumps({"extra": [str(p) for p in self.extra],
                                   "takes": [t.view() for t in self.takes.values()]}, indent=1), encoding="utf-8")
        tmp.replace(self.registry)

    def add_folder(self, folder: Path) -> list[Take]:
        folder = Path(folder).resolve()
        if not folder.is_dir():
            raise FileNotFoundError(str(folder))
        found = scan_folder(folder)
        if not found:
            raise ValueError("no Trinet take files (takeNNNN_L/R .mp4 and .vts, takeNNNN.imu) in that folder")
        with self.lock:
            if folder not in self.extra:
                self.extra.append(folder)
        self.scan()
        return found

    def scan(self, now: float | None = None) -> list[Take]:
        now = time.time() if now is None else now
        found: dict[str, Take] = {}
        for folder in candidate_folders(self.roots) + [p for p in self.extra if p.is_dir()]:
            for t in scan_folder(folder):
                found[t.take_id] = t
        with self.lock:
            for tid, t in found.items():
                old = self.takes.get(tid)
                changed = old is None or old.sizes != t.sizes or old.files != t.files
                t.seen_at = now
                if old is None:
                    t.changed_at = min(now, t.mtime)   # first sight: files untouched for a while are already settled
                else:
                    t.changed_at = now if changed else old.changed_at
                if t.missing:
                    t.status = "incomplete"
                else:
                    t.status = "ready" if now - t.changed_at >= self.settle_s else "copying"
                self.takes[tid] = t
            for tid in [k for k in self.takes if k not in found]:
                self.takes[tid].status = "gone"
            self.last_scan = now
            self._save()
            return list(self.takes.values())

    def get(self, take_id: str) -> Take | None:
        with self.lock:
            return self.takes.get(take_id)

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, daemon=True, name="stereo-watcher")
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.scan()
            except Exception:  # noqa: BLE001 - a bad folder must not stop the watcher
                pass
            self._stop.wait(self.interval_s)

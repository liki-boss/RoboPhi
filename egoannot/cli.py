"""Command line: egoannot run | export | eval | render | slam | studio."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from .config import load_config
from .export import export_dataset, load_annotations
from .metrics import evaluate
from .pipeline import annotate_clip
from .vlm import QuotaExhausted, load_env_file, make_client

app = typer.Typer(add_completion=False, help="Annotate egocentric video for robot learning.")
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


def clip_ids(videos: list[Path], source: Path | None = None) -> dict[Path, str]:
    """Clip id = file name. Datasets that store every session as <session>/left_video.mp4 give
    many videos the same name; those take their folder's name instead (folder + file name if
    folders repeat too). A source folder holding a single video names that clip after the folder."""
    if source is not None and source.is_dir() and len(videos) == 1 and videos[0].parent == source:
        return {videos[0]: source.name}
    stems = [v.stem for v in videos]
    folders = [v.parent.name for v in videos if stems.count(v.stem) > 1]
    out = {}
    for v in videos:
        if stems.count(v.stem) == 1:
            out[v] = v.stem
        else:
            out[v] = v.parent.name if folders.count(v.parent.name) == 1 else f"{v.parent.name}_{v.stem}"
    return out


@app.command()
def run(
    source: Path = typer.Argument(..., help="A video file or a folder of videos"),
    out: Path = typer.Option(Path("out"), help="Output folder"),
    config: Optional[Path] = typer.Option(None, help="YAML config"),
    task: str = typer.Option("", help="Known task for these clips; improves labels"),
    provider: Optional[str] = typer.Option(None, help="gemini | anthropic | none (overrides config)"),
    hands: Optional[str] = typer.Option(None, help="mediapipe | precomputed (overrides config)"),
    max_seconds: Optional[float] = typer.Option(None, help="Only the first N seconds of each video (overrides config)"),
    with_slam: Optional[bool] = typer.Option(None, "--slam/--no-slam", help="Also map the scene (overrides config)"),
    progress: Optional[Path] = typer.Option(None, help="Write live progress to this JSON file"),
):
    """Run the full pipeline on one clip or a folder of clips."""
    from .progress import ProgressFile
    overrides = {}
    if max_seconds is not None:
        overrides["max_clip_s"] = max_seconds
    if with_slam is not None:
        overrides["slam.enabled"] = with_slam
    if provider is not None:
        overrides["vlm.provider"] = provider
    if hands is not None:
        overrides["hands.backend"] = hands
    cfg = load_config(config, overrides)
    load_env_file(".env")  # API keys kept in a local file, if there is one
    videos = [source] if source.is_file() else sorted(p for p in source.rglob("*") if p.suffix.lower() in VIDEO_EXT)
    if not videos:
        typer.echo(f"no videos found at {source}", err=True)
        raise typer.Exit(1)
    client = make_client(cfg.vlm.provider, cfg.vlm.request_timeout_s, cfg.vlm.thinking_level)  # shared so the response cache and rate limits are shared
    ids = clip_ids(videos, source)
    failed = 0
    for v in videos:
        try:
            ann = annotate_clip(v, cfg, out, clip_id=ids[v], task_hint=task, client=client,
                                progress=ProgressFile(progress) if progress else None)
        except QuotaExhausted as e:
            typer.echo(f"STOPPED at {v.name}: the model account is out of quota. Nothing was written for this clip; "
                       f"finished clips are intact and re-running resumes from the cache. {e}", err=True)
            export_dataset(out)
            raise typer.Exit(3)
        except Exception as e:  # one bad file must not stop a batch
            failed += 1
            typer.echo(f"FAILED {v.name}: {type(e).__name__}: {e}", err=True)
            continue
        s = ann.stats
        typer.echo(f"{ann.meta.clip_id}: {s['duration_s']}s, {s['unusable_s']}s unusable, {s['segments']} segments "
                   f"({s['auto_accepted']} auto-accepted, {s['needs_review']} for review), ${s['usd']:.4f}")
    summary = export_dataset(out)
    typer.echo(json.dumps(summary, indent=2))
    if failed:
        typer.echo(f"{failed} of {len(videos)} clips failed", err=True)
        raise typer.Exit(2)


@app.command()
def export(out: Path = typer.Argument(Path("out")), dest: Optional[Path] = None,
           csv: bool = typer.Option(False, help="Also write actions.csv, frames.csv and unusable.csv for spreadsheets")):
    """Rebuild the dataset-level tables from per-clip annotations."""
    typer.echo(json.dumps(export_dataset(out, dest, csv), indent=2))


@app.command()
def lerobot(out: Path = typer.Argument(Path("output"), help="Pipeline output folder"),
            dest: Optional[Path] = None,
            include: str = typer.Option("ready", help="ready = only episodes ready to use; all = every episode"),
            progress: Optional[Path] = typer.Option(None, help="Write live progress to this JSON file")):
    """Export the clips' episodes as a LeRobot (v2.1) dataset, faces blurred, using the reviewed steps."""
    from .progress import ProgressFile
    from .robotdata import export_lerobot
    res = export_lerobot(out, dest, include=include, progress=ProgressFile(progress) if progress else None)
    typer.echo(json.dumps(res, indent=2))


@app.command()
def mcap(out: Path = typer.Argument(Path("output"), help="Pipeline output folder"),
         clip: Optional[str] = typer.Option(None, help="Clip id; default is every clip"),
         dest: Optional[Path] = None,
         progress: Optional[Path] = typer.Option(None, help="Write live progress to this JSON file")):
    """Write one MCAP file per clip (hands, head pose, steps, events, episodes, face-blurred frames)."""
    from .progress import ProgressFile
    from .robotdata import export_mcap
    clips = [clip] if clip else [p.parent.name for p in sorted(out.glob("*/annotation.json"))]
    for c in clips:
        typer.echo(f"{c}: {export_mcap(out, c, dest, progress=ProgressFile(progress) if progress else None)}")


@app.command("eval")
def eval_(
    pred: Path = typer.Argument(..., help="Pipeline output folder"),
    gold: Optional[Path] = typer.Argument(None, help="JSON: {clip_id: [{start_s, end_s, label}]}; "
                                                     "default: each clip's gold.json made in the studio"),
    tiou: float = 0.75,
    include_review: bool = typer.Option(True, help="Score segments flagged for review too"),
):
    """Score the machine against gold labels: steps (WGO-Bench protocol, plus edges within 0.3 s and how
    often its words were kept) and, from the studio's gold, hands found and fingertip error."""
    if gold is None:
        from .gold import evaluate_gold
        typer.echo(json.dumps(evaluate_gold(pred, include_review), indent=2))
        return
    gold_data = json.loads(gold.read_text(encoding="utf-8"))
    pred_data = {a.meta.clip_id: [s.model_dump() for s in a.segments if include_review or not s.needs_review]
                 for a in load_annotations(pred)}
    typer.echo(json.dumps(evaluate(pred_data, gold_data, tiou), indent=2))


@app.command()
def slam(
    out: Path = typer.Argument(..., help="Pipeline output folder"),
    clip: Optional[str] = typer.Option(None, help="Clip id; default is every clip in the folder"),
    config: Optional[Path] = typer.Option(None, help="YAML config (the slam section is used)"),
    video: Optional[Path] = typer.Option(None, help="Where the source video is now, if it has moved (one clip only)"),
    progress: Optional[Path] = typer.Option(None, help="Write live progress to this JSON file"),
):
    """Camera path and a sparse 3D map for each clip: slam.npz, trajectory.txt (TUM) and map.ply.
    Uses the clip's cached hand tracks to mask the hands out; run `egoannot run` first."""
    from .pipeline import load_perception
    from .schema import EpisodeAnnotation
    from .slam import run_slam, save_slam

    cfg = load_config(config)
    clips = [clip] if clip else [p.parent.name for p in sorted(out.glob("*/annotation.json"))]
    for c in clips:
        clip_dir = out / c
        ann = EpisodeAnnotation.model_validate_json((clip_dir / "annotation.json").read_text(encoding="utf-8"))
        meta = ann.meta.model_copy(update={"path": str(video)}) if video else ann.meta
        if not Path(meta.path).exists():
            typer.echo(f"{c}: video not found at {meta.path}; pass --video", err=True)
            continue
        tracks = load_perception(clip_dir / "perception.npz")[0] if (clip_dir / "perception.npz").exists() else None
        from .progress import ProgressFile
        res = run_slam(meta, tracks, cfg.slam, ProgressFile(progress) if progress else None)
        files = save_slam(res, clip_dir, meta)
        ann.stats["slam"] = res["stats"]
        (clip_dir / "annotation.json").write_text(ann.model_dump_json(indent=2), encoding="utf-8")
        s = res["stats"]
        typer.echo(f"{c}: {s['tracked_frac']:.0%} of frames located, {s['segments']} map segment(s), "
                   f"{s['map_points']} points, reprojection {s['reprojection_rmse_px']} px, units: {s['units']} -> {files['map'].parent}")


@app.command()
def faces(
    out: Path = typer.Argument(..., help="Pipeline output folder"),
    clip: Optional[str] = typer.Option(None, help="Clip id; default is every clip in the folder"),
    video: Optional[Path] = typer.Option(None, help="Where the source video is now, if it has moved (one clip only)"),
    progress: Optional[Path] = typer.Option(None, help="Write live progress to this JSON file"),
):
    """Find the faces to blur in each clip (faces.npz). `egoannot run` does this itself; use it for clips
    annotated before face blurring existed."""
    from .privacy import find_faces
    from .progress import ProgressFile
    from .schema import EpisodeAnnotation

    clips = [clip] if clip else [p.parent.name for p in sorted(out.glob("*/annotation.json"))]
    for c in clips:
        ann = EpisodeAnnotation.model_validate_json((out / c / "annotation.json").read_text(encoding="utf-8"))
        meta = ann.meta.model_copy(update={"path": str(video)}) if video else ann.meta
        if not Path(meta.path).exists():
            typer.echo(f"{c}: video not found at {meta.path}; pass --video", err=True)
            continue
        tr = find_faces(meta, out / c, progress=ProgressFile(progress) if progress else None)
        seen = len(set(tr.det_frame.tolist()))
        typer.echo(f"{c}: faces in {seen} of {len(tr.t)} sampled frames ({tr.kind}) -> {out / c / 'faces.npz'}")


@app.command()
def render(
    out: Path = typer.Argument(..., help="Pipeline output folder"),
    clip: Optional[str] = typer.Option(None, help="Clip id; default is every clip in the folder"),
    width: int = typer.Option(854, help="Width of the annotated video in pixels"),
    every: int = typer.Option(2, help="Keep every Nth frame: 2 halves the file size; 1 keeps every frame"),
    start: float = typer.Option(0.0, help="First second to render"),
    end: float = typer.Option(0.0, help="Last second to render; 0 = to the end"),
    codec: str = typer.Option("mp4v", help="mp4v = small file for Windows players and VLC; h264 = plays anywhere, much larger"),
    video: Optional[Path] = typer.Option(None, help="Where the source video is now, if it has moved (one clip only)"),
    progress: Optional[Path] = typer.Option(None, help="Write live progress to this JSON file"),
):
    """Write annotated.mp4 for each clip: the footage with hands, steps, checks and a timeline drawn on."""
    from .render import render_clip

    clips = [clip] if clip else [p.parent.name for p in sorted(out.glob("*/annotation.json"))]
    for c in clips:
        from .progress import ProgressFile
        dest = render_clip(out, c, width=width, start_s=start, end_s=end, codec=codec, video=video, every=every,
                           progress=ProgressFile(progress) if progress else None)
        typer.echo(f"{c}: {dest}")


@app.command()
def studio(
    port: int = typer.Option(8765, help="Port on this machine"),
    root: Path = typer.Option(Path("."), help="Project folder holding output/, samples/ and configs/"),
):
    """Open the Annotation Studio: a local web page for running the pipeline and reading its results."""
    from .studio.server import serve
    typer.echo(f"Annotation Studio: http://127.0.0.1:{port}  (Ctrl+C to stop)")
    serve(root, port=port)


# the stereo pipeline (Trinet Stereo takes) is its own command group: egoannot stereo run|check-calib|export|takes
from .stereo.cli import app as _stereo_app  # noqa: E402

app.add_typer(_stereo_app, name="stereo")

# Harbor tasks whose answers the stereo pipeline measured: egoannot bench build|validate
from .bench.cli import app as _bench_app  # noqa: E402

app.add_typer(_bench_app, name="bench")


if __name__ == "__main__":
    app()

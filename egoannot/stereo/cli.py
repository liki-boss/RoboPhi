"""egoannot stereo run | check-calib | export | takes"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from ..vlm import QuotaExhausted, load_env_file
from .config import load_preset, load_stereo_config
from .ingest import scan_folder
from .orchestrator import STAGE_NAMES, run_take

app = typer.Typer(add_completion=False, help="Stereo pipeline for Trinet Stereo takes (separate from `egoannot run`).")
DEFAULT_CONFIG = Path("configs/stereo.yaml")


def _take(folder: Path, base: str | None):
    takes = scan_folder(folder.resolve())
    if base:
        takes = [t for t in takes if t.base == base.lower()]
    if not takes:
        raise typer.BadParameter(f"no Trinet take in {folder}")
    if len(takes) > 1:
        raise typer.BadParameter(f"{len(takes)} takes in {folder}: pass --take with one of " + ", ".join(t.base for t in takes))
    return takes[0]


def _cfg(config: Path, preset: Optional[str], params: Optional[str], **over):
    extra = {}
    if preset:
        extra.update(load_preset(config.parent / "stereo_presets", preset).model_dump())
    if params:
        extra.update(json.loads(params))
    extra.update({k: v for k, v in over.items() if v is not None})
    return load_stereo_config(config, extra)


def _progress(path: Optional[Path]):
    if path is None:
        return lambda stage, n=0, total=0: typer.echo(f"{stage} {n}/{total}" if total else stage)
    from ..progress import ProgressFile
    return ProgressFile(path)


@app.command()
def run(folder: Path = typer.Argument(..., help="Folder holding the take's files"),
        take: Optional[str] = typer.Option(None, help="takeNNNN, if the folder holds several takes"),
        config: Path = typer.Option(DEFAULT_CONFIG, help="Stereo config yaml"),
        preset: Optional[str] = typer.Option(None, help="Parameter preset name (configs/stereo_presets)"),
        params: Optional[str] = typer.Option(None, help="JSON object of parameter overrides"),
        start: Optional[float] = typer.Option(None, help="Start this many seconds into the take"),
        max_seconds: Optional[float] = typer.Option(None, help="Only this many seconds (0 = to the end)"),
        provider: Optional[str] = typer.Option(None, help="gemini | anthropic | mock | none"),
        from_stage: Optional[str] = typer.Option(None, help="Re-run from this stage: " + ", ".join(STAGE_NAMES)),
        until: Optional[str] = typer.Option(None, help="Stop after this stage"),
        task: str = typer.Option("", help="The overall task, if known"),
        progress: Optional[Path] = typer.Option(None, help="Write live progress JSON here")) -> None:
    load_env_file()
    cfg = _cfg(config, preset, params, start_s=start, max_seconds=max_seconds, vlm_provider=provider)
    for name, val in (("from-stage", from_stage), ("until", until)):
        if val and val not in STAGE_NAMES:
            raise typer.BadParameter(f"--{name} must be one of {', '.join(STAGE_NAMES)}")
    t = _take(folder, take)
    try:
        state = run_take(t, cfg, Path.cwd(), from_stage=from_stage, until=until, task=task, progress=_progress(progress))
    except QuotaExhausted as e:
        typer.echo(f"Model quota used up: {e}", err=True)
        raise typer.Exit(3)
    for name in STAGE_NAMES:
        s = state["stages"][name]
        typer.echo(f"{s['label']:<22} {s['status']:<8} {json.dumps(s.get('summary', {}))[:160]}")


@app.command("check-calib")
def check_calib(folder: Path, take: Optional[str] = None, config: Path = typer.Option(DEFAULT_CONFIG),
                start: Optional[float] = None, max_seconds: Optional[float] = None,
                progress: Optional[Path] = typer.Option(None)) -> None:
    """Pair the eyes and check the calibration on the take (no hands, no model)."""
    cfg = _cfg(config, None, None, start_s=start, max_seconds=max_seconds)
    t = _take(folder, take)
    state = run_take(t, cfg, Path.cwd(), from_stage="calib", until="calib", progress=_progress(progress))
    typer.echo(json.dumps(state["stages"]["calib"].get("summary", {}), indent=1))


@app.command()
def export(folder: Path, take: Optional[str] = None, config: Path = typer.Option(DEFAULT_CONFIG),
           preset: Optional[str] = None, params: Optional[str] = None,
           progress: Optional[Path] = typer.Option(None)) -> None:
    """Re-write the exports (MCAP, Label Studio, tables) from the finished stages."""
    cfg = _cfg(config, preset, params)
    t = _take(folder, take)
    run_take(t, cfg, Path.cwd(), from_stage="export", progress=_progress(progress))


@app.command()
def takes(folder: Path = typer.Argument(Path("samples_stereo"))) -> None:
    """List the takes in a folder and its subfolders."""
    from .ingest import candidate_folders
    for f in candidate_folders([folder]):
        for t in scan_folder(f):
            typer.echo(f"{t.take_id:<40} {'complete' if not t.missing else 'missing ' + ','.join(t.missing):<30} "
                       f"{sum(t.sizes.values()) / 1e9:6.2f} GB  {t.info.get('task', '')}")

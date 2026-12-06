"""egoannot bench build | validate

    egoannot bench build output_stereo/<take_id> samples_stereo/<folder> --out bench/<name>
    egoannot bench validate bench/<name>
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(add_completion=False, help="Build Harbor tasks whose answers the stereo pipeline measured, and check them.")


@app.command()
def build(output: Path = typer.Argument(..., help="The take's stereo output folder (output_stereo/<take_id>)"),
          folder: Path = typer.Argument(..., help="The folder holding the take's videos"),
          out: Path = typer.Option(..., help="Where to write the tasks"),
          take: Optional[str] = typer.Option(None, help="takeNNNN, if the folder holds several takes"),
          families: str = typer.Option("depth,motion,grip", help="Comma-separated task kinds; contact and timing are "
                                       "experimental (the fingertip gap goes wrong at surface edges)"),
          max_per_family: int = typer.Option(40, help="At most this many tasks of each kind"),
          width: int = typer.Option(1024, help="Image width in pixels"),
          views: str = typer.Option("L", help="L = left lens only; LR = both lenses per moment"),
          dry_run: bool = typer.Option(False, help="Only report what would be built")) -> None:
    """Pick clear-cut moments from a processed take and write them as Harbor tasks with a manifest."""
    from ..stereo.ingest import scan_folder
    from .measure import BenchParams, TakeData, find_tasks
    from .package import build_tasks

    if views not in ("L", "LR"):
        raise typer.BadParameter("views must be L or LR")
    td = TakeData(output)
    fams = tuple(f.strip() for f in families.split(",") if f.strip())
    p = BenchParams(families=fams, max_per_family=max_per_family)
    chosen, report = find_tasks(td, p)
    for fam, r in report.get("families", {}).items():
        typer.echo(f"{fam:8s} candidates {r['candidates']:5d}  head steady {r['head_steady']:5d}  selected {r['selected']:3d}  "
                   f"answers {r['answers']}")
    if report.get("skipped"):
        typer.echo(f"Skipped: {report['skipped']}")
        raise typer.Exit(1)
    if dry_run:
        return
    takes = scan_folder(folder.resolve())
    if take:
        takes = [t for t in takes if t.base == take.lower()]
    if len(takes) != 1:
        raise typer.BadParameter(f"expected one take in {folder}, found {len(takes)}")
    m = build_tasks(td, takes[0].files, chosen, out, report, width=width, views=views, progress=typer.echo)
    typer.echo(f"Wrote {len(m['tasks'])} tasks to {out} (manifest {m['id']})")


@app.command()
def evaluate(tasks: list[Path] = typer.Argument(..., help="One or more task folders written by `bench build`"),
             model: list[str] = typer.Option(..., help="Gemini model id; repeat for several"),
             out: Path = typer.Option(Path("bench_out/eval"), help="Where runs and the summary go"),
             take_output: Optional[Path] = typer.Option(None, help="The take's stereo output, for the depth height check"),
             n_concurrent: int = typer.Option(4, help="Harbor trials at once"),
             harbor: Optional[str] = typer.Option(None, help="Path to the harbor executable"),
             summary_only: bool = typer.Option(False, help="Only rebuild the summary from earlier runs"),
             collect: bool = typer.Option(False, help="Don't run: read each (model, folder) job as far as it got "
                                                     "(for a run that was stopped), then summarise")) -> None:
    """Run each model on each task folder through Harbor (Gemini agent) and summarise what they get right."""
    from .evaluate import collect_partial, run_model, summarise

    if collect:
        for t in tasks:
            for m in model:
                run = collect_partial(t, m, out)
                typer.echo(f"{m} on {t}: {len(run['rows'])}/{run['tasks_in_folder']} trials finished")
    elif not summary_only:
        for t in tasks:
            for m in model:
                typer.echo(f"Harbor: {m} on {t}")
                run = run_model(t, m, out, harbor=harbor, n_concurrent=n_concurrent)
                ok = sum(1 for r in run["rows"] if r["reward"] == 1.0)
                bad = sum(1 for r in run["rows"] if r["crashed"])
                typer.echo(f"  {ok}/{len(run['rows'])} right, {bad} crashed")
    summarise(out, take_output)
    typer.echo((out / "summary.md").read_text(encoding="utf-8"))


@app.command()
def validate(tasks: Path = typer.Argument(..., help="Folder of tasks written by `bench build`"),
             docker: bool = typer.Option(True, help="Also run Harbor's nop and oracle agents in Docker"),
             harbor: Optional[str] = typer.Option(None, help="Path to the harbor executable"),
             n_concurrent: int = typer.Option(4, help="Harbor trials at once"),
             jobs: Optional[Path] = typer.Option(None, help="Harbor jobs folder (default: <tasks>_jobs)")) -> None:
    """Structure and leak checks, grader mutants, and Harbor nop (must score 0) / oracle (must score 1)."""
    from .validate import validate as run

    res = run(tasks, harbor=harbor, run_docker=docker, n_concurrent=n_concurrent, jobs=jobs, progress=typer.echo)
    typer.echo(f"tasks {res['tasks']}  structure problems {len(res['structure'])}  "
               f"grader cases {res['mutant_cases']} (failed {res['mutant_failures']})")
    for agent, r in res.get("harbor", {}).items():
        if agent == "skipped":
            typer.echo(f"harbor skipped: {r}")
        else:
            typer.echo(f"harbor {agent:6s} trials {r['trials']}  wrong {len(r['wrong'])}  ({r['job_dir']})")
    if res["structure"]:
        typer.echo(json.dumps(res["structure"], indent=1)[:3000])
    typer.echo("VALID" if res["valid"] else "NOT VALID")
    if not res["valid"]:
        raise typer.Exit(1)

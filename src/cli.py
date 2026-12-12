"""cable-router CLI.

    uv run python -m src.cli build  --config config/sample_xt60.yaml
    uv run python -m src.cli render --config config/sample_xt60.yaml
    uv run python -m src.cli assets            # regenerate XT60 / XT30 GLBs via Blender
"""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

import typer

from .core.pipeline import build as run_build
from .core.schema import Config, load_config

ROOT = Path(__file__).resolve().parent.parent
app = typer.Typer(add_completion=False, pretty_exceptions_show_locals=False, help="3D cable routing / verification / rendering for XT60 / XT30 connectors")


def find_blender(cfg: Config | None = None) -> str:
    candidates = [cfg.render.blender if cfg else None, os.environ.get("BLENDER"), shutil.which("blender")]
    candidates += sorted(glob.glob(os.path.expanduser("~/opt/blender-*/blender")), reverse=True)
    for c in candidates:
        if c and Path(c).exists():
            return c
    typer.secho("Blender not found. Set render.blender in the config, $BLENDER, or put 'blender' on PATH.", fg="red", err=True)
    raise typer.Exit(2)


def _print_report(rep: dict) -> None:
    s = rep["summary"]
    ok = lambda b: typer.style("OK", fg="green") if b else typer.style("NG", fg="red", bold=True)
    typer.echo("")
    typer.secho(f"== Cable routing report ({rep.get('mode', 'separate')}) ==", bold=True)
    b = rep.get("bundle")
    if b:
        typer.echo(
            f"  {'bundle':<10} {'Ø' + format(b['outer_diameter_mm'], '.1f'):<10} length {b['length_mm']:8.2f} mm   "
            f"min bend R {b['min_bend_radius_mm']:7.2f} mm (req >= {b['required_min_bend_radius_mm']}) {ok(b['bend_radius_ok'])}"
            f"   twist {b['twist_deg']:.1f} deg, render_as={b['render_as']}"
        )
    for cab in rep["cables"]:
        typer.echo(
            f"  {cab['name']:<10} {cab['label']:<10} length {cab['length_mm']:8.2f} mm   "
            f"min bend R {cab['min_bend_radius_mm']:7.2f} mm (req >= {s['required_min_bend_radius_mm']}) {ok(cab['bend_radius_ok'])}"
        )
    for w in (b or {}).get("waypoints", []):
        fixed = f"axis err {w['direction_error_deg']:.2f} deg" if w["direction_fixed"] else "free tangent"
        if w.get("turn"):
            fixed += f"   turn {w['turn']} -> heading {w['direction']}"
        fixed += f"   (heading change {w['heading_change_deg']:.1f} deg)"
        typer.echo(f"  waypoint {w['id']:<12} at {w['at_length_mm']:7.1f} mm   pos err {w['position_error_mm']:.3f} mm   {fixed}")
    hs = rep.get("heat_shrink")
    if hs:
        for sl in hs["sleeves"]:
            typer.echo(f"  {sl['name']:<26} {sl['length_mm']:5.1f} mm (cup {sl['over_connector_mm']:.1f} + wire {sl['over_wire_mm']:.1f})   "
                       f"OD {sl['outer_diameter_cup_mm']:.2f}/{sl['outer_diameter_wire_mm']:.2f} mm   "
                       f"+/- gap {sl.get('pair_gap_mm', float('nan')):.2f} mm   (visual only)")
    typer.echo("  -- interference / clearance --")
    for ch in rep["checks"]:
        state = typer.style("INTERFERENCE", fg="red", bold=True) if ch["interference"] else ok(ch["clearance_ok"])
        typer.echo(
            f"  {ch['a']:<10} <-> {ch['b']:<10} min dist {ch['min_distance_mm']:7.2f} mm   "
            f"clearance {ch['clearance_distance_mm']:7.2f} mm (req >= {ch['required_clearance_mm']:.2f}) {state}"
        )
    typer.echo(f"  bend radius: {ok(s['bend_radius_ok'])}   interference: "
               f"{typer.style('YES', fg='red', bold=True) if s['interference'] else typer.style('none', fg='green')}   "
               f"clearance: {ok(s['clearance_ok'])}")
    for w in rep["warnings"]:
        typer.secho(f"  WARNING: {w}", fg="yellow")
    typer.secho(f"  status: {rep['status']}", bold=True, fg="green" if rep["status"] == "OK" else "yellow")


@app.command()
def build(config: Path = typer.Option(..., "--config", "-c", exists=True, dir_okay=False, help="YAML config"),
          strict: bool = typer.Option(False, help="exit with code 1 if any check fails"),
          hide_clamps: bool = typer.Option(False, "--hide-clamps", help="leave clamp rings out of assembly.glb")) -> None:
    """Route the cables, verify them and write output/assembly.glb + output/report.json."""
    cfg = load_config(config)
    if hide_clamps:
        cfg.output.show_clamps = False
    typer.echo(f"Routing {cfg.connectors[0].id} -> {cfg.connectors[1].id} ...")
    res = run_build(cfg)
    _print_report(res.report)
    typer.echo(f"\n  wrote {res.assembly_path}\n  wrote {res.report_path}")
    if strict and res.report["status"] != "OK":
        raise typer.Exit(1)


@app.command()
def render(config: Path = typer.Option(..., "--config", "-c", exists=True, dir_okay=False),
           rebuild: bool = typer.Option(False, help="always run build first"),
           output: Path | None = typer.Option(None, help="PNG path (default: <output.dir>/render.png)"),
           samples: int | None = typer.Option(None, help="override render.samples"),
           hide_clamps: bool = typer.Option(False, "--hide-clamps", help="do not render clamp rings")) -> None:
    """Render output/assembly.glb headlessly with Blender (builds it first if missing)."""
    cfg = load_config(config)
    assembly = cfg.output.dir / "assembly.glb"
    inputs = [config, *(m.model for m in [*cfg.connectors, *cfg.obstacles])]
    stale = not assembly.exists() or any(p.exists() and p.stat().st_mtime > assembly.stat().st_mtime for p in inputs)
    if rebuild or stale:
        typer.echo("assembly.glb missing or stale -> running build")
        res = run_build(cfg)
        _print_report(res.report)
    png = output or (cfg.output.dir / "render.png")
    r = cfg.render
    cmd = [
        find_blender(cfg), "--background", "--factory-startup", "--python", str(ROOT / "src" / "render" / "render_scene.py"), "--",
        "--input", str(assembly), "--output", str(png),
        "--samples", str(samples or r.samples), "--resolution", str(r.resolution[0]), str(r.resolution[1]),
        "--engine", r.engine, "--device", r.device, "--background-color", r.background,
    ]
    if hide_clamps or not cfg.output.show_clamps:
        cmd += ["--hide-prefix", "clamp/"]
    typer.echo("$ " + " ".join(cmd))
    proc = subprocess.run(cmd)
    if proc.returncode != 0 or not png.exists():
        typer.secho("Blender render failed", fg="red", err=True)
        raise typer.Exit(proc.returncode or 1)
    typer.secho(f"wrote {png}", fg="green")


@app.command()
def assets(out_dir: Path = typer.Option(ROOT / "assets", help="output directory"),
           connector: list[str] = typer.Option(["xt60", "xt30"], "--connector", help="connector family to generate (xt60 / xt30, repeatable)")) -> None:
    """Generate assets/<xt60|xt30>_{male,female}.glb with Blender."""
    blender = find_blender()
    for name in connector:
        script = ROOT / "src" / "assets_gen" / f"generate_{name.lower()}.py"
        if not script.exists():
            typer.secho(f"unknown connector '{name}' (no {script.name})", fg="red", err=True)
            raise typer.Exit(2)
        rc = subprocess.run([blender, "--background", "--factory-startup", "--python", str(script), "--", "--out-dir", str(out_dir)]).returncode
        if rc != 0:
            raise typer.Exit(rc)


if __name__ == "__main__":
    app()

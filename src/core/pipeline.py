"""build: config -> routes -> meshes -> collision checks -> assembly.glb + report.json"""

from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

from . import collision
from .bundle import bundle_ends, route_bundle
from .corners import CornerSpec, corner_report, corner_route
from .waypoints import ChainProblem, ChainRouter, WaypointSpec, chain_route, resolve_headings, waypoint_report
from .geometry import YUP_TO_ZUP, Port, connector_ports, load_placed
from .heat_shrink import add_heat_shrink
from .mesh_builder import build_assembly, color_mesh, export_glb, sweep_circle
from .router import CableRoute, CableSpec, RouteProblem, route_cables
from .schema import Config

POLARITY_LABEL = {"pos": "red (+)", "neg": "black (-)"}


@dataclass
class BuildResult:
    report: dict
    assembly_path: Path
    report_path: Path


def _surface_points(mesh: trimesh.Trimesh, spacing_mm: float = 0.6, cap: int = 60000) -> np.ndarray:
    n = int(min(cap, max(500, mesh.area / spacing_mm**2)))
    pts, _ = trimesh.sample.sample_surface(mesh, n, seed=0)
    return np.vstack([pts, mesh.vertices])


def _port_dict(p: Port) -> dict:
    return {"node": p.name, "position_mm": np.round(p.position, 3).tolist(), "direction": np.round(p.direction, 5).tolist()}


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


WAYPOINT_TOL_MM = 0.05
WAYPOINT_ANGLE_TOL_DEG = 1.0


def _ring(r_in: float, width: float, centre, axis) -> trimesh.Trimesh:
    ring = trimesh.creation.annulus(r_min=r_in, r_max=r_in + 1.6, height=width, sections=48)
    m = trimesh.geometry.align_vectors(np.array([0.0, 0.0, 1.0]), np.asarray(axis, float))
    m[:3, 3] = centre
    ring.apply_transform(m)
    return ring


def _add_clamps(scene: trimesh.Scene, cfg: Config, bundle_info: dict) -> int:
    """Waypoint frame nodes and clamp rings. Clamps are visual only: they are added after routing
    and verification, and are never part of the optimiser or the FCL checks."""
    from .mesh_builder import color_mesh as _color
    r_in = bundle_info["outer_diameter_mm"] / 2 + 0.4
    by_id = {w.id: w for w in cfg.cable.waypoints}
    n = 0
    for rep in bundle_info["waypoints"]:
        w = by_id.get(rep["id"])
        if w is None:                       # implicit join corner: inherits clamp settings from the last corner
            w = cfg.cable.waypoints[-1].model_copy(update={
                "id": rep["id"], "position_mm": tuple(rep["position_mm"]), "turn": None,
                "clamps": len(rep.get("clamps", [])) if rep.get("clamps") is not None else 0})
        t = np.asarray(rep.get("direction") or rep["tangent"], float)
        frame = trimesh.geometry.align_vectors(np.array([0.0, 0.0, 1.0]), t)
        frame[:3, 3] = w.position_mm
        # same node convention as ports: local +Z (Blender) == cable heading
        scene.graph.update(frame_to=f"waypoint/{w.id}", frame_from=scene.graph.base_frame, matrix=frame @ YUP_TO_ZUP)
        if not cfg.output.show_clamps or w.clamp_count() == 0:
            continue
        if "clamps" in rep:                 # corner: clamps on the legs around the corner
            places = [(np.asarray(cl["centre_mm"]), np.asarray(cl["axis"])) for cl in rep["clamps"]]
        elif w.clamp_count() == 1:
            places = [(np.asarray(w.position_mm, float), t)]
        else:
            e = w.hold_length_mm / 2 - w.clamp_width_mm / 2
            places = [(np.asarray(w.position_mm, float) + k * e * t, t) for k in (-1, 1)]
        for k, (centre, axis) in enumerate(places):
            suffix = "" if len(places) == 1 else "_ab"[k + 1]
            name = f"clamp/{w.id}{'_' + suffix if suffix else ''}"
            scene.add_geometry(_color(_ring(r_in, w.clamp_width_mm, centre, axis), "#9AA0A6", name.replace("/", "_"), roughness=0.35),
                               node_name=name, geom_name=name)
            n += 1
    return n


def resolve_pair_clearance(cfg: Config, ports) -> tuple[float, str]:
    """Gap required between the + and - wires. The connector pin pitch fixes the gap at the roots,
    so by default the requirement is min(min_clearance, pitch gap)."""
    c = cfg.cable
    if c.pair_clearance_mm is not None:
        return c.pair_clearance_mm, f"pair_clearance_mm = {c.pair_clearance_mm} mm (configured)"
    gaps = [float(np.linalg.norm(pp["pos"].position - pp["neg"].position)) - c.outer_diameter_mm for pp in ports]
    root_gap = max(0.0, np.floor(min(gaps) * 1000) / 1000)
    if root_gap < c.min_clearance_mm:
        return root_gap, (f"limited by connector pin pitch: wire gap at the roots is {root_gap:.2f} mm "
                          f"(< min_clearance_mm {c.min_clearance_mm}); the pair must not get closer than that")
    return c.min_clearance_mm, f"min_clearance_mm = {c.min_clearance_mm} mm"


def _route_bundle(cfg: Config, ports, obstacle_points):
    """Route the +/- pair as one abstract cable, then derive the two wires from it."""
    c = cfg.cable
    ends = bundle_ends(ports[0], ports[1])
    od = c.bundle.outer_diameter_mm or (ends.pitch_mm + c.outer_diameter_mm)
    rmin = c.bundle.min_bend_radius_mm or (c.min_bend_radius_mm + ends.pitch_mm / 2)
    heads = resolve_headings(ends.start.direction, c.waypoints) if c.waypoints and c.waypoints[0].kind == "pass" \
        else [(None, False, None)] * len(c.waypoints)
    wps = [WaypointSpec(w.id, np.asarray(w.position_mm, float), d, w.hold_length_mm, fixed, turn)
           for w, (d, fixed, turn) in zip(c.waypoints, heads)]
    chain_state = {}

    corner_mode = bool(c.waypoints) and c.waypoints[0].kind == "corner"
    corners = [CornerSpec(w.id, np.asarray(w.position_mm, float),
                          None if w.turn is None else (w.turn.axis, w.turn.deg),
                          w.clamp_count(), w.clamp_width_mm, w.clamp_offset_mm) for w in c.waypoints]

    def route_fn(r):
        if corner_mode:
            radius = max(c.corner_radius_mm or 0.0, r * 1.02)
            route, infos = corner_route("bundle", ends.start, ends.end, corners, radius, c.tangent_length_mm,
                                         join_clamps=c.join_clamps)
            chain_state.update(route=route, corners=infos, radius=radius)
            return route, {"stage": 0, "optimized": False, "log": [
                f"corner routing: {len(infos)} corner(s) incl. joins, fillet R={radius:.2f} mm (no optimisation)"]}
        if not wps:
            (route,), info = route_cables(make_problem(r), optimize_path=c.optimize)
            return route, info
        prob = ChainProblem(ends.start, ends.end, wps, c.tangent_length_mm, od, r, c.min_clearance_mm, obstacle_points,
                            corner_style=c.corner_style,
                            corner_radius=None if c.corner_radius_mm is None else max(c.corner_radius_mm, r))
        res = ChainRouter(prob).solve(c.optimize)
        route = chain_route("bundle", prob, res)
        chain_state.update(problem=prob, result=res, route=route)
        return route, res.info

    make_problem = lambda r: RouteProblem(
        cables=[CableSpec(name="bundle", start=ends.start, end=ends.end)],
        tangent_length=c.tangent_length_mm,
        outer_diameter=od,
        min_bend_radius=r,
        min_clearance=c.min_clearance_mm,
        obstacle_points=obstacle_points,
    )
    bundle_route, wires, info, winfo = route_bundle(
        ends, {pol: (ports[0][pol], ports[1][pol]) for pol in ("pos", "neg")}, route_fn, rmin,
        c.min_bend_radius_mm, optimize_path=c.optimize)
    bundle_info = {
        "render_as": c.bundle.render_as,
        "outer_diameter_mm": round(float(od), 3),
        "length_mm": round(bundle_route.length_mm, 3),
        "spline_length_mm": round(bundle_route.spline_length_mm, 3),
        "min_bend_radius_mm": round(bundle_route.min_bend_radius_mm, 3),
        "min_bend_radius_at_mm": round(bundle_route.min_bend_radius_at_mm, 2),
        "required_min_bend_radius_mm": round(float(rmin), 3),
        "bend_radius_ok": bool(bundle_route.min_bend_radius_mm + 1e-6 >= rmin),
        "from": _port_dict(ends.start),
        "to": _port_dict(ends.end),
        "control_points_mm": np.round(bundle_route.ctrl, 3).tolist(),
        **winfo,
    }
    if corner_mode:
        bundle_info["waypoints"] = corner_report(chain_state["route"], chain_state["corners"], chain_state["radius"])
        bundle_info["corner_routing"] = True
    elif wps:
        bundle_info["waypoints"] = waypoint_report(chain_state["route"], chain_state["problem"], chain_state["result"])
    return wires, info, bundle_route, bundle_info


def build(cfg: Config) -> BuildResult:
    c = cfg.cable
    placed = [load_placed(conn) for conn in cfg.connectors]
    obstacles = [load_placed(o) for o in cfg.obstacles]
    ports = [connector_ports(ps, conn) for ps, conn in zip(placed, cfg.connectors)]

    bodies = {ps.id: ps.combined() for ps in [*placed, *obstacles]}
    obstacle_points = np.vstack([_surface_points(m) for m in bodies.values()])

    pair_clearance, pair_note = resolve_pair_clearance(cfg, ports)
    bundle_info = None
    if c.bundle.enabled:
        routes, info, bundle_route, bundle_info = _route_bundle(cfg, ports, obstacle_points)
    else:
        specs = [CableSpec(name=pol, start=ports[0][pol], end=ports[1][pol]) for pol in ("pos", "neg")]
        problem = RouteProblem(
            cables=specs,
            tangent_length=c.tangent_length_mm,
            outer_diameter=c.outer_diameter_mm,
            min_bend_radius=c.min_bend_radius_mm,
            min_clearance=c.min_clearance_mm,
            pair_clearance=pair_clearance,
            obstacle_points=obstacle_points,
        )
        routes, info = route_cables(problem, optimize_path=c.optimize)

    if bundle_info and c.bundle.render_as == "single":
        cable_meshes = {"bundle": color_mesh(sweep_circle(bundle_route.centerline, bundle_info["outer_diameter_mm"] / 2, segments=40),
                                             c.bundle.color, "cable_bundle")}
    else:
        cable_meshes = {
            r.name: color_mesh(sweep_circle(r.centerline, c.outer_diameter_mm / 2, segments=32), getattr(c.colors, r.name), f"cable_{r.name}")
            for r in routes
        }
    checks = collision.verify(routes, bodies, c.outer_diameter_mm, c.min_clearance_mm, c.root_allowance_mm, pair_clearance)
    if bundle_info:
        # the bundle envelope must also stay clear of connectors / obstacles
        checks += collision.verify([bundle_route], bodies, bundle_info["outer_diameter_mm"], c.min_clearance_mm, c.root_allowance_mm)

    port_frames = {f"{cid}/{p.name}": p.frame for cid, pp in zip([x.id for x in cfg.connectors], ports) for p in pp.values()}
    scene = build_assembly(placed, cable_meshes, port_frames, obstacles)
    if bundle_info and bundle_info.get("waypoints"):
        bundle_info["clamps_in_assembly"] = _add_clamps(scene, cfg, bundle_info)
    heat_shrink_info = add_heat_shrink(scene, cfg, routes)
    out_dir = cfg.output.dir
    out_dir.mkdir(parents=True, exist_ok=True)
    assembly_path = out_dir / "assembly.glb"
    export_glb(scene, assembly_path)

    report = make_report(cfg, ports, routes, info, checks, assembly_path)
    report["summary"]["required_pair_clearance_mm"] = round(float(pair_clearance), 3)
    report["check_rules"]["pair_clearance"] = pair_note
    report["mode"] = "bundle" if bundle_info else "separate"
    if heat_shrink_info:
        report["heat_shrink"] = heat_shrink_info
        report["check_rules"]["heat_shrink"] = ("visual only: excluded from routing and from all collision checks; "
                                                "+/- sleeve gap per connector is reported (warning if they overlap)")
        report["warnings"] += heat_shrink_info["warnings"]
        if any(s.get("pair_gap_mm", 0.0) < 0 for s in heat_shrink_info["sleeves"]):
            report["status"] = "WARNING"
    if bundle_info:
        report["bundle"] = bundle_info
        report["summary"]["bundle_length_mm"] = bundle_info["length_mm"]
        report["summary"]["bundle_min_bend_radius_mm"] = bundle_info["min_bend_radius_mm"]
        if not bundle_info["bend_radius_ok"]:
            report["summary"]["bend_radius_ok"] = False
            report["warnings"].append(f"bundle: min bend radius {bundle_info['min_bend_radius_mm']:.2f} mm < "
                                      f"{bundle_info['required_min_bend_radius_mm']} mm")
            report["status"] = "WARNING"
        wps = bundle_info.get("waypoints") or []
        if wps:
            bad = [w for w in wps if w["position_error_mm"] > WAYPOINT_TOL_MM
                   or w.get("direction_error_deg", 0.0) > WAYPOINT_ANGLE_TOL_DEG]
            report["summary"]["waypoints_ok"] = not bad
            report["check_rules"]["clamps"] = "visual only: excluded from routing and from all collision checks"
            report["check_rules"]["waypoints"] = (f"centreline within {WAYPOINT_TOL_MM} mm of each waypoint, "
                                                  f"axis within {WAYPOINT_ANGLE_TOL_DEG} deg where a direction is fixed")
            for w in bad:
                report["warnings"].append(f"waypoint {w['id']}: error {w['position_error_mm']} mm / "
                                          f"{w.get('direction_error_deg', 0)} deg")
            if bad:
                report["status"] = "WARNING"
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
    return BuildResult(report, assembly_path, report_path)


def make_report(cfg: Config, ports, routes: list[CableRoute], info: dict, checks, assembly_path: Path) -> dict:
    c = cfg.cable
    cables = []
    for r in routes:
        cables.append({
            "name": f"cable_{r.name}",
            "polarity": r.name,
            "color": getattr(c.colors, r.name),
            "label": POLARITY_LABEL[r.name],
            "from": {"connector": cfg.connectors[0].id, **_port_dict(r.start)},
            "to": {"connector": cfg.connectors[1].id, **_port_dict(r.end)},
            "length_mm": round(r.length_mm, 3),
            "spline_length_mm": round(r.spline_length_mm, 3),
            "straight_root_length_mm": round(2 * r.tangent_length, 3),
            "min_bend_radius_mm": round(r.min_bend_radius_mm, 3),
            "min_bend_radius_at_mm": round(r.min_bend_radius_at_mm, 2),
            "bend_radius_ok": bool(r.min_bend_radius_mm + 1e-6 >= c.min_bend_radius_mm),
            "control_points_mm": np.round(r.ctrl, 3).tolist(),
            "curvature_samples": len(r.curvature_samples),
        })
    interference = any(ch.collision for ch in checks)
    clearance_ok = all(ch.clearance_ok for ch in checks)
    bend_ok = all(x["bend_radius_ok"] for x in cables)
    warnings = []
    for x in cables:
        if not x["bend_radius_ok"]:
            warnings.append(f"{x['name']}: min bend radius {x['min_bend_radius_mm']:.2f} mm < {c.min_bend_radius_mm} mm")
    for ch in checks:
        if ch.collision:
            warnings.append(f"interference: {ch.a} <-> {ch.b}")
        elif not ch.clearance_ok:
            warnings.append(f"clearance: {ch.a} <-> {ch.b} = {ch.clearance_distance_mm:.2f} mm < {ch.required_clearance_mm} mm")
    pen = info.get("penalties", {})
    return {
        "generated_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "units": "mm",
        "frame": "world Z-up (assembly.glb is glTF Y-up, metres)",
        "status": "OK" if (bend_ok and clearance_ok and not interference) else "WARNING",
        "summary": {
            "cable_lengths_mm": {x["name"]: x["length_mm"] for x in cables},
            "min_bend_radius_mm": round(min(x["min_bend_radius_mm"] for x in cables), 3),
            "required_min_bend_radius_mm": c.min_bend_radius_mm,
            "bend_radius_ok": bend_ok,
            "interference": interference,
            "min_clearance_cable_pair_mm": round(float(min(ch.clearance_distance_mm for ch in checks if ch.b.startswith("cable_"))), 3),
            "min_clearance_cable_body_mm": round(float(min((ch.clearance_distance_mm for ch in checks if not ch.b.startswith("cable_")), default=float("inf"))), 3),
            "required_min_clearance_mm": c.min_clearance_mm,
            "clearance_ok": clearance_ok,
        },
        "cable_spec": c.model_dump(mode="json"),
        "cables": cables,
        "checks": [ch.as_dict() for ch in checks],
        "check_rules": {
            "interference": f"full cable except {c.root_allowance_mm} mm at each port (root allowance)",
            "clearance": f"cable section outside the straight roots ({c.tangent_length_mm} mm from each port)",
        },
        "optimizer": {
            "stage": info.get("stage"),
            "optimized": info.get("optimized"),
            "handles_mm": info.get("handles_mm"),
            "residual_penalties": {k: round(v, 6) for k, v in pen.items()},
            "log": info.get("log", []),
        },
        "warnings": warnings,
        "connectors": [
            {"id": conn.id, "model": str(conn.model), "position_mm": list(conn.position_mm), "rotation_deg": list(conn.rotation_deg),
             "ports": {k: _port_dict(v) for k, v in pp.items()}}
            for conn, pp in zip(cfg.connectors, ports)
        ],
        "obstacles": [{"id": o.id, "model": str(o.model)} for o in cfg.obstacles],
        "outputs": {"assembly_glb": str(assembly_path)},
    }

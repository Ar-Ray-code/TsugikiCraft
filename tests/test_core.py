"""Unit tests (no Blender needed except for the asset-based test, which is skipped if assets are missing)."""

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from src.core.geometry import Port, connector_ports, load_placed
from src.core.mesh_builder import hex_to_linear_rgba, sweep_circle
from src.core.router import RouteProblem, CableSpec, bezier_to_6pt, curvature, make_spline, route_cables, arc_length
from src.core.schema import Config, Connector, load_config

ROOT = Path(__file__).resolve().parent.parent


def test_config_validation():
    cfg = load_config(ROOT / "examples" / "001" / "recipe.yaml")
    assert cfg.connectors[0].model == (ROOT / "assets" / "xt60_male.glb").resolve()  # relative to the recipe
    assert cfg.output.dir == (ROOT / "examples" / "001" / "output").resolve()
    assert cfg.cable.min_bend_radius_mm == 22.5
    assert cfg.connectors[1].rotation_deg == (0.0, 90.0, 45.0)
    with pytest.raises(ValidationError):
        Config.model_validate({"connectors": [], "cable": {}})
    with pytest.raises(ValidationError):
        Config.model_validate({**cfg.model_dump(), "cable": {**cfg.cable.model_dump(), "colors": {"pos": "red"}}})


def test_knot_insertion_keeps_curve():
    ctrl = np.array([[0, 0, 0], [0, 0, 30], [50, 20, 30], [60, 40, 0]], float)
    u = np.linspace(0, 1, 50)
    assert np.allclose(make_spline(ctrl)(u), make_spline(bezier_to_6pt(ctrl))(u), atol=1e-9)


def test_curvature_and_length_of_circle_like_arc():
    # quarter circle (radius 50) approximated by a cubic Bezier: curvature ~ 1/50, length ~ 78.54
    k = 0.5522847498 * 50
    ctrl = np.array([[50, 0, 0], [50, k, 0], [k, 50, 0], [0, 50, 0]], float)
    sp = make_spline(ctrl)
    kap = curvature(sp, np.linspace(0, 1, 100))
    assert np.allclose(1 / kap, 50, rtol=3e-2)  # Bezier circle approximation
    assert arc_length(sp) == pytest.approx(np.pi * 25, rel=1e-3)


def test_sweep_is_watertight():
    t = np.linspace(0, np.pi, 60)
    path = np.stack([40 * np.cos(t), 40 * np.sin(t), 10 * t], axis=1)
    mesh = sweep_circle(path, 2.25)
    assert mesh.is_watertight and mesh.volume > 0
    assert hex_to_linear_rgba("#FFFFFF")[:3] == [1.0, 1.0, 1.0]


def _port(p, d):
    d = np.asarray(d, float) / np.linalg.norm(d)
    return Port("p", np.asarray(p, float), d, np.eye(4))


def test_router_respects_bend_radius():
    specs = [CableSpec("pos", _port([3.6, 0, 0], [0, 0, 1]), _port([100, 3.6, 0], [0, 0, 1])),
             CableSpec("neg", _port([-3.6, 0, 0], [0, 0, 1]), _port([100, -3.6, 0], [0, 0, 1]))]
    prob = RouteProblem(specs, tangent_length=20, outer_diameter=4.5, min_bend_radius=22.5, min_clearance=2.0, pair_clearance=2.0)
    routes, info = route_cables(prob)
    for r in routes:
        assert r.min_bend_radius_mm >= 22.5 * 0.999
        assert r.length_mm > 100


@pytest.mark.skipif(not (ROOT / "assets" / "xt60_male.glb").exists(), reason="run the Blender asset generator first")
def test_xt60_ports_pull_out_along_plus_z():
    c = Connector(id="a", model=ROOT / "assets" / "xt60_male.glb", rotation_deg=(0, 90, 0))
    ports = connector_ports(load_placed(c), c)
    # rotated 90deg about Y: local +Z -> world +X
    assert np.allclose(ports["pos"].direction, [1, 0, 0], atol=1e-6)
    assert np.linalg.norm(ports["pos"].position - ports["neg"].position) == pytest.approx(7.2, abs=1e-3)


OUT001 = ROOT / "examples" / "001" / "output"


@pytest.mark.skipif(not (OUT001 / "assembly.glb").exists(), reason="run build on examples/001 first")
def test_assembly_roundtrip_ports():
    """assembly.glb uses the same conventions as the assets: ports re-read from it match the report."""
    import json
    rep = json.loads((OUT001 / "report.json").read_text())
    c = Connector(id="asm", model=OUT001 / "assembly.glb", pos_port="xt60_b/port_pos", neg_port="xt60_b/port_neg")
    ports = connector_ports(load_placed(c), c)
    exp = rep["connectors"][1]["ports"]["pos"]
    assert np.allclose(ports["pos"].position, exp["position_mm"], atol=1e-2)
    assert np.allclose(ports["pos"].direction, exp["direction"], atol=1e-4)


def test_bundle_wires_follow_centreline():
    """Bundle mode: one routed centreline, wires hit their exact ports and keep the pin pitch."""
    from src.core.bundle import bundle_ends, route_bundle

    def port(p, d=(0, 0, 1)):
        return _port(p, d)

    a = {"pos": port([3.6, 0, 0]), "neg": port([-3.6, 0, 0])}
    # far end: pins out of the path plane (planar path, offset normal to the plane) -> 90deg twist
    b = {"pos": port([100, 3.6, 0]), "neg": port([100, -3.6, 0])}
    b = {k: _port(v.position, [-1, 0, 0]) for k, v in b.items()}
    ends = bundle_ends(a, b)
    assert np.allclose(ends.start.position, 0) and ends.pitch_mm == pytest.approx(7.2)
    make = lambda r: RouteProblem([CableSpec("bundle", ends.start, ends.end)], tangent_length=20, outer_diameter=11.7,
                                  min_bend_radius=r, min_clearance=2.0)
    def route_fn(r):
        (bundle,), info = route_cables(make(r))
        return bundle, info

    _, wires, _, info = route_bundle(ends, {k: (a[k], b[k]) for k in ("pos", "neg")}, route_fn, 26.1, 22.5)
    assert -180.0 <= info["twist_deg"] <= 180.0
    for w in wires:
        assert np.allclose(w.centerline[0], w.start.position) and np.allclose(w.centerline[-1], w.end.position)
    gap = np.linalg.norm(wires[0].centerline - wires[1].centerline, axis=1)
    assert np.allclose(gap, 7.2, atol=1e-6)          # constant pitch along the whole bundle
    assert min(w.min_bend_radius_mm for w in wires) >= 22.5


def test_waypoints_are_hit():
    """The chain router passes exactly through fixed points, honours fixed axes and the bend radius."""
    from src.core.waypoints import ChainProblem, ChainRouter, WaypointSpec, chain_route, waypoint_report

    start, end = _port([0, 0, 0], [0, 0, 1]), _port([150, 0, 0], [0, 0, 1])
    wps = [WaypointSpec("c1", np.array([20.0, 0, 70]), np.array([1.0, 0, 0]), 8.0),
           WaypointSpec("t2", np.array([110.0, 20, 60]))]
    prob = ChainProblem(start, end, wps, tangent_length=15, outer_diameter=6, min_bend_radius=20, min_clearance=1)
    res = ChainRouter(prob).solve()
    route = chain_route("bundle", prob, res)
    rep = waypoint_report(route, prob, res)
    assert all(w["position_error_mm"] < 0.05 for w in rep)
    assert rep[0]["direction_error_deg"] < 1.0
    assert route.min_bend_radius_mm >= 20 * 0.999
    assert np.allclose(route.centerline[0], start.position) and np.allclose(route.centerline[-1], end.position)


def test_waypoints_require_bundle():
    cfg = load_config(ROOT / "examples" / "001" / "recipe.yaml").model_dump()
    cfg["cable"]["waypoints"] = [{"id": "w", "position_mm": [0, 0, 50]}]
    with pytest.raises(ValidationError, match="bundle"):
        Config.model_validate(cfg)
    cfg["cable"]["bundle"]["enabled"] = True
    cfg["cable"]["waypoints"][0]["hold_length_mm"] = 5
    with pytest.raises(ValidationError, match="requires a direction"):
        Config.model_validate(cfg)


def test_turn_rotates_previous_heading():
    """turn: each waypoint heading = previous heading rotated 90 deg about a world axis."""
    from src.core.schema import Waypoint
    from src.core.waypoints import resolve_headings

    wps = [Waypoint(id="a", position_mm=(0, 0, 0), turn={"axis": "y", "deg": 90}),
           Waypoint(id="b", position_mm=(0, 0, 0), turn={"axis": "z", "deg": 90}),
           Waypoint(id="c", position_mm=(0, 0, 0), turn={"axis": "x", "deg": -90}),
           Waypoint(id="d", position_mm=(0, 0, 0), turn={"axis": "y", "deg": 90})]
    heads = resolve_headings(np.array([0.0, 0, 1]), wps)
    expected = [[1, 0, 0], [0, 1, 0], [0, 0, -1], [-1, 0, 0]]
    for (d, fixed, _), e in zip(heads, expected):
        assert fixed and np.allclose(d, e, atol=1e-9)


def test_turn_validation():
    cfg = load_config(ROOT / "examples" / "002" / "recipe.yaml").model_dump()
    turned = {"id": "t", "position_mm": (0, 0, 80), "turn": {"axis": "y", "deg": 90}}
    with_both = dict(turned, direction=(1, 0, 0))
    with pytest.raises(ValidationError, match="either direction or turn"):
        Config.model_validate({**cfg, "cable": {**cfg["cable"], "waypoints": [with_both]}})
    free = {"id": "free", "position_mm": (0, 0, 50)}
    with pytest.raises(ValidationError, match="previous heading"):
        Config.model_validate({**cfg, "cable": {**cfg["cable"], "waypoints": [free, turned]}})
    corner = {"id": "c", "kind": "corner", "position_mm": (0, 0, 80)}
    with pytest.raises(ValidationError, match="needs a turn"):
        Config.model_validate({**cfg, "cable": {**cfg["cable"], "waypoints": [corner]}})
    with pytest.raises(ValidationError, match="mixing"):
        Config.model_validate({**cfg, "cable": {**cfg["cable"], "waypoints": [dict(corner, turn={"axis": "y", "deg": 90}), dict(free, id="f2")]}})
    ok = load_config(ROOT / "examples" / "003" / "recipe.yaml")
    assert all(w.kind == "corner" and w.clamp_count() == 2 for w in ok.cable.waypoints)


def test_fillet_segment_is_straight_arc_straight():
    from src.core.waypoints import fillet_segment

    seg = fillet_segment(np.array([0.0, 0, 0]), np.array([1.0, 0, 0]), np.array([100.0, 60, 0]), np.array([0.0, 1, 0]), 30.0)
    assert seg is not None and seg.turn_deg == pytest.approx(90)
    assert seg.length == pytest.approx(70 + 30 + np.pi / 2 * 30, rel=1e-9)   # 70 straight + arc + 30 straight
    assert np.allclose(seg.points[0], [0, 0, 0]) and np.allclose(seg.points[-1], [100, 60, 0])
    assert np.allclose(seg.points[seg.kappa == 0][:, 1][seg.points[seg.kappa == 0][:, 0] < 70], 0)  # first run on y=0
    assert seg.kappa.max() == pytest.approx(1 / 30)
    # not enough room for the radius / not coplanar -> None (spline fallback)
    assert fillet_segment(np.zeros(3), np.array([1.0, 0, 0]), np.array([20.0, 20, 0]), np.array([0.0, 1, 0]), 30.0) is None
    assert fillet_segment(np.zeros(3), np.array([1.0, 0, 0]), np.array([100.0, 60, 10]), np.array([0.0, 1, 0]), 30.0) is None


def test_corner_route_is_manhattan():
    """kind: corner -> straight legs through the fixed points, fillet arcs only at the corners,
    two clamps on the legs around each corner, implicit join into the second connector."""
    from src.core.corners import CornerSpec, corner_report, corner_route

    start = _port([0, 0, 0], [0, 0, 1])
    end = _port([200, 100, 0], [1, 0, 0])            # pull-out +X -> arrives travelling -X
    corners = [CornerSpec("c1", np.array([0.0, 0, 120]), ("y", 90)),           # +Z -> +X
               CornerSpec("c2", np.array([300.0, 0, 120]), ("z", 90)),         # +X -> +Y
               CornerSpec("c3", np.array([300.0, 100, 120]), ("x", -90))]      # +Y -> -Z, then join -> -X
    route, infos = corner_route("bundle", start, end, corners, radius=26.0, tangent_length=30)
    rep = corner_report(route, infos, 26.0)
    assert [r["heading_change_deg"] for r in rep] == [90.0, 90.0, 90.0, 90.0]
    assert rep[-1]["kind"].startswith("corner (implicit")
    assert all(r["position_error_mm"] < 1e-6 and r["direction_error_deg"] < 1e-6 for r in rep)
    assert all(len(r["clamps"]) == 2 for r in rep)            # incl. the implicit join corner
    _, infos0 = corner_route("bundle", start, end, corners, radius=26.0, tangent_length=30, join_clamps=0)
    assert infos0[-1].clamp_centres == [] and len(infos0[0].clamp_centres) == 2
    # clamps sandwich the corner: one on the incoming leg, one on the outgoing leg
    c1 = rep[0]["clamps"]
    assert c1[0]["at_length_mm"] < rep[0]["at_length_mm"] < c1[1]["at_length_mm"]
    assert np.allclose(c1[0]["axis"], [0, 0, 1]) and np.allclose(c1[1]["axis"], [1, 0, 0])
    assert route.min_bend_radius_mm == pytest.approx(26.0, rel=1e-6)
    # legs are exact straight lines: total = sum of leg lengths minus the fillet savings
    legs = 120 + 300 + 100 + 120 + 100
    assert route.length_mm == pytest.approx(legs - 4 * (2 * 26.0 - np.pi / 2 * 26.0), rel=1e-4)
    # a first corner off the pull-out line is rejected
    with pytest.raises(ValueError, match="pull-out line"):
        corner_route("b", start, end, [CornerSpec("x", np.array([5.0, 0, 120]), ("y", 90))], 26.0, 30)

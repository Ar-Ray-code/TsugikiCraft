"""Heat-shrink sleeves (visual only) over the solder joints."""

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from src.core.geometry import Port
from src.core.heat_shrink import add_heat_shrink, sleeve_geometry
from src.core.mesh_builder import sweep_circle
from src.core.router import CableRoute
from src.core.schema import Config, HeatShrink, load_config
import trimesh

ROOT = Path(__file__).resolve().parent.parent


def _straight_route(name="pos", x=0.0, length=100.0, tangent=20.0) -> CableRoute:
    z = np.array([0.0, 0.0, 1.0])
    start = Port(f"port_{name}", np.array([x, 0.0, 0.0]), z, np.eye(4))
    end = Port(f"port_{name}", np.array([x, 0.0, length]), -z, np.eye(4))
    pts = np.array([x, 0.0, 0.0]) + np.linspace(0, length, 201)[:, None] * z
    return CableRoute(name, start, end, ctrl=pts[::50], tangent_length=tangent, centerline=pts,
                      arclen=np.linspace(0, length, 201), length_mm=length)


def test_sleeve_covers_cup_and_wire_at_both_ends():
    hs = HeatShrink(enabled=True, length_mm=10, over_connector_mm=2.5, cup_diameter_mm=2.8, wall_mm=0.3)
    route = _straight_route()
    for at_start, p, d in ((True, 0.0, 1.0), (False, 100.0, -1.0)):
        path, r, info = sleeve_geometry(route, at_start, hs, wire_od=2.6)
        assert path[0, 2] == pytest.approx(p - d * 2.5)          # starts on the solder cup, behind the port
        assert path[-1, 2] == pytest.approx(p + d * 7.5)         # ends 7.5 mm along the wire
        assert info["length_mm"] == pytest.approx(10.0)
        assert r.max() == pytest.approx(1.7, abs=1e-6)           # cup 2.8/2 + wall
        assert r[len(r) // 2:].max() == pytest.approx(1.6, abs=1e-6)  # wire 2.6/2 + wall
        assert info["on_straight_root"]
        mesh = sweep_circle(path, r, segments=24)
        assert mesh.is_watertight and mesh.volume > 0


def test_add_heat_shrink_pair_gap_and_overlap_warning():
    cfg = load_config(ROOT / "examples" / "004" / "recipe.yaml")
    routes = [_straight_route("pos", x=2.5), _straight_route("neg", x=-2.5)]
    scene = trimesh.Scene()
    info = add_heat_shrink(scene, cfg, routes)
    assert info is not None
    assert len(info["sleeves"]) == 4
    assert not info["warnings"]
    assert all(sl["pair_gap_mm"] == pytest.approx(1.6, abs=1e-3) for sl in info["sleeves"])
    assert "heat_shrink/xt30_a_pos" in scene.geometry
    assert "heat_shrink/xt30_b_neg" in scene.geometry

    # Tighter pitch causes sleeves to overlap and emits a warning
    tight_routes = [_straight_route("pos", x=1.5), _straight_route("neg", x=-1.5)]
    tight_info = add_heat_shrink(trimesh.Scene(), cfg, tight_routes)
    assert tight_info["sleeves"][0]["pair_gap_mm"] < 0
    assert any("overlap" in w for w in tight_info["warnings"])


def test_heat_shrink_validation():
    with pytest.raises(ValidationError):
        HeatShrink(length_mm=2.0, over_connector_mm=2.5)
    cfg = load_config(ROOT / "examples" / "004" / "recipe.yaml")
    assert cfg.cable.heat_shrink.enabled
    data = cfg.model_dump(mode="json")
    data["cable"]["heat_shrink"]["connectors"] = ["nope"]
    with pytest.raises(ValidationError):
        Config.model_validate(data)

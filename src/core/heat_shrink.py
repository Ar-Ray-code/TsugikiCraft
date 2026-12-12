"""Heat-shrink sleeves over the solder joints (visual only).

Each sleeve covers `over_connector_mm` of the solder cup behind the port and the first
`length_mm - over_connector_mm` of the wire, following the routed centreline. The sleeves are added
after routing and verification: they are never part of the optimiser or the FCL checks. The report
lists their geometry and the gap between the + and - sleeves on each connector.
"""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .mesh_builder import color_mesh, sweep_circle
from .router import CableRoute
from .schema import Config

TRANSITION_MM = 1.5   # length over which the sleeve necks down from the cup onto the wire
EDGE_MM = 0.3         # small rounded edge at both sleeve ends


def _resample(points: np.ndarray, s: np.ndarray, at: np.ndarray) -> np.ndarray:
    return np.stack([np.interp(at, s, points[:, k]) for k in range(3)], axis=1)


def _wire_end(route: CableRoute, at_start: bool) -> tuple[np.ndarray, np.ndarray]:
    """Centreline and arc length measured from the given connector end."""
    pts, s = route.centerline, route.arclen
    if at_start:
        return pts, s - s[0]
    return pts[::-1], (s[-1] - s)[::-1]


def sleeve_geometry(route: CableRoute, at_start: bool, hs, wire_od: float) -> tuple[np.ndarray, np.ndarray, dict]:
    """Polyline + per-point radius of one sleeve (world mm)."""
    port = route.start if at_start else route.end
    p, d = port.position, port.direction
    over, total = hs.over_connector_mm, hs.length_mm
    wire_len = total - over
    pts, s = _wire_end(route, at_start)
    wire_len_eff = min(wire_len, float(s[-1]) * 0.45)          # never sleeve more than ~half the cable
    n_back = max(2, int(np.ceil(over / 0.25)) + 1) if over > 0 else 0
    back = [p - d * x for x in np.linspace(over, 0.0, n_back, endpoint=False)] if n_back else []
    at = np.linspace(0.0, wire_len_eff, max(8, int(np.ceil(wire_len_eff / 0.25)) + 1))
    front = _resample(pts, s, at)
    path = np.vstack([*back, front]) if back else front
    x = np.concatenate([np.linspace(0.0, over, n_back, endpoint=False), over + at]) if n_back else at

    r_cup = (hs.cup_diameter_mm or wire_od) / 2 + hs.wall_mm
    r_wire = wire_od / 2 + hs.wall_mm
    t = np.clip((x - over) / TRANSITION_MM, 0.0, 1.0)
    t = t * t * (3 - 2 * t)                                      # smoothstep neck-down
    r = r_cup + (r_wire - r_cup) * t
    length = x[-1]
    edge = np.minimum(np.clip(x / EDGE_MM, 0, 1), np.clip((length - x) / EDGE_MM, 0, 1))
    r = r - hs.wall_mm * 0.5 * (1 - np.sqrt(1 - (1 - edge) ** 2)) if hs.wall_mm > 0 else r
    straight_ok = wire_len_eff <= route.tangent_length + 1e-6
    info = {
        "length_mm": round(float(length), 3),
        "over_connector_mm": round(float(over), 3),
        "over_wire_mm": round(float(wire_len_eff), 3),
        "outer_diameter_cup_mm": round(2 * r_cup, 3),
        "outer_diameter_wire_mm": round(2 * r_wire, 3),
        "on_straight_root": bool(straight_ok),
    }
    return path, r, info


def add_heat_shrink(scene: trimesh.Scene, cfg: Config, routes: list[CableRoute]) -> dict | None:
    """Add sleeves `heat_shrink/<connector>_<polarity>` to the scene and return the report section."""
    hs = cfg.cable.heat_shrink
    if not hs.enabled:
        return None
    wanted = set(hs.connectors or [c.id for c in cfg.connectors])
    sleeves, warnings = [], []
    for ci, conn in enumerate(cfg.connectors):
        if conn.id not in wanted:
            continue
        geo = {}
        for route in routes:
            path, radius, info = sleeve_geometry(route, ci == 0, hs, cfg.cable.outer_diameter_mm)
            name = f"heat_shrink/{conn.id}_{route.name}"
            mesh = color_mesh(sweep_circle(path, radius, segments=40), getattr(hs.colors, route.name),
                              name.replace("/", "_"), roughness=0.4)
            scene.add_geometry(mesh, node_name=name, geom_name=name)
            geo[route.name] = (path, radius)
            sleeves.append({"name": name, "connector": conn.id, "polarity": route.name,
                            "color": getattr(hs.colors, route.name), **info})
            if not info["on_straight_root"]:
                warnings.append(f"{name}: sleeve runs {info['over_wire_mm']} mm along the wire, beyond the "
                                f"{route.tangent_length} mm straight root (it follows the bend)")
        if "pos" in geo and "neg" in geo:
            (pa, ra), (pb, rb) = geo["pos"], geo["neg"]
            dist, idx = cKDTree(pb).query(pa)
            gap = float(np.min(dist - ra - rb[idx]))
            for sl in sleeves[-2:]:
                sl["pair_gap_mm"] = round(gap, 3)
            if gap < 0:
                warnings.append(f"heat_shrink on {conn.id}: + and - sleeves overlap by {-gap:.2f} mm")
    return {"enabled": True, "spec": hs.model_dump(mode="json"), "sleeves": sleeves, "warnings": warnings}

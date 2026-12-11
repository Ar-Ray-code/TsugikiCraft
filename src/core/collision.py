"""Interference and clearance verification with FCL (trimesh.collision / python-fcl).

Rules
  * Interference (cable vs cable, cable vs connector/obstacle) is checked on the full cable,
    except `root_allowance_mm` at each port where the cable is soldered into the connector.
  * Clearance (`min_clearance_mm`, or the pair clearance between the + / - wires) is required outside the straight root sections
    (`tangent_length_mm`), where the conductors are necessarily close to their own connector
    and to the neighbouring wire (pin pitch).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh
from trimesh.collision import CollisionManager

from .mesh_builder import sweep_circle
from .router import CableRoute


@dataclass
class PairResult:
    a: str
    b: str
    collision: bool
    min_distance_mm: float             # over the checked region (0 when colliding)
    clearance_distance_mm: float       # outside the root sections
    required_clearance_mm: float
    clearance_ok: bool
    contact_points: list[list[float]]

    def as_dict(self) -> dict:
        return {
            "a": self.a,
            "b": self.b,
            "interference": bool(self.collision),
            "min_distance_mm": round(float(self.min_distance_mm), 3),
            "clearance_distance_mm": round(float(self.clearance_distance_mm), 3),
            "required_clearance_mm": round(self.required_clearance_mm, 3),
            "clearance_ok": bool(self.clearance_ok),
            "contact_points_mm": self.contact_points[:10],
        }


def sub_tube(route: CableRoute, radius: float, start_mm: float, end_trim_mm: float) -> trimesh.Trimesh | None:
    """Tube for the centreline portion between arc length start_mm and (L - end_trim_mm)."""
    s = route.arclen
    total = s[-1]
    lo, hi = start_mm, total - end_trim_mm
    if hi - lo < 1e-3:
        return None
    keep = (s > lo) & (s < hi)
    pts = np.vstack([np.interp(lo, s, route.centerline.T[i]) for i in range(3)]).T
    end = np.vstack([np.interp(hi, s, route.centerline.T[i]) for i in range(3)]).T
    path = np.vstack([pts, route.centerline[keep], end])
    return sweep_circle(path, radius, segments=20)


def _distance(m1: trimesh.Trimesh, m2: trimesh.Trimesh) -> tuple[bool, float, list]:
    cm = CollisionManager()
    cm.add_object("a", m1)
    hit, contacts = cm.in_collision_single(m2, return_data=True)
    pts = [np.round(c.point, 3).tolist() for c in contacts] if hit else []
    dist = 0.0 if hit else float(cm.min_distance_single(m2))
    return bool(hit), dist, pts


def check_pair(a_name: str, a_full, a_mid, b_name: str, b_full, b_mid, required: float) -> PairResult:
    hit, dist, pts = _distance(a_full, b_full)
    if a_mid is None or b_mid is None:
        cdist = dist
    else:
        _, cdist, _ = _distance(a_mid, b_mid)
    return PairResult(a_name, b_name, hit, dist, cdist, required, (not hit) and cdist + 1e-6 >= required, pts)


def verify(
    routes: list[CableRoute],
    bodies: dict[str, trimesh.Trimesh],
    outer_diameter: float,
    min_clearance: float,
    root_allowance: float,
    pair_clearance: float | None = None,
) -> list[PairResult]:
    pair_req = min_clearance if pair_clearance is None else pair_clearance
    r = outer_diameter / 2
    full, mid = {}, {}
    for route in routes:
        full[route.name] = sub_tube(route, r, root_allowance, root_allowance)
        mid[route.name] = sub_tube(route, r, route.tangent_length, route.tangent_length)
    results: list[PairResult] = []
    names = [rt.name for rt in routes]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            results.append(check_pair(f"cable_{a}", full[a], mid[a], f"cable_{b}", full[b], mid[b], pair_req))
    for name in names:
        for body_id, body in bodies.items():
            # for connector bodies the clearance region is the mid section, interference the full cable
            hit, dist, pts = _distance(full[name], body)
            cdist = dist if mid[name] is None else _distance(mid[name], body)[1]
            results.append(PairResult(f"cable_{name}", body_id, hit, dist, cdist, min_clearance,
                                      (not hit) and cdist + 1e-6 >= min_clearance, pts))
    return results

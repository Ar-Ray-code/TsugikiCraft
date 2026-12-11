"""Bundle mode: route the +/- pair as ONE abstract cable and derive the individual wires from it.

* The bundle "port" at each connector is the midpoint of the two wire ports, pointing along the
  mean pull-out direction.
* A single centreline is routed with the bundle envelope diameter and bend-radius limit.
* Each wire follows the centreline at its pin offset, expressed in rotation-minimising frames.
  The offset angle needed at the far connector differs from the near one by a twist angle. That
  twist is spread linearly over the free (spline) section, so the straight roots stay straight.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import Port
from .mesh_builder import rotation_minimizing_frames
from .router import CableRoute


@dataclass
class BundleEnds:
    start: Port
    end: Port
    offset_start: np.ndarray     # pos-port minus midpoint (mm), start connector
    offset_end: np.ndarray       # pos-port minus midpoint (mm), end connector
    pitch_mm: float              # max centre distance of the two wires at either end


def _mid_port(name: str, a: Port, b: Port) -> Port:
    pos = (a.position + b.position) / 2
    d = a.direction + b.direction
    d = d / np.linalg.norm(d)
    f = a.frame.copy()
    f[:3, 3] = pos
    return Port(name=name, position=pos, direction=d, frame=f)


def bundle_ends(ports_a: dict[str, Port], ports_b: dict[str, Port]) -> BundleEnds:
    pa, na = ports_a["pos"], ports_a["neg"]
    pb, nb = ports_b["pos"], ports_b["neg"]
    sa = _mid_port("bundle_start", pa, na)
    sb = _mid_port("bundle_end", pb, nb)
    pitch = max(np.linalg.norm(pa.position - na.position), np.linalg.norm(pb.position - nb.position))
    return BundleEnds(sa, sb, pa.position - sa.position, pb.position - sb.position, float(pitch))


def _angle_in_frame(v: np.ndarray, n: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    x, y = float(v @ n), float(v @ b)
    return float(np.arctan2(y, x)), float(np.hypot(x, y))


def _discrete_curvature(pts: np.ndarray) -> np.ndarray:
    """Curvature of the circle through each consecutive point triple (1/mm)."""
    a = pts[1:-1] - pts[:-2]
    b = pts[2:] - pts[1:-1]
    c = pts[2:] - pts[:-2]
    cross = np.linalg.norm(np.cross(a, b), axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) * np.linalg.norm(c, axis=1)
    k = 2 * cross / np.maximum(den, 1e-12)
    return np.concatenate([[k[0]], k, [k[-1]]])


def polyline_route(name: str, start: Port, end: Port, pts: np.ndarray, tangent_length: float,
                   free_mask: np.ndarray) -> CableRoute:
    """CableRoute from an explicit dense polyline (used for wires derived from a bundle)."""
    r = CableRoute(name=name, start=start, end=end, ctrl=np.zeros((0, 3)), tangent_length=tangent_length)
    r.centerline = pts
    r.root_mask = ~free_mask
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    r.arclen = np.concatenate([[0.0], np.cumsum(seg)])
    r.length_mm = float(r.arclen[-1])
    free_idx = np.flatnonzero(free_mask)
    r.spline_length_mm = float(r.arclen[free_idx[-1]] - r.arclen[free_idx[0]])
    k = _discrete_curvature(pts)
    k[~free_mask] = 0.0  # roots are straight by construction
    r.curvature_samples = k[free_mask]
    i = int(np.argmax(k))
    r.min_bend_radius_mm = float(1.0 / k[i]) if k[i] > 1e-12 else float("inf")
    r.min_bend_radius_at_mm = float(r.arclen[i])
    return r


def derive_wires(bundle: CableRoute, ends: BundleEnds, wire_ports: dict[str, tuple[Port, Port]]) -> tuple[list[CableRoute], dict]:
    """Place the + and - wires around the routed bundle centreline."""
    c = bundle.centerline
    free = ~bundle.root_mask
    _, nrm, bnm = rotation_minimizing_frames(c)
    th0, h0 = _angle_in_frame(ends.offset_start, nrm[0], bnm[0])
    th1, h1 = _angle_in_frame(ends.offset_end, nrm[-1], bnm[-1])
    twist = (th1 - th0 + np.pi) % (2 * np.pi) - np.pi   # shortest twist
    s = bundle.arclen
    i0, i1 = np.flatnonzero(free)[[0, -1]]
    # twist profile: only on straight free sections (no twisting inside bends) when the route has
    # straight legs (corner routing); otherwise uniformly over the free section
    seg = np.diff(s)
    straight = (_discrete_curvature(c) < 1e-6) & free
    w = (straight[:-1] & straight[1:]) * seg
    if w.sum() < 0.1 * (s[i1] - s[i0]):
        w = (free[:-1] & free[1:]) * seg
    cum = np.concatenate([[0.0], np.cumsum(w)])
    t = np.clip(cum / max(cum[-1], 1e-9), 0.0, 1.0)                   # 0 on the start root, 1 on the end root
    theta = th0 + twist * t
    half = h0 + (h1 - h0) * t
    offset = half[:, None] * (np.cos(theta)[:, None] * nrm + np.sin(theta)[:, None] * bnm)
    wires = []
    for name, sign in (("pos", 1.0), ("neg", -1.0)):
        pts = c + sign * offset
        start, end = wire_ports[name]
        pts[0], pts[-1] = start.position, end.position   # exact port positions
        wires.append(polyline_route(name, start, end, pts, bundle.tangent_length, free))
    info = {"twist_deg": round(float(np.degrees(twist)), 2), "pitch_mm": round(ends.pitch_mm, 3)}
    return wires, info


def route_bundle(ends: BundleEnds, wire_ports: dict[str, tuple[Port, Port]], route_fn, bundle_rmin: float,
                 wire_rmin: float, optimize_path: bool = True, max_iter: int = 5):
    """Route the bundle with `route_fn(rmin) -> (CableRoute, info)`, derive the wires, and if the
    twist makes a wire bend tighter than `wire_rmin`, re-route with a stricter bundle bend radius."""
    rmin = bundle_rmin
    log = []
    best = None
    for it in range(max_iter):
        try:
            bundle, info = route_fn(rmin)
        except ValueError as exc:            # e.g. fixed corner layout has no room for a larger radius
            if best is None:
                raise
            log.append(f"bundle pass {it + 1}: bundle R>={rmin:.2f} not routable ({exc}); keeping previous pass")
            bundle, info, wires, winfo, rmin = best
            break
        wires, winfo = derive_wires(bundle, ends, wire_ports)
        best = (bundle, info, wires, winfo, rmin)
        worst = min(w.min_bend_radius_mm for w in wires)
        log.append(f"bundle pass {it + 1}: bundle R>={rmin:.2f} -> wire min R {worst:.2f} mm")
        if worst + 1e-6 >= wire_rmin or not optimize_path:
            break
        rmin *= min(1.6, max(1.05, wire_rmin / max(worst, 1e-6) * 1.03))
    info["log"] = info.get("log", []) + log
    winfo["routing_bend_radius_mm"] = round(rmin, 3)
    return bundle, wires, info, winfo

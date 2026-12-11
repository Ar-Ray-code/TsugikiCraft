"""Corner routing (panel / duct style): every fixed point is a CORNER of a straight-line route.

    port A ==straight==> C1 ==straight==> C2 ... Cn ==straight==> (J) ==straight==> port B

* Consecutive vertices are joined by straight legs; the cable changes direction only at the fixed
  points, where the corner is rounded with a circular arc of the bend-radius limit (fillet).
* Two clamps per fixed point sit on the incoming and outgoing legs, just outside the arc, so the
  fixed point is held between them. The implicit join corner gets clamps too (join_clamps).
* The first corner must lie on the pull-out line of the first connector. The heading after the last
  corner comes from its `turn`, and that line is joined to the pull-out line of the second connector
  with one more (implicit) corner J, unless it already meets that connector straight.
* Nothing is optimised: the geometry is fully determined by the fixed points and the radius.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import Port
from .router import CableRoute
from .waypoints import rotate_heading


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("zero-length leg")
    return v / n


@dataclass
class CornerSpec:
    id: str
    position: np.ndarray
    turn: tuple[str, float] | None = None       # (axis, deg) applied to the incoming heading
    clamps: int = 2
    clamp_width: float = 5.0
    clamp_offset: float = 3.0                   # gap between arc end and clamp edge


@dataclass
class CornerInfo:
    id: str
    vertex: np.ndarray
    heading_in: np.ndarray
    heading_out: np.ndarray
    turn_deg: float
    tangent_len: float
    implicit: bool = False
    turn_label: str | None = None
    arc_mid_s: float = 0.0
    clamp_centres: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)   # (centre, axis)


def _line_intersection(p0, d0, p1, d1):
    """Intersection p0 + s d0 = p1 + u d1 (coplanar lines). Returns (s, u) or None."""
    a = np.stack([d0, -d1], axis=1)
    (s, u), *_ = np.linalg.lstsq(a, p1 - p0, rcond=None)
    if np.linalg.norm(p0 + s * d0 - (p1 + u * d1)) > 1e-6:
        return None
    return float(s), float(u)


def corner_route(name: str, start: Port, end: Port, corners: list[CornerSpec], radius: float,
                 tangent_length: float, step_mm: float = 1.0,
                 join_clamps: int | None = None) -> tuple[CableRoute, list[CornerInfo]]:
    """join_clamps: clamps at the implicit join corner (None = same count as the last corner)."""
    if not corners:
        raise ValueError("corner routing needs at least one corner")
    p_start, p_end = start.position, end.position
    h0 = _unit(start.direction)

    # ---- vertices and headings
    c1 = corners[0].position
    v = c1 - p_start
    if np.linalg.norm(np.cross(v, h0)) > 1e-6 * max(1.0, np.linalg.norm(v)) or v @ h0 <= 0:
        raise ValueError(f"corner {corners[0].id} {np.round(c1, 3).tolist()} must lie on the pull-out line of the first "
                         f"connector: {np.round(p_start, 3).tolist()} + s*{np.round(h0, 4).tolist()} (s > 0)")
    verts = [p_start] + [c.position for c in corners]
    infos: list[CornerInfo] = []
    heading = h0
    for k, c in enumerate(corners):
        h_in = _unit(verts[k + 1] - verts[k])
        if k + 1 < len(corners):
            h_out = _unit(corners[k + 1].position - c.position)
            if c.turn is not None:
                want = rotate_heading(h_in, *c.turn)
                if np.degrees(np.arccos(np.clip(want @ h_out, -1, 1))) > 0.5:
                    raise ValueError(f"corner {c.id}: turn {c.turn[0]}{c.turn[1]:+g} gives heading {np.round(want, 4).tolist()} "
                                     f"but the next corner is in direction {np.round(h_out, 4).tolist()}")
        else:
            if c.turn is None:
                raise ValueError(f"last corner {c.id} needs a turn (it defines the heading towards the second connector)")
            h_out = rotate_heading(h_in, *c.turn)
        label = None if c.turn is None else f"{c.turn[0]}{c.turn[1]:+g}"
        infos.append(CornerInfo(c.id, c.position.copy(), h_in, h_out, 0.0, 0.0, turn_label=label))
        heading = h_out

    # ---- join the last heading line with the second connector's pull-out line
    d_end = _unit(end.direction)
    last = corners[-1].position
    if np.linalg.norm(np.cross(p_end - last, heading)) < 1e-6 * max(1.0, np.linalg.norm(p_end - last)) \
            and (p_end - last) @ heading > 0 and heading @ -d_end > 1 - 1e-9:
        pass                                            # already straight into the connector
    else:
        hit = _line_intersection(last, heading, p_end, d_end)
        if hit is None or hit[0] <= 0 or hit[1] <= 0:
            raise ValueError(f"the line from corner {corners[-1].id} along {np.round(heading, 4).tolist()} does not meet the "
                             f"pull-out line of the second connector ahead of both; move the last corner or change its turn")
        j = last + hit[0] * heading
        infos.append(CornerInfo("join", j, heading, -d_end, 0.0, 0.0, implicit=True))
        verts.append(j)
    # clamp settings per corner (the implicit join inherits width / offset from the last corner)
    last_spec = corners[-1]
    specs = list(corners) + [CornerSpec("join", infos[-1].vertex, None,
                                        last_spec.clamps if join_clamps is None else join_clamps,
                                        last_spec.clamp_width, last_spec.clamp_offset)] * (len(infos) - len(corners))
    verts.append(p_end)
    verts = np.asarray(verts)

    # ---- fillet sizes and leg feasibility
    for i, ci in enumerate(infos):
        theta = float(np.arccos(np.clip(ci.heading_in @ ci.heading_out, -1, 1)))
        if theta > np.radians(179):
            raise ValueError(f"corner {ci.id}: U-turn ({np.degrees(theta):.1f} deg) cannot be filleted")
        ci.turn_deg = float(np.degrees(theta))
        ci.tangent_len = radius * np.tan(theta / 2)
    t_at = [0.0] + [ci.tangent_len for ci in infos] + [0.0]
    names = ["port A"] + [ci.id for ci in infos] + ["port B"]
    for e in range(len(verts) - 1):
        length = float(np.linalg.norm(verts[e + 1] - verts[e]))
        need = t_at[e] + t_at[e + 1] + (tangent_length if e == 0 else 0) + (tangent_length if e == len(verts) - 2 else 0)
        for side, idx in ((1, e), (-1, e + 1)):       # room for clamps outside the arcs
            if 1 <= idx <= len(infos):
                cs = specs[idx - 1]
                if cs.clamps:
                    need += cs.clamp_offset + cs.clamp_width
        if length + 1e-9 < need:
            raise ValueError(f"leg {names[e]} -> {names[e + 1]} is {length:.1f} mm but needs >= {need:.1f} mm "
                             f"(fillet R={radius:.1f}, straight roots, clamps)")

    # ---- dense polyline
    pts, kap, seg_kind = [verts[0][None, :]], [np.zeros(1)], []
    cursor = verts[0]
    arc_mid_points = []
    for i, ci in enumerate(infos):
        a, b, vtx = ci.heading_in, ci.heading_out, ci.vertex
        pa, pb = vtx - ci.tangent_len * a, vtx + ci.tangent_len * b
        n = max(1, int(np.ceil(np.linalg.norm(pa - cursor) / step_mm)))
        s = np.linspace(0, 1, n + 1)[1:, None]
        pts.append(cursor + (pa - cursor) * s)
        kap.append(np.zeros(n))
        theta = np.radians(ci.turn_deg)
        if theta > 1e-9:
            n_in = _unit(b - (a @ b) * a)
            centre = pa + radius * n_in
            phi = np.linspace(0, theta, max(8, int(np.ceil(radius * theta / step_mm)) + 1))[1:]
            arc = centre - radius * np.cos(phi)[:, None] * n_in + radius * np.sin(phi)[:, None] * a
            pts.append(arc)
            kap.append(np.full(len(arc), 1.0 / radius))
            arc_mid_points.append(centre - radius * np.cos(theta / 2) * n_in + radius * np.sin(theta / 2) * a)
        else:
            arc_mid_points.append(vtx)
        cursor = pb
    n = max(1, int(np.ceil(np.linalg.norm(verts[-1] - cursor) / step_mm)))
    pts.append(cursor + (verts[-1] - cursor) * np.linspace(0, 1, n + 1)[1:, None])
    kap.append(np.zeros(n))
    centre_line = np.vstack(pts)
    kappa = np.concatenate(kap)

    seg = np.linalg.norm(np.diff(centre_line, axis=0), axis=1)
    arclen = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(arclen[-1])
    root = (arclen <= tangent_length + 1e-9) | (arclen >= total - tangent_length - 1e-9)

    r = CableRoute(name=name, start=start, end=end, ctrl=verts.copy(), tangent_length=tangent_length)
    r.centerline, r.root_mask, r.arclen = centre_line, root, arclen
    r.length_mm = total
    r.spline_length_mm = total - 2 * tangent_length
    r.curvature_samples = kappa[~root]
    i = int(np.argmax(kappa))
    r.min_bend_radius_mm = float(1.0 / kappa[i]) if kappa[i] > 0 else float("inf")
    r.min_bend_radius_at_mm = float(arclen[i])

    # ---- arc positions and clamp centres
    for ci, mid, cs in zip(infos, arc_mid_points, specs):
        ci.arc_mid_s = float(arclen[int(np.argmin(np.linalg.norm(centre_line - mid, axis=1)))])
        if not cs.clamps:
            continue
        off = ci.tangent_len + cs.clamp_offset + cs.clamp_width / 2
        legs = [(ci.vertex - off * ci.heading_in, ci.heading_in), (ci.vertex + off * ci.heading_out, ci.heading_out)]
        ci.clamp_centres = legs if cs.clamps == 2 else legs[1:]
    return r, infos


def _dist_to_polyline(pts: np.ndarray, q: np.ndarray) -> tuple[float, int]:
    a, b = pts[:-1], pts[1:]
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", q - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-18), 0, 1)
    d = np.linalg.norm(a + t[:, None] * ab - q, axis=1)
    i = int(np.argmin(d))
    return float(d[i]), i


def corner_report(route: CableRoute, infos: list[CornerInfo], radius: float) -> list[dict]:
    c = route.centerline
    tang = np.gradient(c, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    out = []
    for ci in infos:
        clamps, pos_err, ang_err = [], 0.0, 0.0
        for centre, axis in ci.clamp_centres:
            dist, i = _dist_to_polyline(c, centre)
            pos_err = max(pos_err, dist)
            ang_err = max(ang_err, float(np.degrees(np.arccos(min(1.0, abs(float(tang[i] @ axis)))))))
            clamps.append({"centre_mm": np.round(centre, 3).tolist(), "axis": np.round(axis, 4).tolist(),
                           "at_length_mm": round(float(route.arclen[i]), 2)})
        theta = np.radians(ci.turn_deg)
        out.append({
            "id": ci.id,
            "kind": "corner (implicit join)" if ci.implicit else "corner",
            "position_mm": np.round(ci.vertex, 3).tolist(),
            "position_error_mm": round(pos_err, 4),        # cable vs clamp centres on both legs
            "direction_error_deg": round(ang_err, 3),      # cable vs leg axis at the clamps
            "direction_fixed": True,
            "turn": ci.turn_label,
            "direction": np.round(ci.heading_out, 5).tolist(),
            "heading_in": np.round(ci.heading_in, 5).tolist(),
            "heading_change_deg": round(ci.turn_deg, 2),
            "at_length_mm": round(ci.arc_mid_s, 2),
            "fillet_radius_mm": round(radius, 3),
            "fillet_tangent_mm": round(ci.tangent_len, 3),
            "corner_cut_mm": round(float(radius * (1 / np.cos(theta / 2) - 1)), 3) if theta > 1e-9 else 0.0,
            "clamps": clamps,
        })
    return out

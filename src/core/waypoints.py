"""Waypoint routing: force the cable through fixed points (clamps, cable ties, panel ducts).

The centreline becomes a chain

    port --straight--> A ~~seg~~ W1 ~~seg~~ W2 ... ~~seg~~ B <--straight-- port

* Each waypoint fixes a **position**.
* Optionally a waypoint also fixes an **axis** (`direction`); the travel sign is chosen automatically.
  With `hold_length_mm` > 0 the cable is held straight over that length, centred on the point,
  like a clamp of that width.
* Waypoints without a direction get a free tangent that the optimiser chooses.
* Every segment is a cubic Bezier (stage 1: handle lengths) refined to a 6-point clamped B-spline
  (stage 2: interior control points), tangent-continuous at every waypoint.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import optimize
from scipy.spatial import cKDTree

from .geometry import Port
from .router import (CHECK_SAMPLES, CableRoute, arc_length, bezier_to_6pt, curvature, make_spline)

SEG_SAMPLES = 48


@dataclass
class WaypointSpec:
    id: str
    position: np.ndarray
    direction: np.ndarray | None = None     # axis (unit) or None = free
    hold_length: float = 0.0
    fixed_sign: bool = False                # True: direction is the travel direction (no auto flip)
    turn: str | None = None                 # e.g. "y+90" (for the report)


def rotate_heading(heading: np.ndarray, axis: str, deg: float) -> np.ndarray:
    """Rotate a heading about a world axis (right-handed)."""
    from scipy.spatial.transform import Rotation
    v = Rotation.from_euler(axis, deg, degrees=True).apply(heading)
    v[np.abs(v) < 1e-12] = 0.0
    return v / np.linalg.norm(v)


def resolve_headings(start_dir: np.ndarray, waypoints) -> list[tuple[np.ndarray | None, bool, str | None]]:
    """Per recipe waypoint: (direction, fixed_sign, turn label). `turn` rotates the previous heading."""
    out = []
    heading = np.asarray(start_dir, float)
    for w in waypoints:
        if w.turn is not None:
            d = rotate_heading(heading, w.turn.axis, w.turn.deg)
            out.append((d, True, f"{w.turn.axis}{w.turn.deg:+g}"))
            heading = d
        elif w.direction is not None:
            d = np.asarray(w.direction, float)
            out.append((d / np.linalg.norm(d), False, None))
            heading = d / np.linalg.norm(d)
        else:
            out.append((None, False, None))
    return out


@dataclass
class ChainProblem:
    start: Port                 # pull-out at the first connector
    end: Port                   # pull-out at the second connector
    waypoints: list[WaypointSpec]
    tangent_length: float
    outer_diameter: float
    min_bend_radius: float
    min_clearance: float
    obstacle_points: np.ndarray | None = None
    corner_style: str = "spline"          # "spline" | "fillet"
    corner_radius: float | None = None    # fillet radius (default: min_bend_radius * 1.02)


@dataclass
class _Node:
    point: np.ndarray
    tangent: np.ndarray | None          # travel direction; None -> free variable
    wp: int | None = None               # waypoint index
    hold_to_next: bool = False          # straight hold segment to the next node


@dataclass
class FixedSegment:
    """Exact straight -> arc -> straight segment (fillet corner)."""
    points: np.ndarray        # dense polyline including both end nodes
    kappa: np.ndarray         # curvature per point
    length: float
    radius: float
    turn_deg: float


@dataclass
class ChainResult:
    ctrls: list[np.ndarray]                       # spline segments, in order
    nodes: list[_Node]
    info: dict = field(default_factory=dict)
    fixed: dict[int, FixedSegment] = field(default_factory=dict)   # node index -> fillet segment


def fillet_segment(p0: np.ndarray, t0: np.ndarray, p1: np.ndarray, t1: np.ndarray, radius: float,
                   step_mm: float = 1.0) -> FixedSegment | None:
    """Straight / circular arc / straight from (p0 heading t0) to (p1 heading t1).

    Requires the two heading lines to be coplanar and to meet ahead of p0 and behind p1 with room
    for the arc (tangent length R*tan(theta/2) on both sides). Returns None otherwise."""
    t0, t1 = _unit(t0), _unit(t1)
    d = p1 - p0
    cos_t = float(np.clip(t0 @ t1, -1.0, 1.0))
    theta = float(np.arccos(cos_t))
    if theta < 1e-6:                                   # parallel: must be a straight line
        if np.linalg.norm(np.cross(d, t0)) > 1e-6 or d @ t0 <= 0:
            return None
        n = max(2, int(np.ceil(np.linalg.norm(d) / step_mm)) + 1)
        pts = p0 + np.linspace(0, 1, n)[:, None] * d
        return FixedSegment(pts, np.zeros(n), float(np.linalg.norm(d)), float("inf"), 0.0)
    if theta > np.pi - 1e-3:                           # U-turn: no single corner
        return None
    a = np.stack([t0, t1], axis=1)
    (s, u), *_ = np.linalg.lstsq(a, d, rcond=None)
    corner = p0 + s * t0
    if np.linalg.norm(corner - (p1 - u * t1)) > 1e-6:  # not coplanar / lines do not meet
        return None
    tan_len = radius * np.tan(theta / 2)
    if s < tan_len - 1e-9 or u < tan_len - 1e-9:
        return None
    pa, pb = corner - tan_len * t0, corner + tan_len * t1
    n_in = _unit(t1 - cos_t * t0)
    centre = pa + radius * n_in
    phi = np.linspace(0, theta, max(8, int(np.ceil(radius * theta / step_mm)) + 1))
    arc = centre - radius * np.cos(phi)[:, None] * n_in + radius * np.sin(phi)[:, None] * t0
    l0, l1 = float(np.linalg.norm(pa - p0)), float(np.linalg.norm(p1 - pb))
    n0 = max(1, int(np.ceil(l0 / step_mm)))
    n1 = max(1, int(np.ceil(l1 / step_mm)))
    s0 = p0 + np.linspace(0, 1, n0, endpoint=False)[:, None] * (pa - p0)
    s1 = pb + np.linspace(0, 1, n1 + 1)[1:, None] * (p1 - pb)
    pts = np.vstack([s0, arc, s1])
    kap = np.concatenate([np.zeros(n0), np.full(len(arc), 1.0 / radius), np.zeros(n1)])
    if l0 < 1e-9:
        pts, kap = pts[1:], kap[1:]
        pts[0] = p0
    return FixedSegment(pts, kap, l0 + radius * theta + l1, radius, float(np.degrees(theta)))


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(np.linalg.norm(v), 1e-12)


class ChainRouter:
    def __init__(self, p: ChainProblem):
        self.p = p
        self.kmax = 1.0 / p.min_bend_radius
        self.tree = cKDTree(p.obstacle_points) if p.obstacle_points is not None and len(p.obstacle_points) else None
        self.u = np.linspace(0, 1, SEG_SAMPLES)
        self.log: list[str] = []
        self.nodes = self._build_nodes()
        # segments = consecutive node pairs that are not straight holds; fillet corners are fixed
        self.fixed: dict[int, FixedSegment] = {}
        if p.corner_style == "fillet":
            r = p.corner_radius or p.min_bend_radius * 1.02
            for i in range(len(self.nodes) - 1):
                n0, n1 = self.nodes[i], self.nodes[i + 1]
                if n0.hold_to_next or n0.tangent is None or n1.tangent is None:
                    continue
                seg = fillet_segment(n0.point, n0.tangent, n1.point, n1.tangent, r)
                if seg is not None:
                    self.fixed[i] = seg
        self.segs = [i for i in range(len(self.nodes) - 1) if not self.nodes[i].hold_to_next and i not in self.fixed]
        self.free_nodes = [i for i, n in enumerate(self.nodes) if n.tangent is None]

    # ------------------------------------------------------------------ topology
    def _build_nodes(self) -> list[_Node]:
        p = self.p
        a = p.start.position + p.tangent_length * p.start.direction
        b = p.end.position + p.tangent_length * p.end.direction
        pts = [a] + [w.position for w in p.waypoints] + [b]
        nodes = [_Node(a, p.start.direction.copy())]
        for k, w in enumerate(p.waypoints):
            if w.direction is None:
                nodes.append(_Node(w.position.copy(), None, wp=k))
                continue
            chord = pts[k + 2] - pts[k]                     # previous -> next point
            d = _unit(w.direction)
            if not w.fixed_sign:
                d = d if d @ chord >= 0 else -d             # choose the travel sign
            if w.hold_length > 0:
                h = w.hold_length / 2
                nodes.append(_Node(w.position - h * d, d, wp=k, hold_to_next=True))
                nodes.append(_Node(w.position + h * d, d, wp=k))
            else:
                nodes.append(_Node(w.position.copy(), d, wp=k))
        nodes.append(_Node(b, -p.end.direction))
        return nodes

    # ------------------------------------------------------------------ parameters
    def _x0(self) -> np.ndarray:
        x = []
        for i in self.segs:
            d = np.linalg.norm(self.nodes[i + 1].point - self.nodes[i].point)
            h = max(self.p.min_bend_radius * 1.2, 0.4 * d)
            x += [np.log(h), np.log(h)]
        for i in self.free_nodes:
            x += list(_unit(self.nodes[i + 1].point - self.nodes[i - 1].point))
        return np.asarray(x, float)

    def _tangents(self, x: np.ndarray) -> list[np.ndarray]:
        tang = [n.tangent for n in self.nodes]
        off = 2 * len(self.segs)
        for k, i in enumerate(self.free_nodes):
            tang[i] = _unit(x[off + 3 * k: off + 3 * k + 3])
        return tang

    def ctrls_stage1(self, x: np.ndarray) -> list[np.ndarray]:
        tang = self._tangents(x)
        out = []
        for k, i in enumerate(self.segs):
            p0, p1 = self.nodes[i].point, self.nodes[i + 1].point
            h0, h1 = np.exp(x[2 * k]), np.exp(x[2 * k + 1])
            out.append(np.array([p0, p0 + h0 * tang[i], p1 - h1 * tang[i + 1], p1]))
        return out

    def _n1(self) -> int:
        return 2 * len(self.segs) + 3 * len(self.free_nodes)

    def ctrls_stage2(self, x: np.ndarray) -> list[np.ndarray]:
        tang = self._tangents(x)
        n1 = self._n1()
        out = []
        for k, i in enumerate(self.segs):
            p0, p1 = self.nodes[i].point, self.nodes[i + 1].point
            h0, h1 = np.exp(x[2 * k]), np.exp(x[2 * k + 1])
            q = x[n1 + 6 * k: n1 + 6 * k + 6]
            out.append(np.array([p0, p0 + h0 * tang[i], q[:3], q[3:], p1 - h1 * tang[i + 1], p1]))
        return out

    # ------------------------------------------------------------------ cost
    def penalties(self, ctrls: list[np.ndarray], margin: float = 0.25) -> dict[str, float]:
        p = self.p
        length = bend = obs = 0.0
        need = p.outer_diameter / 2 + p.min_clearance + margin
        for ctrl in ctrls:
            sp = make_spline(ctrl)
            q = sp(self.u)
            length += float(np.sum(np.linalg.norm(np.diff(q, axis=0), axis=1)))
            k = curvature(sp, self.u)
            bend += float(np.sum(np.maximum(0.0, k / self.kmax - (0.97 if margin else 1.0)) ** 2))
            if self.tree is not None:
                d, _ = self.tree.query(q)
                obs += float(np.sum(np.maximum(0.0, need - d) ** 2))
        return {"length": length, "bend": bend, "cable_obstacle": obs}

    def cost(self, ctrls: list[np.ndarray]) -> float:
        pen = self.penalties(ctrls)
        return pen["length"] + 2000.0 * pen["bend"] + 50.0 * pen["cable_obstacle"]

    def feasible(self, ctrls: list[np.ndarray]) -> bool:
        pen = self.penalties(ctrls, margin=0.0)
        return pen["bend"] < 1e-9 and pen["cable_obstacle"] < 1e-9

    # ------------------------------------------------------------------ solve
    def solve(self, optimize_path: bool = True) -> ChainResult:
        x0 = self._x0()
        n_h = 2 * len(self.segs)
        lo, hi = np.log(1.0), np.log(500.0)
        bounds1 = [(lo, hi)] * n_h + [(-1.0, 1.0)] * (3 * len(self.free_nodes))
        info = {"stage": 0, "optimized": False, "segments": len(self.segs), "free_tangents": len(self.free_nodes),
                "fillet_segments": len(self.fixed), "corner_style": self.p.corner_style}
        if self.fixed:
            self.log.append(f"fillet corners: {len(self.fixed)} segment(s) fixed as straight/arc/straight "
                            f"(R={next(iter(self.fixed.values())).radius:.2f} mm), {len(self.segs)} spline segment(s)")
        if len(x0) == 0:                    # everything fixed: nothing to optimise
            info.update(penalties={"length": 0.0, "bend": 0.0, "cable_obstacle": 0.0}, log=self.log)
            return ChainResult([], self.nodes, info, self.fixed)
        if not optimize_path:
            ctrls = self.ctrls_stage1(x0)
            info["penalties"] = self.penalties(ctrls, margin=0.0)
            return ChainResult(ctrls, self.nodes, info, self.fixed)
        res1 = optimize.minimize(lambda x: self.cost(self.ctrls_stage1(x)), x0, method="L-BFGS-B",
                                 bounds=bounds1, options={"maxiter": 400})
        c1 = self.ctrls_stage1(res1.x)
        ok1 = self.feasible(c1)
        self.log.append(f"stage1 (Bezier handles + free waypoint tangents): cost={res1.fun:.2f} feasible={ok1}")

        # stage 2: free interior control points of every segment
        x2 = [res1.x]
        for ctrl in c1:
            six = bezier_to_6pt(ctrl)
            x2.append(np.concatenate([six[2], six[3]]))
        x2 = np.concatenate(x2)
        bounds2 = bounds1 + [(None, None)] * (6 * len(self.segs))
        res2 = optimize.minimize(lambda x: self.cost(self.ctrls_stage2(x)), x2, method="L-BFGS-B",
                                 bounds=bounds2, options={"maxiter": 250, "maxfun": 15000})
        c2 = self.ctrls_stage2(res2.x)
        ok2 = self.feasible(c2)
        self.log.append(f"stage2 (free interior control points): cost={res2.fun:.2f} feasible={ok2}")
        if ok1 and (not ok2 or res1.fun <= res2.fun):
            ctrls, info["stage"] = c1, 1
        else:
            ctrls, info["stage"] = c2, 2
        info.update(optimized=True, penalties=self.penalties(ctrls), log=self.log)
        return ChainResult(ctrls, self.nodes, info, self.fixed)


def chain_route(name: str, p: ChainProblem, res: ChainResult, n_total: int = CHECK_SAMPLES * 2,
                n_straight: int = 12) -> CableRoute:
    """Assemble a dense CableRoute (centreline, metrics) from the solved chain."""
    nodes = res.nodes
    pieces, free_flags = [], []
    kappa_all = []
    spline_len = hold_len = 0.0
    seg_iter = iter(res.ctrls)
    seg_lengths = [arc_length(make_spline(c)) for c in res.ctrls]
    total = max(sum(seg_lengths), 1e-6) if seg_lengths else 1.0
    seg_len_iter = iter(seg_lengths)
    for i in range(len(nodes) - 1):
        if nodes[i].hold_to_next:
            a, b = nodes[i].point, nodes[i + 1].point
            s = np.linspace(0, 1, 6, endpoint=False)[:, None]
            pieces.append(a + (b - a) * s)
            kappa_all.append(np.zeros(len(s)))
            hold_len += float(np.linalg.norm(b - a))
        elif i in res.fixed:
            f = res.fixed[i]
            pieces.append(f.points[:-1])
            kappa_all.append(f.kappa[:-1])
            hold_len += f.length
        else:
            ctrl = next(seg_iter)
            L = next(seg_len_iter)
            n = max(24, int(n_total * L / total))
            u = np.linspace(0, 1, n, endpoint=False)
            sp = make_spline(ctrl)
            pieces.append(sp(u))
            kappa_all.append(curvature(sp, u))
            spline_len += L
    pieces.append(nodes[-1].point[None, :])
    kappa_all.append(np.zeros(1))
    mid = np.vstack(pieces)
    kap = np.concatenate(kappa_all)

    a0, a1 = p.start.position, nodes[0].point
    b0, b1 = nodes[-1].point, p.end.position
    s0 = np.linspace(0, 1, n_straight, endpoint=False)[:, None]
    s1 = np.linspace(0, 1, n_straight + 1)[1:, None]
    centre = np.vstack([a0 + (a1 - a0) * s0, mid, b0 + (b1 - b0) * s1])
    root = np.concatenate([np.ones(n_straight, bool), np.zeros(len(mid), bool), np.ones(n_straight, bool)])

    ctrl = np.vstack(res.ctrls) if res.ctrls else np.zeros((0, 3))
    r = CableRoute(name=name, start=p.start, end=p.end, ctrl=ctrl, tangent_length=p.tangent_length)
    r.centerline = centre
    r.root_mask = root
    seg = np.linalg.norm(np.diff(centre, axis=0), axis=1)
    r.arclen = np.concatenate([[0.0], np.cumsum(seg)])
    r.spline_length_mm = spline_len + hold_len
    r.length_mm = spline_len + hold_len + 2 * p.tangent_length
    r.curvature_samples = kap
    i = int(np.argmax(kap))
    r.min_bend_radius_mm = float(1.0 / kap[i]) if kap[i] > 1e-12 else float("inf")
    r.min_bend_radius_at_mm = float(r.arclen[n_straight + i])
    return r


def waypoint_report(route: CableRoute, p: ChainProblem, res: ChainResult) -> list[dict]:
    """How well each waypoint is met: position error, arc position, tangent at the point."""
    out = []
    c = route.centerline
    tang = np.gradient(c, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    for k, w in enumerate(p.waypoints):
        d = np.linalg.norm(c - w.position, axis=1)
        i = int(np.argmin(d))
        item = {
            "id": w.id,
            "position_mm": np.round(w.position, 3).tolist(),
            "position_error_mm": round(float(d[i]), 4),
            "at_length_mm": round(float(route.arclen[i]), 2),
            "tangent": np.round(tang[i], 4).tolist(),
            "direction_fixed": w.direction is not None,
            "turn": w.turn,
            "direction": None if w.direction is None else np.round(_unit(w.direction), 5).tolist(),
            "hold_length_mm": w.hold_length,
        }
        if w.direction is not None:
            dot = float(tang[i] @ _unit(w.direction))
            ang = np.degrees(np.arccos(min(1.0, dot if w.fixed_sign else abs(dot))))
            item["direction_error_deg"] = round(float(ang), 3)
        out.append(item)
    # heading change between consecutive points (and from the start pull-out)
    prev = _unit(p.start.direction)
    for item in out:
        t = np.asarray(item["tangent"], float)
        item["heading_change_deg"] = round(float(np.degrees(np.arccos(np.clip(prev @ t, -1, 1)))), 2)
        prev = t
    return out

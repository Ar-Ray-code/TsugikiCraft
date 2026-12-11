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


@dataclass
class _Node:
    point: np.ndarray
    tangent: np.ndarray | None          # travel direction; None -> free variable
    wp: int | None = None               # waypoint index
    hold_to_next: bool = False          # straight hold segment to the next node


@dataclass
class ChainResult:
    ctrls: list[np.ndarray]
    nodes: list[_Node]
    info: dict = field(default_factory=dict)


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
        # segments = consecutive node pairs that are not straight holds
        self.segs = [i for i in range(len(self.nodes) - 1) if not self.nodes[i].hold_to_next]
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
        info = {"stage": 0, "optimized": False, "segments": len(self.segs), "free_tangents": len(self.free_nodes)}
        if not optimize_path:
            ctrls = self.ctrls_stage1(x0)
            info["penalties"] = self.penalties(ctrls, margin=0.0)
            return ChainResult(ctrls, self.nodes, info)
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
        return ChainResult(ctrls, self.nodes, info)


def chain_route(name: str, p: ChainProblem, res: ChainResult, n_total: int = CHECK_SAMPLES * 2,
                n_straight: int = 12) -> CableRoute:
    """Assemble a dense CableRoute (centreline, metrics) from the solved chain."""
    nodes = res.nodes
    pieces, free_flags = [], []
    kappa_all = []
    spline_len = hold_len = 0.0
    seg_iter = iter(res.ctrls)
    seg_lengths = [arc_length(make_spline(c)) for c in res.ctrls]
    total = max(sum(seg_lengths), 1e-6)
    seg_len_iter = iter(seg_lengths)
    for i in range(len(nodes) - 1):
        if nodes[i].hold_to_next:
            a, b = nodes[i].point, nodes[i + 1].point
            s = np.linspace(0, 1, 6, endpoint=False)[:, None]
            pieces.append(a + (b - a) * s)
            kappa_all.append(np.zeros(len(s)))
            hold_len += float(np.linalg.norm(b - a))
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

    r = CableRoute(name=name, start=p.start, end=p.end, ctrl=np.vstack(res.ctrls), tangent_length=p.tangent_length)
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

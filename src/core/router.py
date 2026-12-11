"""Cable path generation, bend-radius check and length measurement.

Each cable centreline is

    port_a --(straight, tangent_length)--> A ~~~ clamped cubic B-spline ~~~ B <--(straight)-- port_b

The spline's first/last control legs are aligned with the port pull-out vectors, so the path is
tangent-continuous (G1) with the straight root sections.

Stage 1 is a cubic Bezier (= 4 control points) whose two handle lengths are optimised with
scipy.optimize. If the bend radius / clearance constraints are still violated, stage 2 inserts
two knots (exact, the curve is unchanged) and also frees the two interior control points.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import integrate, interpolate, optimize
from scipy.spatial import cKDTree

from .geometry import Port

DEGREE = 3
OPT_SAMPLES = 90        # samples per spline used inside the optimiser
CHECK_SAMPLES = 400     # samples per spline used for the final metrics


# ---- spline helpers ----------------------------------------------------------------------
def clamped_knots(n_ctrl: int, k: int = DEGREE) -> np.ndarray:
    inner = np.linspace(0.0, 1.0, n_ctrl - k + 1)
    return np.concatenate([np.zeros(k), inner, np.ones(k)])


def make_spline(ctrl: np.ndarray) -> interpolate.BSpline:
    return interpolate.BSpline(clamped_knots(len(ctrl)), ctrl, DEGREE)


def bezier_to_6pt(ctrl4: np.ndarray) -> np.ndarray:
    """Insert knots 1/3 and 2/3 into a cubic Bezier: same curve, 6 control points."""
    tck = (clamped_knots(4), [ctrl4[:, i] for i in range(3)], DEGREE)
    for u in (1 / 3, 2 / 3):
        tck = interpolate.insert(u, tck)
    t, c, _ = tck
    ctrl = np.stack([np.asarray(ci)[: len(t) - DEGREE - 1] for ci in c], axis=1)
    return ctrl


def curvature(spline: interpolate.BSpline, u: np.ndarray) -> np.ndarray:
    d1 = spline.derivative(1)(u)
    d2 = spline.derivative(2)(u)
    num = np.linalg.norm(np.cross(d1, d2), axis=1)
    den = np.linalg.norm(d1, axis=1) ** 3
    return num / np.maximum(den, 1e-12)


def arc_length(spline: interpolate.BSpline) -> float:
    d1 = spline.derivative(1)
    knots = np.unique(spline.t)
    total = 0.0
    for a, b in zip(knots[:-1], knots[1:]):
        val, _ = integrate.quad(lambda s: float(np.linalg.norm(d1(s))), a, b, limit=200, epsabs=1e-6)
        total += val
    return total


# ---- data ----------------------------------------------------------------------------------
@dataclass
class CableSpec:
    name: str                 # e.g. "pos"
    start: Port
    end: Port


@dataclass
class CableRoute:
    name: str
    start: Port
    end: Port
    ctrl: np.ndarray                  # B-spline control points (mm)
    tangent_length: float
    centerline: np.ndarray = field(default=None)   # dense polyline incl. straight sections
    root_mask: np.ndarray = field(default=None)    # True where the polyline is in a root section
    arclen: np.ndarray = field(default=None)       # cumulative arc length of the polyline
    length_mm: float = 0.0
    spline_length_mm: float = 0.0
    min_bend_radius_mm: float = float("inf")
    min_bend_radius_at_mm: float = 0.0
    curvature_samples: np.ndarray = field(default=None)

    @property
    def spline(self) -> interpolate.BSpline:
        return make_spline(self.ctrl)

    def evaluate(self, n_spline: int = CHECK_SAMPLES, n_straight: int = 12) -> None:
        sp = self.spline
        u = np.linspace(0, 1, n_spline)
        pts = sp(u)
        a0, a1 = self.start.position, pts[0]
        b0, b1 = pts[-1], self.end.position
        s0 = np.linspace(0, 1, n_straight, endpoint=False)[:, None]
        s1 = np.linspace(0, 1, n_straight + 1)[1:, None]
        straight_a = a0 + (a1 - a0) * s0
        straight_b = b0 + (b1 - b0) * s1
        self.centerline = np.vstack([straight_a, pts, straight_b])
        self.root_mask = np.concatenate([np.ones(n_straight, bool), np.zeros(n_spline, bool), np.ones(n_straight, bool)])
        seg = np.linalg.norm(np.diff(self.centerline, axis=0), axis=1)
        self.arclen = np.concatenate([[0.0], np.cumsum(seg)])
        self.spline_length_mm = arc_length(sp)
        self.length_mm = self.spline_length_mm + 2 * self.tangent_length
        kappa = curvature(sp, u)
        self.curvature_samples = kappa
        i = int(np.argmax(kappa))
        self.min_bend_radius_mm = float(1.0 / kappa[i]) if kappa[i] > 1e-12 else float("inf")
        self.min_bend_radius_at_mm = float(self.arclen[n_straight + i])  # distance from the start port


# ---- optimisation --------------------------------------------------------------------------
@dataclass
class RouteProblem:
    cables: list[CableSpec]
    tangent_length: float
    outer_diameter: float
    min_bend_radius: float
    min_clearance: float
    pair_clearance: float | None = None          # cable-to-cable requirement (None -> min_clearance)
    obstacle_points: np.ndarray | None = None   # surface samples of connectors / obstacles (mm)

    def anchors(self, c: CableSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        a = c.start.position + self.tangent_length * c.start.direction
        b = c.end.position + self.tangent_length * c.end.direction
        return a, c.start.direction, b, c.end.direction


class Router:
    def __init__(self, problem: RouteProblem):
        self.p = problem
        self.tree = cKDTree(problem.obstacle_points) if problem.obstacle_points is not None and len(problem.obstacle_points) else None
        self.u = np.linspace(0, 1, OPT_SAMPLES)
        self.kmax = 1.0 / problem.min_bend_radius
        self.log: list[str] = []

    # -- control polygons from parameter vectors
    def bezier_ctrl(self, c: CableSpec, h0: float, h1: float) -> np.ndarray:
        a, da, b, db = self.p.anchors(c)
        return np.array([a, a + h0 * da, b + h1 * db, b])

    def ctrl_stage2(self, c: CableSpec, x: np.ndarray) -> np.ndarray:
        a, da, b, db = self.p.anchors(c)
        h0, h1 = np.exp(x[0]), np.exp(x[1])
        return np.array([a, a + h0 * da, x[2:5], x[5:8], b + h1 * db, b])

    # -- penalties
    def penalties(self, ctrls: list[np.ndarray], margin: float = 0.25) -> dict[str, float]:
        """Squared constraint violations. `margin` (mm) is a safety band used while optimising;
        feasibility is judged with margin=0."""
        p = self.p
        r = p.outer_diameter / 2
        pts, bend, length = [], 0.0, 0.0
        for ctrl in ctrls:
            sp = make_spline(ctrl)
            q = sp(self.u)
            pts.append(q)
            length += float(np.sum(np.linalg.norm(np.diff(q, axis=0), axis=1)))
            k = curvature(sp, self.u)
            bend += float(np.sum(np.maximum(0.0, k / self.kmax - (0.97 if margin else 1.0)) ** 2))
        clear_cc = 0.0
        pair_req = p.min_clearance if p.pair_clearance is None else p.pair_clearance
        need_cc = p.outer_diameter + pair_req + (margin if margin else -0.005)
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                d = np.linalg.norm(pts[i][:, None, :] - pts[j][None, :, :], axis=2)
                clear_cc += float(np.sum(np.maximum(0.0, need_cc - d) ** 2))
        clear_obs = 0.0
        if self.tree is not None:
            need = r + p.min_clearance + margin
            for q in pts:
                d, _ = self.tree.query(q)
                clear_obs += float(np.sum(np.maximum(0.0, need - d) ** 2))
        return {"length": length, "bend": bend, "cable_cable": clear_cc, "cable_obstacle": clear_obs}

    def cost(self, ctrls: list[np.ndarray]) -> float:
        pen = self.penalties(ctrls)
        return pen["length"] + 2000.0 * pen["bend"] + 50.0 * (pen["cable_cable"] + pen["cable_obstacle"])

    def feasible(self, ctrls: list[np.ndarray]) -> bool:
        pen = self.penalties(ctrls, margin=0.0)
        return pen["bend"] < 1e-9 and pen["cable_cable"] < 1e-9 and pen["cable_obstacle"] < 1e-9

    # -- solve
    def initial_handle(self, c: CableSpec) -> float:
        a, _, b, _ = self.p.anchors(c)
        return max(self.p.min_bend_radius * 1.2, 0.4 * float(np.linalg.norm(b - a)))

    def solve(self, optimize_path: bool = True) -> tuple[list[np.ndarray], dict]:
        cables = self.p.cables
        h_init = [self.initial_handle(c) for c in cables]
        x0 = np.log(np.repeat(h_init, 2))
        to_ctrls1 = lambda x: [self.bezier_ctrl(c, *np.exp(x[2 * i: 2 * i + 2])) for i, c in enumerate(cables)]
        info: dict = {"stage": 0, "optimized": False}
        if not optimize_path:
            ctrls = to_ctrls1(x0)
            info["penalties"] = self.penalties(ctrls, margin=0.0)
            return ctrls, info

        lo, hi = np.log(1.0), np.log(500.0)
        res1 = optimize.minimize(lambda x: self.cost(to_ctrls1(x)), x0, method="L-BFGS-B",
                                 bounds=[(lo, hi)] * len(x0), options={"maxiter": 300})
        ctrls = to_ctrls1(res1.x)
        pen = self.penalties(ctrls)
        info.update(stage=1, optimized=True, penalties=pen, handles_mm=np.exp(res1.x).round(2).tolist())
        ok = self.feasible(ctrls)
        self.log.append(f"stage1 (Bezier handle lengths): cost={res1.fun:.2f} feasible={ok}")
        stage1 = (ctrls, dict(info), ok, res1.fun)

        # stage 2: free interior control points of a 6-point B-spline. Always run as a refinement
        # (stage 1 can be feasible but long); start from the stage-1 optimum and from the initial
        # Bezier guess, keep the best feasible result.
        nv = 8
        to_ctrls2 = lambda x: [self.ctrl_stage2(c, x[nv * i: nv * (i + 1)]) for i, c in enumerate(cables)]

        def lift(xh: np.ndarray) -> np.ndarray:
            out = []
            for i, ctrl in enumerate(to_ctrls1(xh)):
                six = bezier_to_6pt(ctrl)
                out.append(np.concatenate([xh[2 * i: 2 * i + 2], six[2], six[3]]))
            return np.concatenate(out)

        bounds = []
        for i in range(len(cables)):
            bounds += [(lo, hi), (lo, hi)] + [(None, None)] * 6
        mask = np.tile([0, 0] + [1] * 6, len(cables))
        starts = [lift(res1.x), lift(x0)]
        candidates = []
        for k, start in enumerate(starts + [None, None]):
            if start is None:  # perturbed restarts only while nothing feasible was found
                if any(f for _, f, _ in candidates):
                    break
                best_x = min(candidates, key=lambda c: c[2])[0]
                start = best_x + np.random.default_rng(k).normal(0, 3.0, best_x.shape) * mask
            res2 = optimize.minimize(lambda x: self.cost(to_ctrls2(x)), start, method="L-BFGS-B",
                                     bounds=bounds, options={"maxiter": 600, "maxfun": 20000})
            candidates.append((res2.x, self.feasible(to_ctrls2(res2.x)), res2.fun))
        x_best, ok2, fun2 = min(candidates, key=lambda c: (not c[1], c[2]))
        self.log.append(f"stage2 (free interior control points): cost={fun2:.2f} feasible={ok2} ({len(candidates)} starts)")
        if stage1[2] and (not ok2 or stage1[3] <= fun2):
            self.log.append("kept stage1 result")
            return stage1[0], stage1[1]
        ctrls = to_ctrls2(x_best)
        info.update(stage=2, penalties=self.penalties(ctrls),
                    handles_mm=[round(float(np.exp(x_best[nv * i + j])), 2) for i in range(len(cables)) for j in (0, 1)])
        return ctrls, info


def route_cables(problem: RouteProblem, optimize_path: bool = True) -> tuple[list[CableRoute], dict]:
    router = Router(problem)
    ctrls, info = router.solve(optimize_path)
    info["log"] = router.log
    routes = []
    for spec, ctrl in zip(problem.cables, ctrls):
        r = CableRoute(name=spec.name, start=spec.start, end=spec.end, ctrl=ctrl, tangent_length=problem.tangent_length)
        r.evaluate()
        routes.append(r)
    return routes, info

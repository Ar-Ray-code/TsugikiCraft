"""Cable mesh generation (circular cross-section swept along the centreline) and GLB assembly."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from shapely.geometry import Point
from trimesh.visual.material import PBRMaterial

from .geometry import YUP_TO_ZUP, ZUP_TO_YUP, PlacedScene


def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hex_to_linear_rgba(color: str, alpha: float = 1.0) -> list[float]:
    """'#RRGGBB' (sRGB, as written in the config) -> linear RGBA floats (glTF baseColorFactor)."""
    c = color.lstrip("#")
    return [_srgb_to_linear(int(c[i:i + 2], 16) / 255) for i in (0, 2, 4)] + [alpha]


def circle_profile(radius: float, segments: int = 24) -> np.ndarray:
    """2D cross-section ring (counter-clockwise) built from a shapely circle."""
    ring = np.asarray(Point(0.0, 0.0).buffer(radius, quad_segs=max(2, segments // 4)).exterior.coords)[:-1]
    # shapely returns clockwise for buffer exterior? enforce CCW
    area = 0.5 * np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1])
    return ring if area > 0 else ring[::-1]


def rotation_minimizing_frames(path: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Double-reflection RMF (Wang et al. 2008). Returns tangents, normals, binormals."""
    n = len(path)
    tang = np.gradient(path, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    t0 = tang[0]
    ref = np.array([0.0, 0.0, 1.0]) if abs(t0[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    r = np.cross(t0, ref)
    r /= np.linalg.norm(r)
    normals = np.zeros_like(path)
    normals[0] = r
    for i in range(n - 1):
        v1 = path[i + 1] - path[i]
        c1 = v1 @ v1
        if c1 < 1e-18:
            normals[i + 1] = normals[i]
            continue
        rl = normals[i] - (2 / c1) * (v1 @ normals[i]) * v1
        tl = tang[i] - (2 / c1) * (v1 @ tang[i]) * v1
        v2 = tang[i + 1] - tl
        c2 = v2 @ v2
        normals[i + 1] = rl if c2 < 1e-18 else rl - (2 / c2) * (v2 @ rl) * v2
        normals[i + 1] /= np.linalg.norm(normals[i + 1])
    binormals = np.cross(tang, normals)
    return tang, normals, binormals


def sweep_circle(path: np.ndarray, radius, segments: int = 24, caps: bool = True) -> trimesh.Trimesh:
    """Sweep a circular section along a polyline -> watertight tube mesh.

    `radius` is a scalar or one radius per path point (variable section)."""
    prof = circle_profile(1.0, segments)
    m = len(prof)
    r = np.broadcast_to(np.asarray(radius, float), (len(path),))[:, None, None]
    _, nrm, bin_ = rotation_minimizing_frames(path)
    verts = (path[:, None, :] + r * (prof[None, :, 0, None] * nrm[:, None, :] + prof[None, :, 1, None] * bin_[:, None, :])).reshape(-1, 3)
    faces = []
    n = len(path)
    for i in range(n - 1):
        for j in range(m):
            a = i * m + j
            b = i * m + (j + 1) % m
            c = (i + 1) * m + (j + 1) % m
            d = (i + 1) * m + j
            faces += [[a, b, c], [a, c, d]]
    if caps:
        c0 = len(verts)
        verts = np.vstack([verts, path[0], path[-1]])
        for j in range(m):
            faces.append([c0, (j + 1) % m, j])
            faces.append([c0 + 1, (n - 1) * m + j, (n - 1) * m + (j + 1) % m])
    mesh = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces), process=True)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def color_mesh(mesh: trimesh.Trimesh, color: str, name: str, roughness: float = 0.55) -> trimesh.Trimesh:
    rgba = hex_to_linear_rgba(color)
    mat = PBRMaterial(name=name, baseColorFactor=rgba, metallicFactor=0.0, roughnessFactor=roughness)
    mesh.visual = trimesh.visual.TextureVisuals(material=mat)
    return mesh


def build_assembly(
    placed: list[PlacedScene],
    cables: dict[str, trimesh.Trimesh],
    ports: dict[str, np.ndarray],
    obstacles: list[PlacedScene] = (),
) -> trimesh.Scene:
    """Assemble world-space (Z-up, mm) meshes into a scene.

    The returned scene is still Z-up/mm; use export_glb() to write standard glTF (Y-up, metres).
    """
    scene = trimesh.Scene()
    for ps in [*placed, *obstacles]:
        for node, mesh in ps.parts:
            scene.add_geometry(mesh, node_name=f"{ps.id}/{node}", geom_name=f"{ps.id}/{node}")
    for name, mesh in cables.items():
        scene.add_geometry(mesh, node_name=f"cable_{name}", geom_name=f"cable_{name}")
    for name, frame in ports.items():
        # Same convention as Blender-exported empties: after the Y-up root conversion the node's
        # glTF local +Y (= Blender local +Z) is the pull-out direction.
        scene.graph.update(frame_to=name, frame_from=scene.graph.base_frame, matrix=frame @ YUP_TO_ZUP)
    return scene


def export_glb(scene: trimesh.Scene, path: Path) -> None:
    """Write the Z-up/mm scene as glTF 2.0 (Y-up, metres) under a single root node."""
    out = trimesh.Scene(base_frame="world")
    root = ZUP_TO_YUP @ np.diag([0.001, 0.001, 0.001, 1.0])
    out.graph.update(frame_from="world", frame_to="cable_router_root", matrix=root)
    for node in scene.graph.nodes:
        if node == scene.graph.base_frame:
            continue
        t, geom = scene.graph.get(frame_to=node)
        out.graph.update(frame_from="cable_router_root", frame_to=node, matrix=t,
                         geometry=geom if geom else None)
        if geom:
            out.geometry[geom] = scene.geometry[geom]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out.export(file_type="glb"))

"""Model loading and coordinate conventions.

World frame: right-handed, Z-up, millimetres (CAD / Blender convention).
glTF files are Y-up metres; they are converted on load (and back on export).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from .schema import Connector, PlacedModel

# glTF (Y-up) -> world (Z-up):  (x, y, z)_gltf -> (x, -z, y)_world
YUP_TO_ZUP = np.array(
    [[1, 0, 0, 0],
     [0, 0, -1, 0],
     [0, 1, 0, 0],
     [0, 0, 0, 1]], dtype=float)
ZUP_TO_YUP = np.linalg.inv(YUP_TO_ZUP)


def placement_matrix(position_mm, rotation_deg) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = Rotation.from_euler("xyz", rotation_deg, degrees=True).as_matrix()
    m[:3, 3] = position_mm
    return m


def model_to_world_basis(item: PlacedModel) -> np.ndarray:
    """Matrix converting the model's native frame/units to a Z-up mm frame (before placement)."""
    s = np.diag([item.resolved_scale()] * 3 + [1.0])
    return (YUP_TO_ZUP @ s) if item.resolved_up() == "y" else s


@dataclass
class Port:
    name: str
    position: np.ndarray      # world, mm
    direction: np.ndarray     # unit vector, world (pull-out direction = local +Z)
    frame: np.ndarray         # 4x4 world transform of the port (rotation orthonormal, mm)


@dataclass
class PlacedScene:
    """A model placed in the world: meshes with world transforms (mm) + named node frames."""

    id: str
    path: Path
    scene: trimesh.Scene
    world: np.ndarray                                   # model native -> world (mm)
    basis: np.ndarray                                   # model native -> Z-up mm (no placement)
    parts: list[tuple[str, trimesh.Trimesh]] = field(default_factory=list)  # baked world meshes

    def combined(self) -> trimesh.Trimesh:
        return trimesh.util.concatenate([m for _, m in self.parts])

    def node_frame(self, node: str) -> np.ndarray:
        """World transform of a scene node, with the conversion applied as a change of basis so
        that the node's local axes are expressed in the Z-up convention (Blender local axes)."""
        if node not in self.scene.graph.nodes:
            raise KeyError(f"node {node!r} not found in {self.path.name}; nodes: {sorted(self.scene.graph.nodes)}")
        t_native, _ = self.scene.graph.get(frame_to=node)
        # undo axis swap / unit scale on the local side -> orthonormal frame in mm
        return self.world @ t_native @ np.linalg.inv(self.basis)


def load_placed(item: PlacedModel) -> PlacedScene:
    if not item.model.exists():
        raise FileNotFoundError(f"model not found: {item.model}")
    loaded = trimesh.load(str(item.model), force="scene")
    basis = model_to_world_basis(item)
    world = placement_matrix(item.position_mm, item.rotation_deg) @ basis
    placed = PlacedScene(id=item.id, path=item.model, scene=loaded, world=world, basis=basis)
    for node in loaded.graph.nodes_geometry:
        t, geom_name = loaded.graph.get(frame_to=node)
        geom = loaded.geometry[geom_name]
        if not isinstance(geom, trimesh.Trimesh):
            continue
        mesh = geom.copy()
        mesh.apply_transform(world @ t)
        placed.parts.append((node, mesh))
    if not placed.parts:
        raise ValueError(f"{item.model} contains no triangle meshes")
    return placed


def connector_port(placed: PlacedScene, node: str) -> Port:
    m = placed.node_frame(node)
    r = m[:3, :3]
    # normalise (guards against residual scale)
    r = r / np.linalg.norm(r, axis=0, keepdims=True)
    f = np.eye(4)
    f[:3, :3] = r
    f[:3, 3] = m[:3, 3]
    return Port(name=node, position=m[:3, 3].copy(), direction=r[:, 2].copy(), frame=f)


def connector_ports(placed: PlacedScene, conn: Connector) -> dict[str, Port]:
    return {"pos": connector_port(placed, conn.pos_port), "neg": connector_port(placed, conn.neg_port)}

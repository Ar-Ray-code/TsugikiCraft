"""Blender CLI script: model XT60 connectors (male / female) and export them as GLB.

Usage:
    blender --background --python src/assets_gen/generate_xt60.py [-- --out-dir assets]

Conventions (shared with the Python router, see src/core/geometry.py):
  * Modelled in Blender's Z-up frame. Dimensions are real millimetres; geometry is written
    in metres (glTF unit) so 1 mm == 0.001 Blender units.
  * Connector local frame: mating face toward -Z, cable side (rear) toward +Z.
    X = pin pitch direction (width 15.5 mm), Y = height (8.1 mm), the D-cut chamfers are on +Y.
  * Two Empty objects `port_pos` / `port_neg` sit at the end of each solder cup.
    Their local +Z axis is the cable pull-out direction. They carry glTF extras
    {"port": "pos"|"neg", "cable_direction": "+Z"}.
  * The glTF exporter converts to Y-up; the router converts back, so "+Z of the Empty in
    Blender" is exactly what the router uses as the pull-out vector.
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

MM = 0.001  # metres per millimetre

# ---- XT60 dimensions (mm) --------------------------------------------------------------
BODY_W = 15.5          # X
BODY_H = 8.1           # Y
BODY_L = 16.0          # Z (total housing length)
CHAMFER = 2.4          # D-cut chamfer on the +Y corners
PIN_PITCH = 7.2        # centre distance between the two terminals
PIN_D = 3.5            # bullet pin diameter
CUP_D = 4.6            # solder cup outer diameter
CUP_LEN = 3.0          # solder cup protrusion behind the rear face
WALL = 1.0             # shroud wall thickness (male)
SHROUD_DEPTH = 9.0     # depth of the male shroud cavity
FEMALE_FRONT_L = 8.5   # length of the female insert part
FEMALE_GAP = 1.1       # female insert is smaller than the male shroud outer by this per side


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    here = os.path.dirname(os.path.abspath(__file__))
    default_out = os.path.normpath(os.path.join(here, "..", "..", "assets"))
    p = argparse.ArgumentParser(description="Generate XT60 GLB assets")
    p.add_argument("--out-dir", default=default_out)
    return p.parse_args(argv)


# ---- helpers ---------------------------------------------------------------------------
def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for block in (bpy.data.meshes, bpy.data.materials, bpy.data.objects):
        for item in list(block):
            block.remove(item)


def make_material(name: str, color: tuple[float, float, float], metallic: float, roughness: float) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    if bpy.app.version < (5, 0, 0):
        mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    mat.diffuse_color = (*color, 1.0)
    return mat


def d_profile(w: float, h: float, chamfer: float) -> list[tuple[float, float]]:
    """XT60 cross-section: rectangle with both +Y corners chamfered (polarity D-cut)."""
    hw, hh = w / 2, h / 2
    return [(-hw, -hh), (hw, -hh), (hw, hh - chamfer), (hw - chamfer, hh), (-hw + chamfer, hh), (-hw, hh - chamfer)]


def prism(name: str, profile: list[tuple[float, float]], z0: float, z1: float, mat) -> bpy.types.Object:
    """Extrude a 2D profile (mm) between z0 and z1 (mm)."""
    bm = bmesh.new()
    bottom = [bm.verts.new((x * MM, y * MM, z0 * MM)) for x, y in profile]
    top = [bm.verts.new((x * MM, y * MM, z1 * MM)) for x, y in profile]
    bm.faces.new(list(reversed(bottom)))
    bm.faces.new(top)
    n = len(profile)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new([bottom[i], bottom[j], top[j], top[i]])
    bm.normal_update()
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def cylinder(name: str, radius: float, z0: float, z1: float, x: float, y: float, mat, segments: int = 32) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=segments, radius1=radius * MM, radius2=radius * MM, depth=(z1 - z0) * MM)
    bmesh.ops.translate(bm, verts=bm.verts, vec=Vector((x * MM, y * MM, (z0 + z1) / 2 * MM)))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def boolean_diff(target: bpy.types.Object, cutter: bpy.types.Object) -> None:
    mod = target.modifiers.new("cut", "BOOLEAN")
    mod.operation = "DIFFERENCE"
    mod.solver = "EXACT"
    mod.object = cutter
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(cutter, do_unlink=True)


def shade_smooth_cylinders(obj: bpy.types.Object) -> None:
    for poly in obj.data.polygons:
        poly.use_smooth = abs(poly.normal.z) < 0.5


def add_port(name: str, polarity: str, x: float, parent: bpy.types.Object) -> bpy.types.Object:
    empty = bpy.data.objects.new(name, None)
    empty.empty_display_type = "ARROWS"
    empty.empty_display_size = 4 * MM
    # identity rotation => local +Z == connector +Z == cable pull-out direction
    empty.matrix_world = Matrix.Translation((x * MM, 0.0, CUP_LEN * MM))
    empty["port"] = polarity
    empty["cable_direction"] = "+Z"
    bpy.context.collection.objects.link(empty)
    empty.parent = parent
    return empty


def parent_all(root: bpy.types.Object, objs: list[bpy.types.Object]) -> None:
    for o in objs:
        o.parent = root


# ---- connectors ------------------------------------------------------------------------
def build_common(name: str, kind: str, mats: dict) -> tuple[bpy.types.Object, list[bpy.types.Object], float]:
    root = bpy.data.objects.new(name, None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 10 * MM
    root["connector"] = "XT60"
    root["gender"] = kind
    bpy.context.collection.objects.link(root)
    pos_x = PIN_PITCH / 2 if kind == "male" else -PIN_PITCH / 2  # female is mirrored when mated
    cups = []
    for pol, x in (("pos", pos_x), ("neg", -pos_x)):
        cup = cylinder(f"solder_cup_{pol}", CUP_D / 2, -1.0, CUP_LEN, x, 0.0, mats["gold"])
        # solder slot: open half-pipe look
        slot = prism("slot", [(-CUP_D, 0.6), (CUP_D, 0.6), (CUP_D, CUP_D), (-CUP_D, CUP_D)], 0.6, CUP_LEN + 1, mats["gold"])
        slot.location.x = x * MM
        boolean_diff(cup, slot)
        shade_smooth_cylinders(cup)
        cups.append(cup)
    return root, cups, pos_x


def build_male(mats: dict) -> bpy.types.Object:
    root, cups, pos_x = build_common("xt60_male", "male", mats)
    body = prism("body", d_profile(BODY_W, BODY_H, CHAMFER), -BODY_L, 0.0, mats["nylon"])
    cavity = prism("cavity", d_profile(BODY_W - 2 * WALL, BODY_H - 2 * WALL, CHAMFER - WALL * 0.4), -BODY_L - 1, -BODY_L + SHROUD_DEPTH, mats["nylon"])
    boolean_diff(body, cavity)
    pins = []
    for pol, x in (("pos", pos_x), ("neg", -pos_x)):
        pin = cylinder(f"pin_{pol}", PIN_D / 2, -BODY_L + 1.5, -BODY_L + SHROUD_DEPTH, x, 0.0, mats["gold"])
        tip = cylinder(f"pin_tip_{pol}", PIN_D / 2 * 0.8, -BODY_L + 1.0, -BODY_L + 1.6, x, 0.0, mats["gold"])
        shade_smooth_cylinders(pin)
        shade_smooth_cylinders(tip)
        pins += [pin, tip]
    marks = polarity_marks(pos_x, mats)
    parent_all(root, [body, *pins, *cups, *marks])
    add_port("port_pos", "pos", pos_x, root)
    add_port("port_neg", "neg", -pos_x, root)
    return root


def build_female(mats: dict) -> bpy.types.Object:
    root, cups, pos_x = build_common("xt60_female", "female", mats)
    grip_l = BODY_L - FEMALE_FRONT_L
    grip = prism("body_grip", d_profile(BODY_W, BODY_H, CHAMFER), -grip_l, 0.0, mats["nylon"])
    insert = prism(
        "body_insert",
        d_profile(BODY_W - 2 * FEMALE_GAP, BODY_H - 2 * FEMALE_GAP, CHAMFER - FEMALE_GAP * 0.4),
        -BODY_L, -grip_l + 0.01, mats["nylon"],
    )
    sockets = []
    for pol, x in (("pos", pos_x), ("neg", -pos_x)):
        hole = cylinder("hole", PIN_D / 2 + 0.05, -BODY_L - 1, -BODY_L + 7.0, x, 0.0, mats["nylon"])
        boolean_diff(insert, hole)
        sleeve = cylinder(f"socket_{pol}", PIN_D / 2 + 0.05, -BODY_L + 0.8, -BODY_L + 7.2, x, 0.0, mats["gold"])
        bore = cylinder("bore", PIN_D / 2 - 0.35, -BODY_L, -BODY_L + 7.0, x, 0.0, mats["gold"])
        boolean_diff(sleeve, bore)
        shade_smooth_cylinders(sleeve)
        sockets.append(sleeve)
    marks = polarity_marks(pos_x, mats)
    parent_all(root, [grip, insert, *sockets, *cups, *marks])
    add_port("port_pos", "pos", pos_x, root)
    add_port("port_neg", "neg", -pos_x, root)
    return root


def polarity_marks(pos_x: float, mats: dict) -> list[bpy.types.Object]:
    """Small raised '+' and '-' marks on the rear part of the bottom (-Y) face."""
    t = 0.25  # emboss height
    y0 = -BODY_H / 2
    z = -3.5
    objs = []
    for (w, l), name in (((2.6, 0.6), "mark_plus_h"), ((0.6, 2.6), "mark_plus_v")):
        o = prism(name, [(-w / 2, y0 - t), (w / 2, y0 - t), (w / 2, y0), (-w / 2, y0)], z - l / 2, z + l / 2, mats["nylon"])
        o.location.x = pos_x * MM
        objs.append(o)
    o = prism("mark_minus", [(-1.3, y0 - t), (1.3, y0 - t), (1.3, y0), (-1.3, y0)], z - 0.3, z + 0.3, mats["nylon"])
    o.location.x = -pos_x * MM
    objs.append(o)
    return objs


def export(root: bpy.types.Object, path: str) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    stack = [root]
    while stack:
        o = stack.pop()
        o.select_set(True)
        stack.extend(o.children)
    kwargs = dict(
        filepath=path,
        export_format="GLB",
        use_selection=True,
        export_extras=True,
        export_yup=True,
        export_apply=True,
    )
    try:
        bpy.ops.export_scene.gltf(**kwargs)
    except TypeError:
        kwargs.pop("export_apply")
        bpy.ops.export_scene.gltf(**kwargs)
    print(f"[generate_xt60] wrote {path}")


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for kind, builder in (("male", build_male), ("female", build_female)):
        reset_scene()
        mats = {
            "nylon": make_material("xt60_nylon_yellow", (0.87, 0.50, 0.012), 0.0, 0.45),  # linear (~#F0BE14 sRGB)
            "gold": make_material("xt60_gold", (1.0, 0.76, 0.33), 1.0, 0.22),
        }
        root = builder(mats)
        export(root, os.path.join(args.out_dir, f"xt60_{kind}.glb"))


if __name__ == "__main__":
    main()

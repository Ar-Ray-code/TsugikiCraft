"""Blender CLI script: model XT30 (Amass XT30U) connectors (male / female) and export them as GLB.

Usage:
    blender --background --python src/assets_gen/generate_xt30.py [-- --out-dir assets]

Same conventions as generate_xt60.py (and src/core/geometry.py):
  * Modelled in Blender's Z-up frame, real millimetres, written in metres (glTF unit).
  * Connector local frame: mating face toward -Z, cable side (rear) toward +Z.
    X = pin pitch direction (width 10.2 mm), Y = height (5.2 mm), the D-cut chamfers are on +Y.
  * Empties `port_pos` / `port_neg` at the end of each solder cup; local +Z == cable pull-out.
    glTF extras {"port": "pos"|"neg", "cable_direction": "+Z"}.

Only the dimensions and builders differ from the XT60 generator; the mesh helpers are reused.
Dimensions follow the Amass XT30U-M / XT30U-F drawings (W 10.2, H 5.2, L 13.7 / 12.4,
2.0 mm bullet pins at 5.0 mm pitch, mated length ~20.1 mm).
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bpy  # noqa: E402
from mathutils import Matrix  # noqa: E402

from generate_xt60 import (  # noqa: E402
    MM,
    boolean_diff,
    cylinder,
    d_profile,
    make_material,
    parent_all,
    prism,
    reset_scene,
    shade_smooth_cylinders,
)
from generate_xt60 import export as _export  # noqa: E402

# ---- XT30 dimensions (mm) --------------------------------------------------------------
BODY_W = 10.2           # X
BODY_H = 5.2            # Y
MALE_L = 13.7           # Z (male housing length)
FEMALE_L = 12.4         # Z (female housing length)
CHAMFER = 1.6           # D-cut chamfer on the +Y corners
PIN_PITCH = 5.0         # centre distance between the two terminals
PIN_D = 2.0             # bullet pin diameter
CUP_D = 2.8             # solder cup outer diameter
CUP_LEN = 2.5           # solder cup protrusion behind the rear face
WALL = 0.8              # shroud wall thickness (male)
SHROUD_DEPTH = 7.0      # depth of the male shroud cavity
FEMALE_FRONT_L = 6.0    # length of the female insert part
FEMALE_GAP = 0.8        # female insert is smaller than the male shroud outer by this per side


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    here = os.path.dirname(os.path.abspath(__file__))
    default_out = os.path.normpath(os.path.join(here, "..", "..", "assets"))
    p = argparse.ArgumentParser(description="Generate XT30 GLB assets")
    p.add_argument("--out-dir", default=default_out)
    return p.parse_args(argv)


def add_port(name: str, polarity: str, x: float, parent: bpy.types.Object) -> bpy.types.Object:
    empty = bpy.data.objects.new(name, None)
    empty.empty_display_type = "ARROWS"
    empty.empty_display_size = 3 * MM
    empty.matrix_world = Matrix.Translation((x * MM, 0.0, CUP_LEN * MM))
    empty["port"] = polarity
    empty["cable_direction"] = "+Z"
    bpy.context.collection.objects.link(empty)
    empty.parent = parent
    return empty


def build_common(name: str, kind: str, mats: dict) -> tuple[bpy.types.Object, list[bpy.types.Object], float]:
    root = bpy.data.objects.new(name, None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 7 * MM
    root["connector"] = "XT30"
    root["gender"] = kind
    bpy.context.collection.objects.link(root)
    pos_x = PIN_PITCH / 2 if kind == "male" else -PIN_PITCH / 2  # female is mirrored when mated
    cups = []
    for pol, x in (("pos", pos_x), ("neg", -pos_x)):
        cup = cylinder(f"solder_cup_{pol}", CUP_D / 2, -1.0, CUP_LEN, x, 0.0, mats["gold"])
        slot = prism("slot", [(-CUP_D, 0.4), (CUP_D, 0.4), (CUP_D, CUP_D), (-CUP_D, CUP_D)], 0.5, CUP_LEN + 1, mats["gold"])
        slot.location.x = x * MM
        boolean_diff(cup, slot)
        shade_smooth_cylinders(cup)
        cups.append(cup)
    return root, cups, pos_x


def polarity_marks(pos_x: float, z: float, mats: dict) -> list[bpy.types.Object]:
    """Small raised '+' and '-' marks on the rear part of the bottom (-Y) face."""
    t = 0.2
    y0 = -BODY_H / 2
    objs = []
    for (w, l), name in (((1.8, 0.45), "mark_plus_h"), ((0.45, 1.8), "mark_plus_v")):
        o = prism(name, [(-w / 2, y0 - t), (w / 2, y0 - t), (w / 2, y0), (-w / 2, y0)], z - l / 2, z + l / 2, mats["nylon"])
        o.location.x = pos_x * MM
        objs.append(o)
    o = prism("mark_minus", [(-0.9, y0 - t), (0.9, y0 - t), (0.9, y0), (-0.9, y0)], z - 0.22, z + 0.22, mats["nylon"])
    o.location.x = -pos_x * MM
    objs.append(o)
    return objs


def build_male(mats: dict) -> bpy.types.Object:
    root, cups, pos_x = build_common("xt30_male", "male", mats)
    body = prism("body", d_profile(BODY_W, BODY_H, CHAMFER), -MALE_L, 0.0, mats["nylon"])
    cavity = prism("cavity", d_profile(BODY_W - 2 * WALL, BODY_H - 2 * WALL, CHAMFER - WALL * 0.4),
                   -MALE_L - 1, -MALE_L + SHROUD_DEPTH, mats["nylon"])
    boolean_diff(body, cavity)
    pins = []
    for pol, x in (("pos", pos_x), ("neg", -pos_x)):
        pin = cylinder(f"pin_{pol}", PIN_D / 2, -MALE_L + 1.2, -MALE_L + SHROUD_DEPTH, x, 0.0, mats["gold"])
        tip = cylinder(f"pin_tip_{pol}", PIN_D / 2 * 0.8, -MALE_L + 0.8, -MALE_L + 1.3, x, 0.0, mats["gold"])
        shade_smooth_cylinders(pin)
        shade_smooth_cylinders(tip)
        pins += [pin, tip]
    marks = polarity_marks(pos_x, -2.8, mats)
    parent_all(root, [body, *pins, *cups, *marks])
    add_port("port_pos", "pos", pos_x, root)
    add_port("port_neg", "neg", -pos_x, root)
    return root


def build_female(mats: dict) -> bpy.types.Object:
    root, cups, pos_x = build_common("xt30_female", "female", mats)
    grip_l = FEMALE_L - FEMALE_FRONT_L
    grip = prism("body_grip", d_profile(BODY_W, BODY_H, CHAMFER), -grip_l, 0.0, mats["nylon"])
    insert = prism(
        "body_insert",
        d_profile(BODY_W - 2 * FEMALE_GAP, BODY_H - 2 * FEMALE_GAP, CHAMFER - FEMALE_GAP * 0.4),
        -FEMALE_L, -grip_l + 0.01, mats["nylon"],
    )
    sockets = []
    for pol, x in (("pos", pos_x), ("neg", -pos_x)):
        hole = cylinder("hole", PIN_D / 2 + 0.05, -FEMALE_L - 1, -FEMALE_L + 5.5, x, 0.0, mats["nylon"])
        boolean_diff(insert, hole)
        sleeve = cylinder(f"socket_{pol}", PIN_D / 2 + 0.05, -FEMALE_L + 0.6, -FEMALE_L + 5.7, x, 0.0, mats["gold"])
        bore = cylinder("bore", PIN_D / 2 - 0.25, -FEMALE_L, -FEMALE_L + 5.5, x, 0.0, mats["gold"])
        boolean_diff(sleeve, bore)
        shade_smooth_cylinders(sleeve)
        sockets.append(sleeve)
    marks = polarity_marks(pos_x, -2.8, mats)
    parent_all(root, [grip, insert, *sockets, *cups, *marks])
    add_port("port_pos", "pos", pos_x, root)
    add_port("port_neg", "neg", -pos_x, root)
    return root


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for kind, builder in (("male", build_male), ("female", build_female)):
        reset_scene()
        mats = {
            "nylon": make_material("xt30_nylon_yellow", (0.87, 0.50, 0.012), 0.0, 0.45),
            "gold": make_material("xt30_gold", (1.0, 0.76, 0.33), 1.0, 0.22),
        }
        root = builder(mats)
        _export(root, os.path.join(args.out_dir, f"xt30_{kind}.glb"))


if __name__ == "__main__":
    main()

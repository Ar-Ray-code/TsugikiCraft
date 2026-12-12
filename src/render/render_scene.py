"""Blender CLI script: headless rendering of output/assembly.glb.

    blender --background --python src/render/render_scene.py -- \
        --input output/assembly.glb --output output/render.png --samples 64

* frames the whole scene automatically (bounding box -> camera distance)
* 3-point area lighting + soft world background + shadow catcher floor
* Cycles: GPU auto-detection (OPTIX > CUDA > HIP > ONEAPI > METAL), CPU fallback
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import bpy
from mathutils import Vector


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Render a GLB scene headlessly")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--resolution", type=int, nargs=2, default=(1280, 720))
    p.add_argument("--engine", default="CYCLES")
    p.add_argument("--device", default="AUTO", choices=["AUTO", "GPU", "CPU"])
    p.add_argument("--background-color", default="#E9ECEF")
    p.add_argument("--view", type=float, nargs=2, default=(38.0, 24.0), metavar=("AZIMUTH", "ELEVATION"),
                   help="camera azimuth/elevation in degrees")
    p.add_argument("--no-floor", action="store_true")
    p.add_argument("--hide-prefix", action="append", default=[],
                   help="hide objects whose name starts with this prefix (e.g. clamp/); repeatable")
    return p.parse_args(argv)


def srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hex_color(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(srgb_to_linear(int(h[i:i + 2], 16) / 255) for i in (0, 2, 4))


# ---------------------------------------------------------------- scene
def import_scene(path: str, hide_prefixes: list[str] = ()) -> list[bpy.types.Object]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=os.path.abspath(path))
    meshes = []
    for o in bpy.context.scene.objects:
        if o.type != "MESH":
            continue
        if any(o.name.startswith(pfx) for pfx in hide_prefixes):
            o.hide_render = True
            o.hide_viewport = True
            continue
        meshes.append(o)
    if not meshes:
        raise SystemExit(f"no mesh objects in {path}")
    for o in meshes:  # smooth cables & sleeves, keep connector hard edges via auto-smooth-ish angle
        if o.name.startswith(("cable_", "heat_shrink/")):
            for poly in o.data.polygons:
                poly.use_smooth = True
    return meshes


def world_bbox(objs: list[bpy.types.Object]) -> tuple[Vector, Vector]:
    lo = Vector((math.inf,) * 3)
    hi = Vector((-math.inf,) * 3)
    for o in objs:
        for corner in o.bound_box:
            w = o.matrix_world @ Vector(corner)
            lo = Vector(map(min, lo, w))
            hi = Vector(map(max, hi, w))
    return lo, hi


def look_at(obj: bpy.types.Object, target: Vector) -> None:
    direction = target - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def setup_camera(lo: Vector, hi: Vector, res: tuple[int, int], az: float, el: float, margin: float = 1.08) -> bpy.types.Object:
    """Place the camera on a view direction (azimuth/elevation) at the smallest distance where all
    8 bounding-box corners project inside the frame."""
    scene = bpy.context.scene
    cam_data = bpy.data.cameras.new("camera")
    cam_data.lens = 50
    cam_data.sensor_fit = "AUTO"
    cam = bpy.data.objects.new("camera", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    center = (lo + hi) / 2
    a, e = math.radians(az), math.radians(el)
    direction = Vector((math.cos(e) * math.sin(a), -math.cos(e) * math.cos(a), math.sin(e)))  # front-right-above
    cam.location = center + direction
    look_at(cam, center)
    rot = cam.rotation_euler.to_matrix()
    right, up, back = rot.col[0], rot.col[1], rot.col[2]
    # AUTO sensor fit: sensor_width spans the larger image dimension
    half_big = math.atan(cam_data.sensor_width / 2 / cam_data.lens)
    aspect = res[0] / res[1]
    if aspect >= 1:
        tan_x, tan_y = math.tan(half_big), math.tan(half_big) / aspect
    else:
        tan_x, tan_y = math.tan(half_big) * aspect, math.tan(half_big)
    dist = 0.0
    for corner in [Vector((x, y, z)) for x in (lo.x, hi.x) for y in (lo.y, hi.y) for z in (lo.z, hi.z)]:
        v = corner - center
        depth_offset = v.dot(back)  # >0 means closer to the camera
        dist = max(dist, depth_offset + abs(v.dot(right)) / tan_x, depth_offset + abs(v.dot(up)) / tan_y)
    dist *= margin
    cam.location = center + back * dist
    cam_data.clip_start = dist / 1000
    cam_data.clip_end = dist * 100
    return cam


def add_area_light(name: str, loc: Vector, target: Vector, energy: float, size: float, color=(1, 1, 1)) -> None:
    data = bpy.data.lights.new(name, "AREA")
    data.energy = energy
    data.size = size
    data.color = color
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = loc
    look_at(obj, target)


def setup_lights(lo: Vector, hi: Vector, cam: bpy.types.Object) -> None:
    center = (lo + hi) / 2
    r = max((hi - lo).length / 2, 1e-4)
    to_cam = (cam.location - center).normalized()
    side = to_cam.cross(Vector((0, 0, 1))).normalized()
    up = Vector((0, 0, 1))
    # watts scale with distance^2 (scene is in metres and tiny)
    d = 3.0 * r
    k = d * d
    add_area_light("key", center + (to_cam - side * 0.9 + up * 0.9).normalized() * d, center, 32 * k, 1.5 * r)
    add_area_light("fill", center + (to_cam + side * 1.2 + up * 0.2).normalized() * d, center, 14 * k, 2.5 * r, (0.92, 0.96, 1.0))
    add_area_light("rim", center + (-to_cam + up * 1.1).normalized() * d, center, 35 * k, 1.2 * r, (1.0, 0.97, 0.92))


def setup_world(color: tuple[float, float, float], light_strength: float = 0.45) -> None:
    """Camera rays see the exact background colour; other rays get a dimmer ambient of the same hue."""
    world = bpy.data.worlds.new("world")
    bpy.context.scene.world = world
    if bpy.app.version < (5, 0, 0):
        world.use_nodes = True
    nt = world.node_tree
    out = next(n for n in nt.nodes if n.type == "OUTPUT_WORLD")
    for n in [n for n in nt.nodes if n.type != "OUTPUT_WORLD"]:
        nt.nodes.remove(n)
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs[0].default_value = (*color, 1.0)
    bg_cam.inputs[1].default_value = 1.0
    bg_amb = nt.nodes.new("ShaderNodeBackground")
    bg_amb.inputs[0].default_value = (*color, 1.0)
    bg_amb.inputs[1].default_value = light_strength
    path = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(path.outputs["Is Camera Ray"], mix.inputs[0])
    nt.links.new(bg_amb.outputs[0], mix.inputs[1])
    nt.links.new(bg_cam.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])


def add_floor(lo: Vector, hi: Vector, color: tuple[float, float, float]) -> None:
    size = (hi - lo).length * 6
    bpy.ops.mesh.primitive_plane_add(size=size, location=((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z - (hi - lo).length * 0.02))
    floor = bpy.context.active_object
    floor.name = "floor"
    mat = bpy.data.materials.new("floor")
    if bpy.app.version < (5, 0, 0):
        mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.8
    floor.data.materials.append(mat)
    floor.is_shadow_catcher = True  # Cycles: only the shadows are visible, background colour stays uniform


# ---------------------------------------------------------------- render settings
def set_engine(name: str) -> str:
    scene = bpy.context.scene
    wanted = {"EEVEE": ["BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"], "BLENDER_EEVEE": ["BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"],
              "BLENDER_EEVEE_NEXT": ["BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"]}.get(name, [name])
    for eng in wanted:
        try:
            scene.render.engine = eng
            return eng
        except TypeError as exc:
            last = exc
    raise SystemExit(f"cannot set engine {name}: {last}")


def setup_cycles_device(mode: str) -> str:
    scene = bpy.context.scene
    if mode == "CPU":
        scene.cycles.device = "CPU"
        return "CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except KeyError:
        scene.cycles.device = "CPU"
        return "CPU (cycles prefs unavailable)"
    # compute_device_type is a dynamic enum (enum_items can be empty), so just try each backend
    for backend in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
        try:
            prefs.compute_device_type = backend
            prefs.refresh_devices()
        except Exception:  # noqa: BLE001
            continue
        try:
            gpus = [d for d in prefs.get_devices_for_type(backend) if d.type == backend]
        except Exception:  # noqa: BLE001
            gpus = [d for d in prefs.devices if d.type == backend]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == backend
            scene.cycles.device = "GPU"
            return f"GPU ({backend}: {', '.join(d.name for d in gpus)})"
    if mode == "GPU":
        print("[render_scene] WARNING: no GPU found, falling back to CPU")
    try:
        prefs.compute_device_type = "NONE"
    except TypeError:
        pass
    scene.cycles.device = "CPU"
    return "CPU"


def configure(args: argparse.Namespace) -> str:
    scene = bpy.context.scene
    engine = set_engine(args.engine.upper())
    scene.render.resolution_x, scene.render.resolution_y = args.resolution
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    # "Standard" keeps the configured background / cable colours exact (AgX desaturates them)
    try:
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
    except TypeError:
        pass
    device = "-"
    if engine == "CYCLES":
        device = setup_cycles_device(args.device)
        scene.cycles.samples = args.samples
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.max_bounces = 6
        try:
            scene.cycles.use_denoising = True
        except AttributeError:
            pass
    elif engine.startswith("BLENDER_EEVEE"):
        try:
            scene.eevee.taa_render_samples = args.samples
        except AttributeError:
            pass
    return f"{engine} / {device}"


def main() -> None:
    args = parse_args()
    meshes = import_scene(args.input, args.hide_prefix)
    lo, hi = world_bbox(meshes)
    bg = hex_color(args.background_color)
    setup_world(bg)
    cam = setup_camera(lo, hi, tuple(args.resolution), *args.view)
    setup_lights(lo, hi, cam)
    if not args.no_floor:
        add_floor(lo, hi, bg)
    info = configure(args)
    out = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    bpy.context.scene.render.filepath = out
    print(f"[render_scene] {len(meshes)} meshes, bbox {tuple(round(v * 1000, 1) for v in (hi - lo))} mm, {info}, "
          f"{args.resolution[0]}x{args.resolution[1]} @ {args.samples} spp")
    bpy.ops.render.render(write_still=True)
    print(f"[render_scene] wrote {out}")


if __name__ == "__main__":
    main()

# TsugikiCraft

TsugikiCraft is a CLI-only 3D cable routing tool. It routes cables between two arbitrarily placed connectors (`.glb`) and, in one run:

* honours the minimum bend radius and clearance
* measures the cable lengths
* checks interference with FCL
* exports a glTF assembly and a JSON report
* renders an image headlessly with Blender

The MVP targets a red (+) / black (−) wire pair between two **XT60** or two **XT30** connectors.

The pair can be routed **separately** (two independent wires) or **bundled**. In bundle mode the pair is treated as one abstract cable: a single bundle centreline is routed and the wires follow it at the connector pin pitch.

## Requirements

* Python 3.11+ and [uv](https://docs.astral.sh/uv/)
* Blender 4.x / 5.x (tested with 5.2 LTS). It is only needed for generating the connector assets and for rendering.
  * Blender lookup order:
    1. `render.blender` in the recipe
    2. `$BLENDER`
    3. `blender` on `PATH`
    4. `~/opt/blender-*/blender`

```bash
uv sync
```

## Quick start

```bash
# 1. generate the XT60 connector models (assets/xt60_male.glb, assets/xt60_female.glb)
blender --background --python src/assets_gen/generate_xt60.py

# 2. route + verify -> examples/001/output/assembly.glb, report.json
uv run python -m src.cli build  --config examples/001/recipe.yaml

# 3. render -> examples/001/output/render.png (runs build first if the output is missing/stale)
uv run python -m src.cli render --config examples/001/recipe.yaml

# bundled variant of the same harness
uv run python -m src.cli build  --config examples/002/recipe.yaml

# XT30 harness (generate assets/xt30_male.glb, assets/xt30_female.glb first)
blender --background --python src/assets_gen/generate_xt30.py
uv run python -m src.cli build  --config examples/004/recipe.yaml
```

The renderer can also be called directly:

```bash
blender --background --python src/render/render_scene.py -- \
  --input examples/001/output/assembly.glb --output examples/001/output/render.png --samples 64
```

Other commands and options:

* `build --strict`: exit code 1 when any check fails
* `render --rebuild --samples N --output PATH`
* `assets [--connector xt60|xt30]`: runs the Blender generators (default: both XT60 and XT30)
* `uv run pytest`: unit tests

## Examples (recipes)

| Recipe | Description |
| --- | --- |
| [`examples/001`](examples/001/recipe.yaml) | XT60 male → XT60 female, 12 AWG red/black wires routed **separately** |
| [`examples/002`](examples/002/recipe.yaml) | Same harness with the pair routed as **one bundled cable** |
| [`examples/003`](examples/003/recipe.yaml) | 002 routed like panel wiring through **four fixed corner points**. The harness runs in straight lines along x / y / z, turns **90°** only at each fixed point, and **two clamps sandwich each point** (one on each leg) |
| [`examples/004`](examples/004/recipe.yaml) | XT30 male → XT30 female, 16 AWG red/black wires (OD 2.6 mm, R_min 13 mm) routed **separately**, with insulating **heat-shrink sleeves** over both solder joints |
| [`examples/005`](examples/005/recipe.yaml) | Same XT30 harness (with heat-shrink sleeves) routed as **one bundled cable** (pitch 5.0 mm) |

Relative paths in a recipe (`model`, `output.dir`) are resolved against the recipe file's directory, so every example writes to its own `output/` folder. Generated files (`assets/*.glb`, `output/`) are not tracked.

## Recipe format

```yaml
connectors:                       # exactly two
  - id: xt60_a
    model: ../../assets/xt60_male.glb
    position_mm: [0, 0, 0]
    rotation_deg: [0, 0, 0]       # extrinsic X, Y, Z Euler angles
    # pos_port: port_pos  neg_port: port_neg  unit_scale: 1000  up_axis: auto
  - id: xt60_b
    model: ../../assets/xt60_female.glb
    position_mm: [120, 60, 40]
    rotation_deg: [0, 90, 45]

cable:
  wire_awg: 12
  outer_diameter_mm: 4.5
  min_bend_radius_mm: 22.5
  min_clearance_mm: 3.0
  tangent_length_mm: 30.0         # straight section kept at each connector root
  root_allowance_mm: 2.0          # excluded from the connector interference check (solder joint)
  # pair_clearance_mm: 3.0        # default: min(min_clearance, gap given by the pin pitch)
  colors: {pos: "#D92323", neg: "#222222"}
  heat_shrink:                    # optional insulating sleeves over each solder joint (visual only)
    enabled: false                # true -> adds heat_shrink/<connector>_<pos|neg> meshes
    length_mm: 10.0               # total recovered length
    over_connector_mm: 2.5        # length covering the solder cup behind the port
    # cup_diameter_mm: 2.8        # solder cup OD (default: wire OD)
    wall_mm: 0.3                  # recovered wall thickness
    colors: {pos: "#A51515", neg: "#141414"}
    # connectors: [xt30_a]        # subset of connector ids (default: all)
  bundle:
    enabled: false                # true -> route the pair as one cable
    # outer_diameter_mm: 11.7     # default: pin pitch + wire OD
    # min_bend_radius_mm: 26.1    # default: wire limit + pitch/2
    render_as: wires              # wires | single (one sheath tube)
    color: "#2B2B2B"              # sheath colour (render_as: single)
  waypoints:                      # optional fixed routing points (requires bundle.enabled)
    # kind: corner (panel wiring): straight legs between points, turn only at each point
    - id: fix_1
      kind: corner
      position_mm: [0, 0, 150]    # first corner must lie on the first connector's pull-out line
      turn: {axis: y, deg: 90}    # optional check; required on the last corner
      # clamps: 2  clamp_width_mm: 5  clamp_offset_mm: 3   (defaults: one clamp on each leg)
    # kind: pass (default): the cable passes through the point
    - id: clamp_1
      kind: pass
      position_mm: [0, 0, 85]
      turn: {axis: y, deg: 90}    # heading = previous heading rotated about a world axis
      # direction: [0, 0, 1]      # ...or an explicit axis (sign automatic); omit both for a free tangent
      hold_length_mm: 30          # optional straight hold through the point, needs turn or direction
      clamps: 2                   # 0 | 1 (centred) | 2 (one at each end of the hold); visual only
      clamp_width_mm: 5
  corner_style: fillet            # pass waypoints: spline (default) | fillet between known headings
  # corner_radius_mm: 30          # corner / fillet radius (default: bundle bend limit x 1.02)
  # join_clamps: 2                # clamps at the implicit join corner (default: as the last corner)
  optimize: true

obstacles: []                     # enclosures etc. (.stl/.obj in mm Z-up, .glb/.gltf in m Y-up)

render: {resolution: [1280, 720], samples: 64, engine: CYCLES, device: AUTO, background: "#E9ECEF"}
output: {dir: output, show_clamps: true}   # show_clamps: false (or --hide-clamps) leaves clamps out
```

## Conventions

| Item | Convention |
| --- | --- |
| World frame | Right-handed, **Z-up, millimetres** (CAD / Blender) |
| Model files | glTF files are standard glTF 2.0 (Y-up, metres) and are converted on load. STL/OBJ are assumed to be mm and Z-up; override with `unit_scale` / `up_axis` |
| Ports | Empty nodes `port_pos` / `port_neg`. Their **local +Z (Blender) is the cable pull-out direction**; after glTF export this is the node's local +Y. glTF extras: `{"port": "pos", "cable_direction": "+Z"}` |
| XT60 model | Mating face toward −Z, cable side toward +Z, pins along X (pitch 7.2 mm), D-cut chamfers on +Y. Body 15.5 × 8.1 × 16.0 mm |
| XT30 model | Same frame as XT60 (Amass XT30U). Pins Ø2.0 mm along X (pitch 5.0 mm), body 10.2 × 5.2 mm, length 13.7 mm (male) / 12.4 mm (female) |

A downloaded XT60 / XT30 model (e.g. from GrabCAD) can replace the generated one if it has the same two port nodes.

## How it works

1. **Ports**: `trimesh` reads the glTF scene graph. The recipe placement and the Y-up → Z-up conversion give the world-space port frames.
2. **Path**: each centreline is `port → straight (tangent_length) → clamped cubic B-spline → straight → port`. The first and last control legs follow the pull-out vectors, so the path is tangent-continuous.
   * Stage 1: a cubic Bezier. `scipy.optimize` (L-BFGS-B) tunes the two handle lengths.
   * Stage 2: exact knot insertion gives a 6-point B-spline. The interior control points are also freed. This stage is started from the stage-1 optimum and from the initial guess, and the best feasible result is kept.
   * The objective is length plus penalties for bend radius below the limit, cable–cable distance and cable–connector/obstacle distance (with a safety margin).
3. **Bend radius**: κ = |r′×r″| / |r′|³ on 400 samples; R_min = 1 / max κ.
4. **Length**: arc length via `scipy.integrate.quad` over each knot span, plus the straight roots.
5. **Mesh**: a circular section (shapely) is swept along rotation-minimising frames into a watertight tube. Colours are sRGB hex values converted to linear glTF factors.
6. **Verification** (FCL via `trimesh.collision`):
   * Interference: checked on the full cable except `root_allowance_mm` at each port.
   * Clearance: checked outside the straight roots.
   * +/− pair clearance: defaults to `min(min_clearance, pitch gap)`. For XT60 the pitch gap is 7.2 − 4.5 = 2.70 mm, so the roots cannot reach 3.0 mm. This rule is written to the report.
7. **Report** (`report.json`) contains:
   * lengths and minimum bend radius (with its position along the cable)
   * per-pair interference, distance and clearance
   * the optimiser log
   * warnings

### Bundle mode

* The bundle "port" is the midpoint of the two wire ports, pointing along the mean pull-out direction.
* One centreline is routed. By default the envelope diameter is pitch + OD and the bend limit is wire limit + pitch/2.
* Each wire is placed at its pin offset in rotation-minimising frames. The twist between the two connector orientations is spread over the free section, so the roots stay straight and the wires keep a constant pitch.
* If the twist makes a wire bend tighter than `min_bend_radius_mm`, the bundle is re-routed with a stricter radius.
* The report adds a `bundle` section: length, bend radius, twist and envelope. The bundle envelope is also checked against the connectors.
* `render_as: single` exports one sheath tube instead of two wires.

### Corner points (panel / duct wiring)

With `kind: corner`, the fixed points are the **corners of a straight-line route**:

```text
port A ── straight ──> fix_1 ── straight ──> fix_2 ... fix_n ── straight ──> (join) ── straight ──> port B
```

* The harness runs in straight lines between the points and changes direction **only at a fixed point**. Each corner is rounded with a circular arc at the bend-radius limit (`corner_radius_mm`, default: bundle limit × 1.02).
* **Two clamps sandwich each fixed point**, one on the incoming leg and one on the outgoing leg, just outside the bend (`clamp_offset_mm`).
* The first corner must lie on the first connector's pull-out line.
* `turn` on a corner is checked against the next corner. On the last corner `turn` is required, because it sets the heading of the last leg.
* That last leg is joined to the second connector's pull-out line by one implicit corner. In example 003 this is a 45° join into the rotated XT60. The join corner is clamped like the others. It takes the clamp width and offset from the last corner, and `cable.join_clamps: 0|1|2` overrides the count.
* Nothing is optimised; the geometry is fully determined by the points and the radius.
* Every leg must be long enough for the bends, the straight connector roots and the clamps. Otherwise the build stops with an error that names the leg.
* The +/− twist between the two connector orientations is applied only on straight legs, never inside a bend.
* The report lists for each corner:
  * the cable-to-clamp position error and axis error on both legs
  * the heading change
  * the fillet tangent length
  * the corner cut (the distance between the fixed point and the arc)

### Pass-through waypoints

With `kind: pass` (the default), the cable passes through the given points, in order from the first connector. Typical uses are cable ties and single clamps.

* Every waypoint fixes a **position**.
* `direction` additionally fixes the cable **axis** at that point. The travel sign is chosen automatically.
* `turn: {axis: x|y|z, deg: 90}` sets the heading to the previous heading rotated about a world axis. The previous heading is the start pull-out direction or the previous waypoint's heading. The travel sign is then fixed, which gives orthogonal panel-style routing such as +Z → +X → +Y → −Z → −X. `turn` needs a defined previous heading.
* `hold_length_mm` keeps the cable straight over a clamp width centred on the point.
* Waypoints without a direction get a free tangent, chosen by the optimiser.
* The centreline becomes a chain of B-spline segments, one between each pair of consecutive points, and is tangent-continuous at every waypoint. Handle lengths, free tangents and the interior control points of every segment are optimised together. The objective is the same as before: length, bend radius and obstacle clearance.
* The report lists for each waypoint:
  * position error (tolerance 0.05 mm)
  * axis error (tolerance 1°)
  * the arc length at which the cable passes it
  * the heading change from the previous point
* Leave enough room for every turn. Each leg of a 90° corner must be at least the bundle bend radius plus half of both clamp widths, otherwise the bend-radius check fails.
* `corner_style: fillet` makes every gap between two known headings exact: a straight line, a circular arc at the bend-radius limit, then another straight line. Such a gap has no optimisation and wire-like straight runs. It falls back to the spline when the two heading lines are not coplanar, do not meet, or leave no room for the radius. Gaps next to free tangents are always splines.
* **Clamps**:
  * Pass waypoints: `clamps: 1` puts a ring at the point (default). `clamps: 2` puts one ring at each end of the `hold_length_mm` straight section.
  * Corner waypoints: by default there is one clamp on each leg around the corner. `clamps: 1` keeps only the outgoing leg's clamp.
  * Clamps are **visual only**: they are added after routing and verification, and never take part in the optimiser or in the FCL checks.
  * To hide them, set `output.show_clamps: false` or use `build --hide-clamps` (not written to `assembly.glb`). `render --hide-clamps` keeps them in the GLB but does not render them.
* The assembly gets a `waypoint/<id>` frame node per point and grey `clamp/<id>[_a|_b]` rings.

Waypoints currently constrain the bundle centreline, so they require `bundle.enabled: true`. `corner` and `pass` waypoints cannot be mixed in one recipe.

### Example results

| | 001 separate | 002 bundle |
| --- | --- | --- |
| red (+) length / R_min | 313.1 mm / 23.0 mm | 317.4 mm / 24.4 mm |
| black (−) length / R_min | 317.0 mm / 23.0 mm | 337.0 mm / 28.2 mm |
| bundle length / R_min | – | 327.2 mm / 26.7 mm (twist −80°) |
| interference / clearance | none / OK | none / OK |

Example 003 (four fixed corner points, 2 clamps sandwiching each point):

* route: +Z → fix_1 → +X → fix_2 → +Y → fix_3 → −Z → fix_4 → −X → 45° join → xt60_b
* bundle 834.4 mm (about 2.6× the 327 mm of 002), R_min 26.6 mm
* red 816.2 mm (R_min 23.1 mm), black 852.7 mm (R_min 27.4 mm)
* every corner turns exactly 90.0°; the cable meets every clamp with 0.000 mm position error and 0.00° axis error
* status OK
* builds in about 1 s (no optimisation)

XT30 examples (16 AWG, OD 2.6 mm, R_min ≥ 13 mm, clearance ≥ 2 mm):

| | 004 separate | 005 bundle |
| --- | --- | --- |
| red (+) length / R_min | 199.3 mm / 13.3 mm | 204.9 mm / 14.0 mm |
| black (−) length / R_min | 202.9 mm / 13.3 mm | 216.9 mm / 16.5 mm |
| bundle length / R_min | – | 210.8 mm / 15.9 mm (twist −99°) |
| interference / clearance | none / OK | none / OK |

## Remote builds (more CPU / GPU rendering)

Optimisation is CPU-bound and Cycles is much faster on a CUDA/OptiX GPU. `tools/remote_build.sh` syncs the sources to another machine over SSH, runs build (and render), and copies `output/` back:

```bash
tools/remote_build.sh user@workstation examples/003/recipe.yaml --render
```

The remote machine needs `tar`, `uv` and Blender. The renderer auto-detects OptiX / CUDA / HIP / oneAPI / Metal and otherwise falls back to the CPU.

## Obstacles

`obstacles` (for example an enclosure exported from a CAD tool) are used in three places:

* in the optimiser penalty, as surface samples
* in the FCL checks
* in `assembly.glb`

Limitation: the optimiser keeps cables away from obstacle **surfaces**. A path that starts fully inside a closed volume is not pushed out by the penalty, but FCL still reports the interference.

## Layout

```text
src/
  assets_gen/generate_xt60.py   Blender: XT60 modelling + GLB export (port empties)
  assets_gen/generate_xt30.py   Blender: XT30 modelling (reuses the XT60 mesh helpers)
  core/schema.py                Pydantic recipe schema
  core/geometry.py              model loading, unit/axis conventions, port frames
  core/router.py                path generation, optimisation, curvature, length
  core/bundle.py                bundle mode (one abstract cable -> wires)
  core/waypoints.py             pass-through waypoints (chained segments)
  core/corners.py               corner points (straight legs + fillets, panel wiring)
  core/mesh_builder.py          tube sweep, materials, glTF assembly
  core/heat_shrink.py           heat-shrink sleeves over solder joints (visual only)
  core/collision.py             FCL interference / clearance
  core/pipeline.py              build: recipe -> assembly.glb + report.json
  render/render_scene.py        Blender: auto framing, 3-point light, GPU/CPU Cycles
  cli.py                        Typer CLI (build / render / assets)
tools/remote_build.sh           build / render on another machine over SSH
examples/00N/recipe.yaml        recipes
tests/                          pytest
```

## License

[Apache License 2.0](LICENSE)

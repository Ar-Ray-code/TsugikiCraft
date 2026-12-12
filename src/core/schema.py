"""Pydantic schema of the declarative routing configuration (YAML)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Vec3 = tuple[float, float, float]
_HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PlacedModel(_Strict):
    """A 3D model placed in the world (Z-up, mm)."""

    id: str = Field(pattern=r"^[A-Za-z0-9_\-]+$")
    model: Path
    position_mm: Vec3 = (0.0, 0.0, 0.0)
    rotation_deg: Vec3 = Field((0.0, 0.0, 0.0), description="extrinsic XYZ Euler angles in degrees")
    unit_scale: float | None = Field(
        None, gt=0, description="model units -> mm. Default: 1000 for .glb/.gltf (metres), 1 for .stl/.obj (mm)"
    )
    up_axis: Literal["auto", "y", "z"] = Field(
        "auto", description="'y' converts a Y-up model (glTF) to the Z-up world. auto: y for glTF, z otherwise"
    )

    def resolved_scale(self) -> float:
        if self.unit_scale is not None:
            return self.unit_scale
        return 1000.0 if self.model.suffix.lower() in (".glb", ".gltf") else 1.0

    def resolved_up(self) -> str:
        if self.up_axis != "auto":
            return self.up_axis
        return "y" if self.model.suffix.lower() in (".glb", ".gltf") else "z"


class Connector(PlacedModel):
    pos_port: str = "port_pos"
    neg_port: str = "port_neg"


class Obstacle(PlacedModel):
    """Enclosure or other geometry that the cables must avoid (future SolidCraft integration)."""


class CableColors(_Strict):
    pos: str = "#D92323"
    neg: str = "#222222"

    @field_validator("pos", "neg")
    @classmethod
    def _hex(cls, v: str) -> str:
        if not _HEX.match(v):
            raise ValueError(f"color must be #RRGGBB, got {v!r}")
        return v


class Bundle(_Strict):
    """Treat the +/- pair as one abstract cable (e.g. a flat twin / sheathed pair).

    One centreline is routed for the bundle; the individual wires follow it at their pin offsets
    (with the twist between both connector orientations spread over the free section)."""

    enabled: bool = False
    outer_diameter_mm: float | None = Field(
        None, gt=0, description="envelope diameter used for routing/clearance. Default: pin pitch + wire OD")
    min_bend_radius_mm: float | None = Field(
        None, gt=0, description="bend radius limit of the bundle centreline. Default: wire limit + pitch/2 "
                                "(keeps the inner wire above min_bend_radius_mm)")
    render_as: Literal["wires", "single"] = Field(
        "wires", description="wires: two coloured wires along the bundle; single: one sheath tube")
    color: str = "#2B2B2B"

    @field_validator("color")
    @classmethod
    def _hex(cls, v: str) -> str:
        if not _HEX.match(v):
            raise ValueError(f"color must be #RRGGBB, got {v!r}")
        return v


class Turn(_Strict):
    """Heading change at a waypoint: the previous heading rotated about a world axis."""

    axis: Literal["x", "y", "z"]
    deg: float = Field(90.0, description="right-handed rotation angle about the world axis")


class Waypoint(_Strict):
    """A fixed routing point.

    kind: pass   -> the cable passes through the point (optionally with a fixed axis / straight hold).
    kind: corner -> the point is a CORNER of a straight-line route: the cable runs straight between
                    corners and turns only here (filleted with the bend radius). By default two
                    clamps hold the incoming and outgoing legs on either side of the corner."""

    id: str = Field(pattern=r"^[A-Za-z0-9_\-]+$")
    kind: Literal["pass", "corner"] = "pass"
    position_mm: Vec3
    direction: Vec3 | None = Field(
        None, description="optional axis the cable must follow at the point (sign chosen automatically); "
                          "omitted = free tangent chosen by the optimiser")
    turn: Turn | None = Field(
        None, description="heading at this point = previous heading (start pull-out direction or previous "
                          "waypoint) rotated about a world axis; the travel sign is fixed")
    hold_length_mm: float = Field(0.0, ge=0, description="straight length held through the point (clamp width)")
    clamps: Literal[0, 1, 2] | None = Field(
        None, description="clamp rings (visual only, never collision-checked). pass: 1 = centred (default), "
                          "2 = one at each end of the straight hold. corner: 2 = one on each leg around the "
                          "corner (default), 1 = outgoing leg only")
    clamp_width_mm: float = Field(5.0, gt=0)
    clamp_offset_mm: float = Field(3.0, ge=0, description="corner: gap between the end of the bend and the clamp")

    def clamp_count(self) -> int:
        return self.clamps if self.clamps is not None else (2 if self.kind == "corner" else 1)

    @model_validator(mode="after")
    def _check(self) -> "Waypoint":
        if self.direction is not None and sum(v * v for v in self.direction) < 1e-12:
            raise ValueError(f"waypoint {self.id}: direction must be non-zero")
        if self.direction is not None and self.turn is not None:
            raise ValueError(f"waypoint {self.id}: use either direction or turn, not both")
        if self.hold_length_mm > 0 and self.direction is None and self.turn is None:
            raise ValueError(f"waypoint {self.id}: hold_length_mm requires a direction or turn")
        if self.kind == "corner" and (self.direction is not None or self.hold_length_mm > 0):
            raise ValueError(f"waypoint {self.id}: corner points take their legs from the neighbouring points; "
                             f"use turn (optional check / required on the last corner), not direction or hold_length_mm")
        if self.kind == "pass" and self.clamps == 2 and self.hold_length_mm < 2 * self.clamp_width_mm:
            raise ValueError(f"waypoint {self.id}: clamps: 2 needs hold_length_mm >= 2 x clamp_width_mm "
                             f"({2 * self.clamp_width_mm} mm)")
        return self


class HeatShrinkColors(CableColors):
    pos: str = "#A51515"
    neg: str = "#141414"


class HeatShrink(_Strict):
    """Insulating heat-shrink sleeve over each solder joint (connector solder cup + wire end).

    The sleeve starts `over_connector_mm` behind the port (covering the solder cup, toward the
    connector) and follows the wire for the rest of `length_mm`. Visual only: added after routing and
    verification, never part of the optimiser or the FCL checks."""

    enabled: bool = False
    length_mm: float = Field(10.0, gt=0, description="total sleeve length (recovered)")
    over_connector_mm: float = Field(2.5, ge=0, description="part covering the solder cup, behind the port")
    cup_diameter_mm: float | None = Field(
        None, gt=0, description="diameter of the solder cup the sleeve shrinks onto. Default: wire OD")
    wall_mm: float = Field(0.3, gt=0, description="recovered wall thickness")
    colors: HeatShrinkColors = HeatShrinkColors()
    connectors: list[str] | None = Field(None, description="connector ids to sleeve (default: all)")

    @model_validator(mode="after")
    def _check(self) -> "HeatShrink":
        if self.over_connector_mm >= self.length_mm:
            raise ValueError("heat_shrink.over_connector_mm must be smaller than length_mm")
        return self


class Cable(_Strict):
    wire_awg: int = Field(12, ge=0, le=40)
    outer_diameter_mm: float = Field(gt=0)
    min_bend_radius_mm: float = Field(gt=0)
    min_clearance_mm: float = Field(0.0, ge=0)
    tangent_length_mm: float = Field(gt=0)
    root_allowance_mm: float = Field(
        2.0, ge=0, description="cable length at each port excluded from the connector interference check"
    )
    pair_clearance_mm: float | None = Field(
        None, ge=0,
        description="required gap between the + and - wires of the pair. Default: min(min_clearance_mm, "
                    "gap given by the connector pin pitch), because the pitch fixes the gap at the roots",
    )
    colors: CableColors = CableColors()
    bundle: Bundle = Bundle()
    heat_shrink: HeatShrink = HeatShrink()
    waypoints: list[Waypoint] = Field([], description="fixed routing points, in order from the first connector")
    corner_style: Literal["spline", "fillet"] = Field(
        "spline", description="waypoint routing: 'fillet' makes every gap between two known headings an exact "
                              "straight -> arc -> straight (falls back to spline where that is impossible)")
    corner_radius_mm: float | None = Field(None, gt=0, description="fillet radius (default: bundle bend limit x 1.02)")
    join_clamps: Literal[0, 1, 2] | None = Field(
        None, description="corner routing: clamps at the implicit join corner into the second connector "
                          "(default: same as the last corner; width / offset are taken from it)")
    optimize: bool = True


class Render(_Strict):
    resolution: tuple[int, int] = (1280, 720)
    samples: int = Field(64, ge=1)
    engine: Literal["CYCLES", "BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "EEVEE", "WORKBENCH"] = "CYCLES"
    device: Literal["AUTO", "GPU", "CPU"] = "AUTO"
    background: str = "#E9ECEF"
    blender: str | None = Field(None, description="Blender executable (default: $BLENDER or 'blender' on PATH)")


class Output(_Strict):
    dir: Path = Path("output")
    show_clamps: bool = Field(True, description="include clamp rings in assembly.glb / render "
                                                "(CLI: --hide-clamps overrides)")


class Config(_Strict):
    connectors: list[Connector] = Field(min_length=2, max_length=2)
    cable: Cable
    obstacles: list[Obstacle] = []
    render: Render = Render()
    output: Output = Output()

    @model_validator(mode="after")
    def _unique_ids(self) -> "Config":
        ids = [c.id for c in self.connectors] + [o.id for o in self.obstacles]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate ids: {ids}")
        hs = self.cable.heat_shrink.connectors
        unknown = sorted(set(hs or []) - {c.id for c in self.connectors})
        if unknown:
            raise ValueError(f"cable.heat_shrink.connectors: unknown connector id(s) {unknown}")
        if self.cable.waypoints and not self.cable.bundle.enabled:
            raise ValueError("cable.waypoints currently require cable.bundle.enabled: true "
                             "(the waypoints constrain the bundle centreline)")
        kinds = {w.kind for w in self.cable.waypoints}
        if len(kinds) > 1:
            raise ValueError("mixing kind: corner and kind: pass waypoints is not supported")
        if kinds == {"corner"} and self.cable.waypoints[-1].turn is None:
            raise ValueError(f"the last corner ({self.cable.waypoints[-1].id}) needs a turn: it sets the heading "
                             f"towards the second connector")
        for prev, w in zip([None, *self.cable.waypoints], self.cable.waypoints):
            if w.kind == "corner":
                continue
            if w.turn is not None and prev is not None and prev.direction is None and prev.turn is None:
                raise ValueError(f"waypoint {w.id}: turn needs a defined previous heading "
                                 f"(previous waypoint {prev.id} has a free tangent)")
        wids = [w.id for w in self.cable.waypoints]
        if len(wids) != len(set(wids)):
            raise ValueError(f"duplicate waypoint ids: {wids}")
        if self.cable.tangent_length_mm < self.cable.root_allowance_mm:
            raise ValueError("tangent_length_mm must be >= root_allowance_mm")
        return self

    def resolve_paths(self, base: Path) -> "Config":
        """Resolve relative model / output paths against `base`."""
        for item in [*self.connectors, *self.obstacles]:
            if not item.model.is_absolute():
                item.model = (base / item.model).resolve()
        if not self.output.dir.is_absolute():
            self.output.dir = (base / self.output.dir).resolve()
        return self


def load_config(path: str | Path, base: Path | None = None) -> Config:
    """Load and validate a recipe. Relative model / output paths are resolved against the
    directory containing the recipe file (or `base`)."""
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    cfg = Config.model_validate(data)
    return cfg.resolve_paths(base or path.resolve().parent)

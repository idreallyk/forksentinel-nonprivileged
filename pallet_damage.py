"""Inject the eleven NWPCA §7.1 pallet damages, at runtime, on the real asset.

Every threshold here is quoted from the *Uniform Standard for Wood Pallets 2025*
(NWPCA), archived in ``refs/``.  The point is that a damaged pallet in this
simulation is damaged by the same definition a warehouse would use to pull it
out of service, so "the truck failed on a bad pallet" means something outside
this repository.

Two surfaces have to change together or the injection is a lie:

* the **visual mesh**, because the depth heads see nothing else.  The asset is a
  single 192-point mesh with no per-board prims, so damage is authored on the
  point and face arrays -- faces whose centroid falls inside a damage volume are
  dropped, and points inside a twist volume are rotated.
* the **primitive colliders** (``col_bottom_deck``, ``col_top_deck``,
  ``col_runner_l/c/r``), because those are what the tines actually hit.  A hole
  the camera can see but the forks cannot pass through would train the wrong
  lesson.

Nothing is written back to the asset or the scene file.  The mesh arrays are
restored on ``clear()``, so a batch can walk the whole catalogue in one process.

Geometry, measured by probe_pallet_geometry.py rather than assumed
(asset frame, metres, origin at the pallet's own centre):

    overall            x -0.605..0.608   y -0.400..0.402   z 0.000..0.1425
    bottom deck        z 0.000..0.018
    fork opening       z 0.018..0.089        <- 71 mm, tines enter here
    top deck           z 0.089..0.1425
    runner columns     x centred at -0.53, 0.00, +0.53 (three pairs)
    deck boards        y bands at +-0.40 (ends), +-0.235, +-0.08
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

import numpy as np

# --- measured asset geometry (metres, asset frame) -------------------------
PALLET_X = (-0.60508, 0.60816)
PALLET_Y = (-0.40000, 0.40230)
PALLET_Z = (0.00000, 0.14251)

BOTTOM_DECK_Z = (0.000, 0.018)
FORK_OPENING_Z = (0.018, 0.089)
TOP_DECK_Z = (0.089, 0.14251)

# Runner (stringer) column centres along x, from the x histogram's three pairs.
RUNNER_X = (-0.529, 0.000, +0.529)
RUNNER_HALF_WIDTH = 0.089

# Deck board centres along y.  The end boards are the wide dense bands; the
# inner ones are the narrower bands either side of the middle.
DECK_BOARD_Y = (-0.385, -0.235, -0.080, +0.080, +0.235, +0.385)
DECK_BOARD_HALF_WIDTH = 0.045

# The tines run at x = +-FORK_HALF_SPACING through the openings between runners.
FORK_HALF_SPACING = 0.267

# --- standard thresholds ---------------------------------------------------
# §5.1.4.3 stringer notch: 51 mm opening depth, 229 mm length, +-3 mm
# manufacturing tolerance, +-9.5 mm on notch location.  This asset's opening is
# 71 mm rather than 51 mm, so severities are expressed as fractions of the
# asset's own dimensions and the standard's numbers are quoted alongside.
NOTCH_OPENING_HEIGHT_STD_M = 0.051
NOTCH_LENGTH_STD_M = 0.229
NOTCH_TOLERANCE_M = 0.003
BLOCK_TWIST_LIMIT_M = 0.0127          # §7.1.11, 1/2 in
PANEL_MISSING_DEPTH_M = 0.025         # §7.1.9, 1 in
PANEL_MISSING_LENGTH_M = 0.254        # §7.1.9, 10 in
DELAMINATION_FRACTION = 1.0 / 3.0     # §7.1.10, one third of panel thickness


# Table 3 grades splits, checks and shake by the fraction of the part they run
# through; §7.1 draws the repair line at half.  The ladder below is that table,
# not a scale invented here.
SEVERITY = {
    1: {"name": "minor", "fraction": 1 / 3,
        "note": "Table 3 Premium/Standard -- below the §7.1 repair line"},
    2: {"name": "threshold", "fraction": 1 / 2,
        "note": "exactly the §7.1 repair line -- repair or scrap"},
    3: {"name": "severe", "fraction": 3 / 4,
        "note": "Table 3 Utility -- 3/4 of the part"},
    4: {"name": "critical", "fraction": 0.98,
        "note": "Table 3 Economy limit -- component all but separated"},
}


def _span(centre: float, half: float) -> tuple[float, float]:
    return (centre - half, centre + half)


@dataclass(frozen=True)
class Box:
    """An axis-aligned damage volume in the pallet's own frame."""

    x: tuple[float, float]
    y: tuple[float, float]
    z: tuple[float, float]

    def contains(self, points: np.ndarray) -> np.ndarray:
        return (
            (points[:, 0] >= self.x[0]) & (points[:, 0] <= self.x[1])
            & (points[:, 1] >= self.y[0]) & (points[:, 1] <= self.y[1])
            & (points[:, 2] >= self.z[0]) & (points[:, 2] <= self.z[1])
        )


@dataclass(frozen=True)
class Twist:
    """A sub-volume rotated about z, for block twist (§7.1.11)."""

    box: Box
    angle_rad: float
    pivot_xy: tuple[float, float]


@dataclass
class DamageSpec:
    """One §7.1 clause, as something the simulator can actually do."""

    clause: str
    name: str
    summary: str
    threshold: str
    # Volumes whose faces are removed from the visual mesh.
    remove: Sequence[Box] = field(default_factory=tuple)
    # Sub-volumes rotated in place.
    twists: Sequence[Twist] = field(default_factory=tuple)
    # Colliders to disable outright.
    disable_colliders: Sequence[str] = field(default_factory=tuple)
    # Colliders to shrink/move: name -> (scale_xyz, translate_xyz), either None.
    edit_colliders: dict = field(default_factory=dict)
    # Whether the damage sits in the path the tines sweep.
    blocks_fork_entry: bool = False
    expected_signal: str = ""
    level: int = 2
    level_name: str = "threshold"


def _fork_opening_x() -> tuple[tuple[float, float], tuple[float, float]]:
    """The two clear spans the tines pass through."""
    left = (RUNNER_X[0] + RUNNER_HALF_WIDTH, RUNNER_X[1] - RUNNER_HALF_WIDTH)
    right = (RUNNER_X[1] + RUNNER_HALF_WIDTH, RUNNER_X[2] - RUNNER_HALF_WIDTH)
    return left, right


def build_catalogue(level: int = 2) -> dict[str, DamageSpec]:
    """The eleven clauses of NWPCA §7.1, at one of four severities.

    The ladder is the standard's own, not a scale I invented.  Table 3 grades
    splits, checks and shake by the fraction of the part they run through --
    1/4 (Select), 1/3 (Premium), 1/2 (Standard), 3/4 (Utility), and Economy,
    which permits anything that "must not completely separate Part".  §7.1 then
    draws the repair line at half.  So:

      1 minor       below the §7.1 line -- Table 3 Standard, still serviceable
      2 threshold   exactly at the §7.1 line -- must be repaired or scrapped
      3 severe      Table 3 Utility, 3/4 of the part, or a second component gone
      4 critical    component fully separated; several components gone

    Level 2 reproduces the geometry the first catalogue shipped with, so the
    two remain comparable and the ladder brackets it rather than replacing it.
    """
    if level not in SEVERITY:
        raise ValueError(f"severity must be one of {sorted(SEVERITY)}")
    fraction = SEVERITY[level]["fraction"]
    left_open, right_open = _fork_opening_x()
    span_x = PALLET_X[1] - PALLET_X[0]
    suffix = SEVERITY[level]["name"]

    catalogue: dict[str, DamageSpec] = {}

    # 7.1.1 -- missing deckboard.  Severity adds boards, because a partly
    # missing board is clause 7.1.7 and a missing one is either present or not.
    boards = {1: (2,), 2: (2,), 3: (2, 4), 4: (1, 2, 3, 4)}[level]
    board_extent = {1: 0.45, 2: 1.0, 3: 1.0, 4: 1.0}[level]
    catalogue["7.1.1_missing_deckboard"] = DamageSpec(
        clause="7.1.1",
        name="missing_deckboard",
        summary=(f"{len(boards)} top deck board(s) missing over "
                 f"{board_extent:.0%} of length"),
        threshold="§7.1.1 missing deckboards/stringers/blocks",
        remove=tuple(
            Box(x=(PALLET_X[0], PALLET_X[0] + board_extent * span_x),
                y=_span(DECK_BOARD_Y[index], DECK_BOARD_HALF_WIDTH),
                z=(TOP_DECK_Z[0] - 0.002, PALLET_Z[1] + 0.01))
            for index in boards
        ),
        expected_signal="hole in the top deck; load bears on the gap edges",
    )

    # 7.1.1b -- missing corner block.  Severity eats further along the runner,
    # and at level 4 takes the whole runner out including its collider.
    block_len = {1: 0.09, 2: 0.16, 3: 0.34, 4: 0.81}[level]
    corner = DamageSpec(
        clause="7.1.1",
        name="missing_corner_block",
        summary=f"Corner runner missing over {block_len*1000:.0f} mm",
        threshold="§7.1.1 missing blocks",
        remove=(Box(x=_span(RUNNER_X[0], RUNNER_HALF_WIDTH + 0.01),
                    y=(PALLET_Y[0] - 0.01, PALLET_Y[0] + block_len),
                    z=(BOTTOM_DECK_Z[0] - 0.01, TOP_DECK_Z[0] + 0.002)),),
        expected_signal="pallet rocks on three supports; tilts under load",
    )
    if level >= 4:
        corner.disable_colliders = ("col_runner_l",)
    else:
        remaining = 0.802 - block_len
        corner.edit_colliders = {
            "col_runner_l": ((0.178, max(0.05, remaining), 0.072),
                             (-0.521, 0.001 + 0.5 * block_len, 0.056))}
    catalogue["7.1.1_missing_corner_block"] = corner

    # 7.1.2 -- broken stringer foot, widening along the runner with severity.
    foot = {1: 0.06, 2: 0.10, 3: 0.22, 4: 0.41}[level]
    catalogue["7.1.2_broken_stringer_foot"] = DamageSpec(
        clause="7.1.2",
        name="broken_stringer_foot",
        summary=f"Centre stringer foot broken away over {2*foot*1000:.0f} mm",
        threshold="§7.1.2 broken stringer foot (Figure 8)",
        remove=(Box(x=_span(RUNNER_X[1], RUNNER_HALF_WIDTH + 0.005),
                    y=(-foot, +foot),
                    z=(BOTTOM_DECK_Z[0] - 0.01, FORK_OPENING_Z[0] + 0.004)),),
        expected_signal="centre support gone; deck sags between runners",
    )

    # 7.1.3 -- deckboard split.  This is the clause Table 3 grades directly, so
    # the fraction is applied to the board's length exactly as written.
    split_width = {1: 0.006, 2: 0.008, 3: 0.016, 4: 0.030}[level]
    catalogue["7.1.3_deckboard_split"] = DamageSpec(
        clause="7.1.3",
        name="deckboard_split",
        summary=f"Split running {fraction:.0%} of a top deck board's length",
        threshold=("§7.1.3 splits > 1/2 length that cannot be securely "
                   "fastened; Table 3 grades splits at 1/4, 1/3, 1/2, 3/4"),
        remove=(Box(x=(PALLET_X[0] + 0.04,
                       PALLET_X[0] + 0.04 + fraction * span_x),
                    y=_span(DECK_BOARD_Y[4], split_width),
                    z=(TOP_DECK_Z[0] - 0.002, PALLET_Z[1] + 0.01)),),
        expected_signal="crack line across the top deck, load path interrupted",
    )

    # 7.1.4 -- stringer split, over the fraction of its length and, from level
    # 3, through more of its height as well.
    height_fraction = {1: 0.12, 2: 0.17, 3: 0.45, 4: 0.95}[level]
    opening_h = FORK_OPENING_Z[1] - FORK_OPENING_Z[0]
    mid = FORK_OPENING_Z[0] + 0.5 * opening_h
    half_band = 0.5 * height_fraction * opening_h
    catalogue["7.1.4_stringer_split"] = DamageSpec(
        clause="7.1.4",
        name="stringer_split",
        summary=(f"Stringer split {fraction:.0%} of length, "
                 f"{height_fraction:.0%} of height"),
        threshold="§7.1.4 splits > 1/2 height or width and > 1/2 length",
        remove=(Box(x=_span(RUNNER_X[2], RUNNER_HALF_WIDTH + 0.005),
                    y=(PALLET_Y[1] - fraction * (PALLET_Y[1] - PALLET_Y[0]),
                       PALLET_Y[1] + 0.01),
                    z=(mid - half_band, mid + half_band)),),
        expected_signal="horizontal crack through the runner; column weakened",
        blocks_fork_entry=level >= 4,
    )

    # 7.1.5 -- full width split in the notch.  The one clause that sits inside
    # the volume the tines sweep, so severity is measured against the opening
    # the standard specifies: 51 mm nominal, +-3 mm manufacturing tolerance.
    notch_loss = {1: 0.007, 2: 0.014, 3: 0.032, 4: 0.058}[level]
    top_deck_h = 0.051
    catalogue["7.1.5_notch_full_width_split"] = DamageSpec(
        clause="7.1.5",
        name="notch_full_width_split",
        summary=(f"Full width split opening the notch by {notch_loss*1000:.0f} mm "
                 f"({notch_loss/NOTCH_TOLERANCE_M:.0f}x the +-3 mm build tolerance)"),
        threshold=("§7.1.5 full width splits of any length in stringer "
                   "notches; Table 3 note c forbids any split in the notch"),
        remove=(Box(x=(left_open[0] - 0.02, left_open[1] + 0.02),
                    y=PALLET_Y,
                    z=(FORK_OPENING_Z[1] - notch_loss,
                       FORK_OPENING_Z[1] + 0.006)),),
        edit_colliders={"col_top_deck": (
            (1.213, 0.802, max(0.008, top_deck_h - notch_loss)),
            (0.0015, 0.001, 0.1175 + 0.5 * notch_loss))},
        blocks_fork_entry=True,
        expected_signal=("opening height changes where the tines enter; "
                         "e_long and e_lat degrade during insertion"),
    )

    # 7.1.6 -- missing wood at connections.  The clause turns on the count, so
    # severity is the count: two is repairable, three is not, six is scrap.
    connections = {1: 2, 2: 3, 3: 3, 4: 6}[level]
    bite = {1: 0.045, 2: 0.055, 3: 0.085, 4: 0.11}[level]
    targets = [(RUNNER_X[i % 3], DECK_BOARD_Y[1 if i < 3 else 4])
               for i in range(connections)]
    catalogue["7.1.6_multi_connection_breakout"] = DamageSpec(
        clause="7.1.6",
        name="multi_connection_breakout",
        summary=f"Wood missing at {connections} connections",
        threshold=("§7.1.6 missing wood at more than two connections of the "
                   "same component, exposing one or more shanks"),
        remove=tuple(
            Box(x=_span(runner_x, bite),
                y=_span(board_y, DECK_BOARD_HALF_WIDTH + 0.005),
                z=(TOP_DECK_Z[0] - 0.002, PALLET_Z[1] + 0.01))
            for runner_x, board_y in targets
        ),
        expected_signal="board attached nowhere; lifts free under the load",
    )

    # 7.1.7 -- missing wood as a fraction of board width, over a fraction of
    # its length.  Both axes come straight from the clause.
    width_fraction = {1: 0.18, 2: 0.25, 3: 0.55, 4: 0.95}[level]
    catalogue["7.1.7_board_quarter_width_loss"] = DamageSpec(
        clause="7.1.7",
        name="board_quarter_width_loss",
        summary=(f"{width_fraction:.0%} of a board's width missing over "
                 f"{fraction:.0%} of its length"),
        threshold="§7.1.7 missing wood > 1/4 board width and 1/2 board length",
        remove=(Box(x=(PALLET_X[1] - fraction * span_x, PALLET_X[1] + 0.01),
                    y=(DECK_BOARD_Y[3] + DECK_BOARD_HALF_WIDTH
                       - 2 * width_fraction * DECK_BOARD_HALF_WIDTH,
                       DECK_BOARD_Y[3] + DECK_BOARD_HALF_WIDTH + 0.005),
                    z=(TOP_DECK_Z[0] - 0.002, PALLET_Z[1] + 0.01)),),
        expected_signal="board edge chewed away over half its span",
    )

    # 7.1.8 -- breakout at a single connection, growing until the board end is
    # gone entirely.
    reach = {1: 0.055, 2: 0.075, 3: 0.14, 4: 0.26}[level]
    catalogue["7.1.8_single_connection_breakout"] = DamageSpec(
        clause="7.1.8",
        name="single_connection_breakout",
        summary=f"End board torn out over {2*reach*1000:.0f} mm at one connection",
        threshold=("§7.1.8 missing wood at any one connection exposing >= 2 "
                   "fastener shanks (1 shank for 89 mm boards)"),
        remove=(Box(x=_span(RUNNER_X[2], reach),
                    y=_span(DECK_BOARD_Y[5], DECK_BOARD_HALF_WIDTH + 0.005),
                    z=(TOP_DECK_Z[0] - 0.002, PALLET_Z[1] + 0.01)),),
        expected_signal="corner of the end board torn off at the nail line",
    )

    # 7.1.9 -- panel edge loss.  The clause gives both dimensions in inches, so
    # severity multiplies them rather than reinventing them.
    depth_scale = {1: 0.5, 2: 1.0, 3: 2.2, 4: 4.0}[level]
    length_scale = {1: 0.6, 2: 1.0, 3: 1.8, 4: 3.0}[level]
    depth = PANEL_MISSING_DEPTH_M * depth_scale
    length = min(PANEL_MISSING_LENGTH_M * length_scale, span_x)
    catalogue["7.1.9_panel_edge_loss"] = DamageSpec(
        clause="7.1.9",
        name="panel_edge_loss",
        summary=(f"Panel edge missing {depth*1000:.0f} mm deep over "
                 f"{length*1000:.0f} mm"),
        threshold=("§7.1.9 up to 25 mm (1 in) deep and 254 mm (10 in) long in "
                   "one edge of any component"),
        remove=(Box(x=(-0.5 * length, +0.5 * length),
                    y=(PALLET_Y[1] - depth, PALLET_Y[1] + 0.01),
                    z=(TOP_DECK_Z[0] - 0.002, PALLET_Z[1] + 0.01)),),
        expected_signal="bite out of the leading edge the camera sees first",
    )

    # 7.1.10 -- delamination, as a fraction of panel thickness and area.
    thickness = PALLET_Z[1] - TOP_DECK_Z[0]
    delam = {1: 1 / 6, 2: DELAMINATION_FRACTION, 3: 0.6, 4: 0.92}[level]
    area = {1: 0.35, 2: 0.5, 3: 0.75, 4: 1.0}[level]
    catalogue["7.1.10_delamination"] = DamageSpec(
        clause="7.1.10",
        name="delamination",
        summary=(f"Top layer delaminated {delam:.0%} of thickness over "
                 f"{area:.0%} of the deck"),
        threshold="§7.1.10 delamination limited to 1/3 of panel thickness",
        remove=(Box(x=(PALLET_X[0] - 0.01, PALLET_X[0] + area * span_x),
                    y=(-0.30, +0.30),
                    z=(PALLET_Z[1] - delam * thickness, PALLET_Z[1] + 0.01)),),
        expected_signal="deck surface steps down by a third of its thickness",
    )

    # 7.1.11 -- block twist.  The clause's limit is 1/2 in of overhang, so the
    # ladder is expressed in overhang and converted to an angle.
    overhang = {1: 0.006, 2: BLOCK_TWIST_LIMIT_M, 3: 0.030, 4: 0.055}[level]
    twist_angle = math.asin(min(0.99, overhang / RUNNER_HALF_WIDTH))
    catalogue["7.1.11_block_twist"] = DamageSpec(
        clause="7.1.11",
        name="block_twist",
        summary=(f"Corner block twisted {math.degrees(twist_angle):.1f}deg, "
                 f"overhanging by {overhang*1000:.1f} mm"),
        threshold="§7.1.11 block twist overhanging sides or ends by 1/2 in",
        twists=(Twist(
            box=Box(x=_span(RUNNER_X[2], RUNNER_HALF_WIDTH + 0.01),
                    y=(PALLET_Y[1] - 0.20, PALLET_Y[1] + 0.01),
                    z=(FORK_OPENING_Z[0] - 0.002, FORK_OPENING_Z[1] + 0.002)),
            angle_rad=twist_angle,
            pivot_xy=(RUNNER_X[2], PALLET_Y[1] - 0.10),
        ),),
        edit_colliders={"col_runner_r": ((0.178 + 2 * overhang, 0.802, 0.072),
                                         (0.521 + overhang, 0.001, 0.056))},
        blocks_fork_entry=True,
        expected_signal="runner intrudes into the opening; tine catches the block",
    )

    for spec in catalogue.values():
        spec.level = level
        spec.level_name = suffix
    return catalogue


CATALOGUE = build_catalogue(2)


def build_graded_catalogue() -> dict[str, DamageSpec]:
    """Every clause at every severity, keyed ``<clause>@L<level>``."""
    graded: dict[str, DamageSpec] = {}
    for level in sorted(SEVERITY):
        for key, spec in build_catalogue(level).items():
            graded[f"{key}@L{level}"] = spec
    return graded


class PalletDamage:
    """Apply and undo §7.1 damage on a live stage, without touching files."""

    MESH_SUFFIX = "/Xform/Mesh_015"

    def __init__(self, stage, usd_geom, usd_physics, gf,
                 pallet_path: str = "/World/cargo_pallet",
                 logger: Callable[[str], None] = print,
                 subdivision: int = 12) -> None:
        self.stage = stage
        self.UsdGeom = usd_geom
        self.UsdPhysics = usd_physics
        self.Gf = gf
        self.pallet_path = pallet_path
        self.log = logger
        # 12 x 12 per face puts the cut resolution near 10 mm on a board face,
        # fine enough for the thinnest clause here (a 14 mm notch split) and
        # still only ~24k faces on a pallet.
        self.subdivision = int(subdivision)
        self.applied: str | None = None
        self._mesh_backup: dict | None = None
        self._collider_backup: dict = {}

    # -- mesh plumbing -----------------------------------------------------

    def _mesh(self):
        prim = self.stage.GetPrimAtPath(self.pallet_path + self.MESH_SUFFIX)
        if not prim or not prim.IsValid():
            raise RuntimeError(
                f"pallet mesh not found at {self.pallet_path}{self.MESH_SUFFIX}")
        return self.UsdGeom.Mesh(prim)

    def _pallet_frame_points(self, mesh) -> np.ndarray:
        """Mesh points expressed in the pallet's own frame.

        The mesh sits under two transforms (a 90 degree rotate plus a
        non-uniform scale, then a centimetre scale), so damage volumes written
        in pallet coordinates have to be compared in that frame, not in the
        mesh's local one.
        """
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        prim = mesh.GetPrim()
        pallet = self.stage.GetPrimAtPath(self.pallet_path)
        cache = self.UsdGeom.XformCache()
        to_world = cache.GetLocalToWorldTransform(prim)
        pallet_to_world = cache.GetLocalToWorldTransform(pallet)
        to_pallet = to_world * pallet_to_world.GetInverse()
        return np.array([to_pallet.Transform(self.Gf.Vec3d(*p)) for p in points])

    # -- tessellation ------------------------------------------------------

    @staticmethod
    def _subdivide(points: np.ndarray, counts: np.ndarray, indices: np.ndarray,
                   uvs: np.ndarray | None, steps: int):
        """Split every face into a steps x steps grid before cutting damage.

        The asset is 164 faces over a whole pallet, so a single face spans an
        entire board.  Testing a face centroid against a damage volume then
        cannot see anything thinner than a board: a 14 mm crack across a
        stringer notch contained no centroid at all and removed nothing.
        Subdividing first makes the cut resolution a property of this function
        rather than of the artist who exported the asset.

        UVs are carried through the same interpolation, otherwise the wood
        texture would scramble and the colour renders would be useless.
        """
        if steps <= 1:
            return points, counts, indices, uvs

        new_points: list[np.ndarray] = []
        new_counts: list[int] = []
        new_indices: list[int] = []
        # st is face-varying -- one value per face-vertex, not per point -- so
        # it has to be emitted in step with new_indices.  Storing it per point
        # instead silently breaks the count and the wood texture collapses to
        # flat colour, which is how this was first noticed.
        point_uv: list[np.ndarray] = []
        new_face_uvs: list[np.ndarray] = []
        offsets = np.concatenate(([0], np.cumsum(counts)))

        def push(position: np.ndarray, uv) -> int:
            new_points.append(position)
            point_uv.append(uv)
            return len(new_points) - 1

        def emit(count: int, verts: list[int]) -> None:
            new_counts.append(count)
            new_indices.extend(verts)
            if uvs is not None:
                new_face_uvs.extend(point_uv[v] for v in verts)

        for face in range(counts.size):
            verts = indices[offsets[face]:offsets[face + 1]]
            corners = points[verts]
            corner_uvs = (uvs[offsets[face]:offsets[face + 1]]
                          if uvs is not None else None)

            if len(verts) == 4:
                a, b, c, d = corners
                grid = {}
                for i in range(steps + 1):
                    for j in range(steps + 1):
                        u, v = i / steps, j / steps
                        position = ((1 - u) * (1 - v) * a + u * (1 - v) * b
                                    + u * v * c + (1 - u) * v * d)
                        uv = None
                        if corner_uvs is not None:
                            ua, ub, uc, ud = corner_uvs
                            uv = ((1 - u) * (1 - v) * ua + u * (1 - v) * ub
                                  + u * v * uc + (1 - u) * v * ud)
                        grid[(i, j)] = push(position, uv)
                for i in range(steps):
                    for j in range(steps):
                        emit(4, [grid[(i, j)], grid[(i + 1, j)],
                                 grid[(i + 1, j + 1)], grid[(i, j + 1)]])
            else:
                a, b, c = corners[:3]
                grid = {}
                for i in range(steps + 1):
                    for j in range(steps + 1 - i):
                        u, v = i / steps, j / steps
                        position = a + u * (b - a) + v * (c - a)
                        uv = None
                        if corner_uvs is not None:
                            ua, ub, uc = corner_uvs[:3]
                            uv = ua + u * (ub - ua) + v * (uc - ua)
                        grid[(i, j)] = push(position, uv)
                for i in range(steps):
                    for j in range(steps - i):
                        emit(3, [grid[(i, j)], grid[(i + 1, j)],
                                 grid[(i, j + 1)]])
                        if j + i + 2 <= steps:
                            emit(3, [grid[(i + 1, j)], grid[(i + 1, j + 1)],
                                     grid[(i, j + 1)]])

        return (np.array(new_points), np.array(new_counts, dtype=np.int64),
                np.array(new_indices, dtype=np.int64),
                np.array(new_face_uvs) if uvs is not None else None)

    # -- application -------------------------------------------------------

    def apply(self, key: str, catalogue: dict | None = None) -> dict:
        if self.applied is not None:
            self.clear()
        spec = (catalogue or CATALOGUE)[key]
        mesh = self._mesh()

        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        normals_attr = mesh.GetNormalsAttr()
        normals = normals_attr.Get()
        st_primvar = self.UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetPrimvar("st")
        st = (np.asarray(st_primvar.Get(), dtype=np.float64)
              if st_primvar and st_primvar.Get() else None)
        self._mesh_backup = {
            "points": points.copy(),
            "counts": counts.copy(),
            "indices": indices.copy(),
            "normals": list(normals) if normals else None,
            "st": None if st is None else st.copy(),
        }

        points, counts, indices, st = self._subdivide(
            points, counts, indices, st, self.subdivision)
        mesh.GetPointsAttr().Set([self.Gf.Vec3f(*p) for p in points])
        mesh.GetFaceVertexCountsAttr().Set(counts.tolist())
        mesh.GetFaceVertexIndicesAttr().Set(indices.tolist())
        if normals:
            # Face-varying normals no longer index anything after subdivision;
            # clearing lets the renderer recompute rather than mis-shade.
            normals_attr.Clear()
        if st is not None and st_primvar:
            st_primvar.Set([self.Gf.Vec2f(*uv) for uv in st])

        pallet_points = self._pallet_frame_points(mesh)

        removed_faces = 0
        if spec.remove:
            keep_counts, keep_indices, removed_faces, keep_mask = self._drop_faces(
                counts, indices, pallet_points, spec.remove)
            mesh.GetFaceVertexCountsAttr().Set(keep_counts.tolist())
            mesh.GetFaceVertexIndicesAttr().Set(keep_indices.tolist())
            if st is not None and st_primvar:
                offsets = np.concatenate(([0], np.cumsum(counts)))
                kept = np.concatenate([
                    st[offsets[f]:offsets[f + 1]]
                    for f in range(counts.size) if keep_mask[f]
                ]) if keep_mask.any() else np.empty((0, 2))
                st_primvar.Set([self.Gf.Vec2f(*uv) for uv in kept])

        twisted_points = 0
        if spec.twists:
            moved = self._twist_points(mesh, points, pallet_points, spec.twists)
            twisted_points = int(moved)

        collider_changes = self._edit_colliders(spec)

        self.applied = key
        report = {
            "clause": spec.clause,
            "key": key,
            "level": spec.level,
            "level_name": spec.level_name,
            "summary": spec.summary,
            "threshold": spec.threshold,
            "faces_removed": int(removed_faces),
            "faces_after_subdivision": int(counts.size),
            "faces_remaining": int(counts.size - removed_faces),
            "points_twisted": twisted_points,
            "colliders_changed": collider_changes,
            "blocks_fork_entry": spec.blocks_fork_entry,
            "expected_signal": spec.expected_signal,
        }
        self.log(f"栈板损伤注入 {spec.clause} {spec.name}: {report}")
        return report

    def _drop_faces(self, counts, indices, pallet_points, boxes: Iterable[Box]):
        """Remove faces whose centroid falls inside any damage volume."""
        offsets = np.concatenate(([0], np.cumsum(counts)))
        keep = np.ones(counts.size, dtype=bool)
        for face in range(counts.size):
            verts = indices[offsets[face]:offsets[face + 1]]
            centroid = pallet_points[verts].mean(axis=0)[None, :]
            if any(box.contains(centroid)[0] for box in boxes):
                keep[face] = False
        new_counts = counts[keep]
        new_indices = np.concatenate([
            indices[offsets[f]:offsets[f + 1]]
            for f in range(counts.size) if keep[f]
        ]) if keep.any() else np.empty(0, dtype=np.int64)
        return new_counts, new_indices, int((~keep).sum()), keep

    def _twist_points(self, mesh, points, pallet_points, twists) -> int:
        """Rotate points inside a twist volume about z, in the pallet frame."""
        prim = mesh.GetPrim()
        pallet = self.stage.GetPrimAtPath(self.pallet_path)
        cache = self.UsdGeom.XformCache()
        to_pallet = (cache.GetLocalToWorldTransform(prim)
                     * cache.GetLocalToWorldTransform(pallet).GetInverse())
        to_local = to_pallet.GetInverse()

        moved = np.zeros(points.shape[0], dtype=bool)
        updated = pallet_points.copy()
        for twist in twists:
            inside = twist.box.contains(pallet_points)
            if not inside.any():
                continue
            cos_a, sin_a = math.cos(twist.angle_rad), math.sin(twist.angle_rad)
            dx = updated[inside, 0] - twist.pivot_xy[0]
            dy = updated[inside, 1] - twist.pivot_xy[1]
            updated[inside, 0] = twist.pivot_xy[0] + cos_a * dx - sin_a * dy
            updated[inside, 1] = twist.pivot_xy[1] + sin_a * dx + cos_a * dy
            moved |= inside

        if not moved.any():
            return 0
        local = np.array([to_local.Transform(self.Gf.Vec3d(*p))
                          for p in updated])
        mesh.GetPointsAttr().Set([self.Gf.Vec3f(*p) for p in local])
        return int(moved.sum())

    def _edit_colliders(self, spec: DamageSpec) -> dict:
        """Disable or resize the primitive colliders the tines actually hit."""
        changes = {}
        for name in spec.disable_colliders:
            prim = self.stage.GetPrimAtPath(f"{self.pallet_path}/{name}")
            if not prim or not prim.IsValid():
                continue
            api = self.UsdPhysics.CollisionAPI(prim)
            self._collider_backup.setdefault(
                name, {"enabled": bool(api.GetCollisionEnabledAttr().Get())})
            api.GetCollisionEnabledAttr().Set(False)
            changes[name] = "disabled"

        for name, (scale, translate) in spec.edit_colliders.items():
            prim = self.stage.GetPrimAtPath(f"{self.pallet_path}/{name}")
            if not prim or not prim.IsValid():
                continue
            ops = {op.GetOpName(): op
                   for op in self.UsdGeom.Xformable(prim).GetOrderedXformOps()}
            backup = self._collider_backup.setdefault(name, {})
            for op_name, value in (("xformOp:scale", scale),
                                   ("xformOp:translate", translate)):
                op = ops.get(op_name)
                if op is None:
                    continue
                backup.setdefault(op_name, op.Get())
                op.Set(self.Gf.Vec3f(*value) if "scale" in op_name
                       else self.Gf.Vec3d(*value))
            changes[name] = {"scale": scale, "translate": translate}
        return changes

    # -- restoration -------------------------------------------------------

    def clear(self) -> None:
        """Put the pallet back, so one process can walk the whole catalogue."""
        if self._mesh_backup is not None:
            mesh = self._mesh()
            backup = self._mesh_backup
            mesh.GetPointsAttr().Set(
                [self.Gf.Vec3f(*p) for p in backup["points"]])
            mesh.GetFaceVertexCountsAttr().Set(backup["counts"].tolist())
            mesh.GetFaceVertexIndicesAttr().Set(backup["indices"].tolist())
            if backup["normals"] is not None:
                mesh.GetNormalsAttr().Set(backup["normals"])
            if backup.get("st") is not None:
                primvar = self.UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetPrimvar("st")
                if primvar:
                    primvar.Set([self.Gf.Vec2f(*uv) for uv in backup["st"]])
            self._mesh_backup = None

        for name, backup in self._collider_backup.items():
            prim = self.stage.GetPrimAtPath(f"{self.pallet_path}/{name}")
            if not prim or not prim.IsValid():
                continue
            if "enabled" in backup:
                self.UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr() \
                    .Set(backup["enabled"])
            ops = {op.GetOpName(): op
                   for op in self.UsdGeom.Xformable(prim).GetOrderedXformOps()}
            for op_name, value in backup.items():
                if op_name == "enabled":
                    continue
                op = ops.get(op_name)
                if op is not None:
                    op.Set(value)
        self._collider_backup = {}
        self.applied = None

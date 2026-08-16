"""Occupancy grid and costmap for the warehouse.

Nav2's structure without the ROS dependency: a static layer from the scene
geometry, an inflation layer sized to the vehicle, and a query interface the
planner and controller share. Dynamic obstacles (a pedestrian) are added as a
separate layer at plan time so the static map stays reusable.

The preferred input is ``mesh_occupancy.npz`` produced by
``probe_mesh_occupancy.py``.  It is built from Z-clipped USD mesh faces, not
prim AABBs or sparse vertices.  The older AABB loader remains available only
for regression comparison.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Forklift footprint.  The base origin is inside the vehicle; positive X in
# this file is the semantic ``heading`` returned by collect_episode.get_pose(),
# i.e. toward the forks.  Hard collision checks use this oriented rectangle
# against the *raw* occupancy layer.  Inflation is only a soft path cost.
VEHICLE_FRONT = 2.15            # base origin -> fork tips
VEHICLE_REAR = 0.90             # base origin -> rear body
VEHICLE_HALF_WIDTH = 0.65
NAV_CLEARANCE = 0.10
INFLATION_RADIUS = VEHICLE_HALF_WIDTH + NAV_CLEARANCE
MIN_TURN_RADIUS = 1.14           # 1 / (0.549 * tan(58 deg)), from the fitted plant


@dataclass
class CostMap:
    origin: tuple[float, float]
    resolution: float
    occupancy: np.ndarray        # bool, True = blocked
    inflated: np.ndarray         # float, 0 free .. 1 lethal

    @property
    def shape(self):
        return self.occupancy.shape

    def world_to_cell(self, x: float, y: float) -> tuple[int, int]:
        return (int((y - self.origin[1]) / self.resolution),
                int((x - self.origin[0]) / self.resolution))

    def cell_to_world(self, row: int, col: int) -> tuple[float, float]:
        return (self.origin[0] + (col + 0.5) * self.resolution,
                self.origin[1] + (row + 0.5) * self.resolution)

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.shape[0] and 0 <= col < self.shape[1]

    def is_free(self, x: float, y: float, threshold: float = 0.5) -> bool:
        row, col = self.world_to_cell(x, y)
        if not self.in_bounds(row, col):
            return False
        return bool(self.inflated[row, col] < threshold)

    def cost(self, x: float, y: float) -> float:
        row, col = self.world_to_cell(x, y)
        if not self.in_bounds(row, col):
            return 1.0
        return float(self.inflated[row, col])

    def pose_is_free(self, x: float, y: float, heading: float, *,
                     front: float = VEHICLE_FRONT,
                     rear: float = VEHICLE_REAR,
                     half_width: float = VEHICLE_HALF_WIDTH,
                     clearance: float = NAV_CLEARANCE) -> bool:
        """Conservatively collision-check an oriented forklift footprint.

        Occupancy cells are finite squares, not point obstacles.  Testing only
        their centres would miss a corner contact, so the vehicle rectangle is
        expanded by half a cell diagonal before occupied cell centres are
        transformed into vehicle coordinates.  This is deliberately a small
        conservative over-approximation and is independent of the soft
        inflation layer used by :meth:`cost`.
        """
        values = (x, y, heading, front, rear, half_width, clearance)
        if not all(math.isfinite(float(value)) for value in values):
            return False
        if front < 0.0 or rear < 0.0 or half_width < 0.0 or clearance < 0.0:
            raise ValueError("footprint dimensions and clearance must be non-negative")

        cell_guard = self.resolution * math.sqrt(2.0) * 0.5
        forward_limit = front + clearance + cell_guard
        rear_limit = rear + clearance + cell_guard
        lateral_limit = half_width + clearance + cell_guard

        cos_h, sin_h = math.cos(heading), math.sin(heading)
        corners = []
        for longitudinal in (-rear_limit, forward_limit):
            for lateral in (-lateral_limit, lateral_limit):
                corners.append((
                    x + longitudinal * cos_h - lateral * sin_h,
                    y + longitudinal * sin_h + lateral * cos_h,
                ))
        min_x = min(point[0] for point in corners)
        max_x = max(point[0] for point in corners)
        min_y = min(point[1] for point in corners)
        max_y = max(point[1] for point in corners)
        r0, c0 = self.world_to_cell(min_x, min_y)
        r1, c1 = self.world_to_cell(max_x, max_y)
        if r0 < 0 or c0 < 0 or r1 >= self.shape[0] or c1 >= self.shape[1]:
            return False

        occupied_rows, occupied_cols = np.nonzero(
            self.occupancy[r0:r1 + 1, c0:c1 + 1]
        )
        if occupied_rows.size == 0:
            return True
        world_x = self.origin[0] + (
            occupied_cols.astype(float) + c0 + 0.5
        ) * self.resolution
        world_y = self.origin[1] + (
            occupied_rows.astype(float) + r0 + 0.5
        ) * self.resolution
        dx, dy = world_x - x, world_y - y
        longitudinal = dx * cos_h + dy * sin_h
        lateral = -dx * sin_h + dy * cos_h
        collision = (
            (longitudinal >= -rear_limit)
            & (longitudinal <= forward_limit)
            & (np.abs(lateral) <= lateral_limit)
        )
        return not bool(np.any(collision))

    def path_is_free(self, path, spacing: float | None = None, **footprint) -> bool:
        """Check every interpolated pose of a path, including heading motion."""
        if not path:
            return False
        if spacing is None:
            spacing = min(0.075, self.resolution * 0.5)
        if not math.isfinite(spacing) or spacing <= 0.0:
            raise ValueError("spacing must be a positive finite value")
        previous = path[0]
        if not self.pose_is_free(*previous[:3], **footprint):
            return False
        for current in path[1:]:
            distance = math.hypot(current[0] - previous[0],
                                  current[1] - previous[1])
            steps = max(1, int(math.ceil(distance / spacing)))
            heading_delta = _wrap(current[2] - previous[2])
            for index in range(1, steps + 1):
                fraction = index / steps
                x = previous[0] + fraction * (current[0] - previous[0])
                y = previous[1] + fraction * (current[1] - previous[1])
                heading = _wrap(previous[2] + fraction * heading_delta)
                if not self.pose_is_free(x, y, heading, **footprint):
                    return False
            previous = current
        return True

    def pose_clearance(self, x: float, y: float, heading: float, *,
                       front: float = VEHICLE_FRONT,
                       rear: float = VEHICLE_REAR,
                       half_width: float = VEHICLE_HALF_WIDTH) -> float:
        """Approximate free gap from the physical footprint to static geometry.

        This metric is telemetry, not the hard collision predicate.  It samples
        the oriented rectangle boundary against a cached Euclidean distance
        field and subtracts half a cell diagonal for the finite obstacle cell.
        """
        if not hasattr(self, "_distance_field_m"):
            try:
                from scipy.ndimage import distance_transform_edt
                field = distance_transform_edt(~self.occupancy) * self.resolution
            except ImportError:
                field = _bfs_distance(self.occupancy, self.resolution)
            self._distance_field_m = np.asarray(field, dtype=np.float32)

        sample_spacing = min(0.05, self.resolution * 0.5)
        long_values = np.linspace(
            -rear, front,
            max(2, int(math.ceil((front + rear) / sample_spacing)) + 1),
        )
        lateral_values = np.linspace(
            -half_width, half_width,
            max(2, int(math.ceil(2.0 * half_width / sample_spacing)) + 1),
        )
        local = []
        local.extend((value, -half_width) for value in long_values)
        local.extend((value, half_width) for value in long_values)
        local.extend((-rear, value) for value in lateral_values)
        local.extend((front, value) for value in lateral_values)
        cos_h, sin_h = math.cos(heading), math.sin(heading)
        minimum = math.inf
        for longitudinal, lateral in local:
            wx = x + longitudinal * cos_h - lateral * sin_h
            wy = y + longitudinal * sin_h + lateral * cos_h
            row, col = self.world_to_cell(wx, wy)
            if not self.in_bounds(row, col):
                return 0.0
            minimum = min(minimum, float(self._distance_field_m[row, col]))
        cell_guard = self.resolution * math.sqrt(2.0) * 0.5
        return max(0.0, minimum - cell_guard)

    def path_min_clearance(self, path) -> float | None:
        if not path:
            return None
        return min(self.pose_clearance(*point[:3]) for point in path)


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


# The dump contains the stage root and the vehicle itself. /World's bounds are
# the whole warehouse, and the forklift's roller prims report 16x8 m boxes, so
# both flood the grid if left in. Cargo moves, so it is not static geometry.
DEFAULT_EXCLUDES = (
    "/World/forklift_b_ROS",
    "/World/cargo_pallet",
    "/World/cargo_box",
    "/World/anomaly_",
    "/World/follow_cam",
    "/World/warehouse_view_cam",
)
MAX_FOOTPRINT_M2 = 60.0     # anything larger is a grouping prim, not geometry


def build(prims_path: str | Path, resolution: float = 0.10,
          margin: float = 2.0, z_range: tuple[float, float] = (0.05, 2.5),
          exclude_paths: tuple[str, ...] = DEFAULT_EXCLUDES) -> CostMap:
    payload = json.loads(Path(prims_path).read_text(encoding="utf-8"))
    prims = [p for p in payload["prims"]
             if not any(p["path"].startswith(e) for e in exclude_paths)]
    prims = [p for p in prims if p["path"].count("/") >= 3]
    prims = [p for p in prims
             if p["size"][0] * p["size"][1] <= MAX_FOOTPRINT_M2]
    # keep only what intersects the band the vehicle sweeps through
    prims = [p for p in prims
             if p["max"][2] > z_range[0] and p["min"][2] < z_range[1]]

    xs = [p["min"][0] for p in prims] + [p["max"][0] for p in prims]
    ys = [p["min"][1] for p in prims] + [p["max"][1] for p in prims]
    x0, x1 = min(xs) - margin, max(xs) + margin
    y0, y1 = min(ys) - margin, max(ys) + margin
    cols = int(math.ceil((x1 - x0) / resolution))
    rows = int(math.ceil((y1 - y0) / resolution))
    occupancy = np.zeros((rows, cols), dtype=bool)

    for p in prims:
        c0 = max(0, int((p["min"][0] - x0) / resolution))
        c1 = min(cols, int(math.ceil((p["max"][0] - x0) / resolution)))
        r0 = max(0, int((p["min"][1] - y0) / resolution))
        r1 = min(rows, int(math.ceil((p["max"][1] - y0) / resolution)))
        if c1 > c0 and r1 > r0:
            occupancy[r0:r1, c0:c1] = True

    return CostMap((x0, y0), resolution, occupancy,
                   _inflate(occupancy, resolution, INFLATION_RADIUS))


def build_from_mesh(mesh_path: str | Path,
                    inflation_radius: float = INFLATION_RADIUS) -> CostMap:
    """Load the face-aware occupancy raster generated from the USD meshes."""
    payload = np.load(Path(mesh_path), allow_pickle=False)
    required = {"occupancy", "origin", "resolution"}
    missing = required.difference(payload.files)
    if missing:
        raise ValueError(f"mesh occupancy is missing keys: {sorted(missing)}")
    occupancy = np.asarray(payload["occupancy"], dtype=bool)
    if occupancy.ndim != 2 or not occupancy.any():
        raise ValueError("mesh occupancy must be a non-empty 2-D raster")
    origin_values = np.asarray(payload["origin"], dtype=float).reshape(-1)
    if len(origin_values) != 2:
        raise ValueError("mesh occupancy origin must have two values")
    resolution = float(np.asarray(payload["resolution"]).reshape(()))
    if not math.isfinite(resolution) or resolution <= 0:
        raise ValueError("mesh occupancy resolution must be positive")
    return CostMap(
        (float(origin_values[0]), float(origin_values[1])),
        resolution,
        occupancy,
        _inflate(occupancy, resolution, inflation_radius),
    )


def _inflate(occupancy: np.ndarray, resolution: float, radius: float
             ) -> np.ndarray:
    """Distance-based inflation: 1 inside the radius, decaying to 0 by 2x."""
    try:
        from scipy.ndimage import distance_transform_edt
        distance = distance_transform_edt(~occupancy) * resolution
    except ImportError:
        distance = _bfs_distance(occupancy, resolution)
    lethal = radius
    decay = radius * 2.0
    cost = np.clip((decay - distance) / (decay - lethal), 0.0, 1.0)
    cost[distance <= lethal] = 1.0
    return cost.astype(np.float32)


def _bfs_distance(occupancy: np.ndarray, resolution: float) -> np.ndarray:
    from collections import deque
    rows, cols = occupancy.shape
    distance = np.full((rows, cols), np.inf, dtype=np.float32)
    queue = deque()
    for r, c in zip(*np.nonzero(occupancy)):
        distance[r, c] = 0.0
        queue.append((r, c))
    while queue:
        r, c = queue.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and distance[nr, nc] == np.inf:
                distance[nr, nc] = distance[r, c] + 1.0
                queue.append((nr, nc))
    return distance * resolution


def add_dynamic(costmap: CostMap, obstacles, radius: float = 0.45) -> CostMap:
    """Return a copy with circular dynamic obstacles stamped in."""
    occupancy = costmap.occupancy.copy()
    cells = int(math.ceil(radius / costmap.resolution))
    for x, y in obstacles:
        row, col = costmap.world_to_cell(x, y)
        for dr in range(-cells, cells + 1):
            for dc in range(-cells, cells + 1):
                if dr * dr + dc * dc > cells * cells:
                    continue
                r, c = row + dr, col + dc
                if costmap.in_bounds(r, c):
                    occupancy[r, c] = True
    return CostMap(costmap.origin, costmap.resolution, occupancy,
                   _inflate(occupancy, costmap.resolution, INFLATION_RADIUS))


def render(costmap: CostMap, out_path: str | Path, overlays=None) -> None:
    """Write a PNG of the costmap with optional world-space overlays."""
    grey = (255 * (1.0 - costmap.inflated)).astype(np.uint8)
    rgb = np.repeat(grey[:, :, None], 3, axis=2)
    rgb[costmap.occupancy] = (40, 40, 40)
    try:
        import cv2
        image = rgb
        for item in overlays or []:
            kind = item[0]
            if kind == "path":
                points = item[1]
                colour = item[2] if len(item) > 2 else (0, 200, 255)
                previous = None
                for x, y in points:
                    r, c = costmap.world_to_cell(x, y)
                    if previous is not None:
                        cv2.line(image, previous, (c, r), colour, 2,
                                 cv2.LINE_AA)
                    previous = (c, r)
            elif kind == "point":
                x, y = item[1]
                colour = item[2] if len(item) > 2 else (0, 0, 255)
                label = item[3] if len(item) > 3 else None
                r, c = costmap.world_to_cell(x, y)
                cv2.circle(image, (c, r), 6, colour, -1, cv2.LINE_AA)
                if label:
                    cv2.putText(image, label, (c + 9, r - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1,
                                cv2.LINE_AA)
        image = cv2.flip(image, 0)
        cv2.imwrite(str(out_path), image)
        return
    except ImportError:
        pass

    # Lightweight fallback for the normal Anaconda environment used by the
    # offline gates. Pillow is already a collector dependency.
    from PIL import Image, ImageDraw
    image = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(image)
    for item in overlays or []:
        kind = item[0]
        colour = tuple(item[2] if len(item) > 2 else (0, 200, 255))
        if kind == "path":
            pixels = []
            for x, y in item[1]:
                row, col = costmap.world_to_cell(x, y)
                pixels.append((col, row))
            if len(pixels) >= 2:
                draw.line(pixels, fill=colour, width=2)
        elif kind == "point":
            x, y = item[1]
            row, col = costmap.world_to_cell(x, y)
            draw.ellipse((col - 6, row - 6, col + 6, row + 6), fill=colour)
            label = item[3] if len(item) > 3 else None
            if label:
                draw.text((col + 9, row - 12), label, fill=colour)
    image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    image.save(str(out_path))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", default="mesh_occupancy.npz")
    parser.add_argument("--prims", default=None,
                        help="legacy AABB input, only for regression comparison")
    parser.add_argument("--resolution", type=float, default=0.10)
    parser.add_argument("--out", default="costmap.png")
    args = parser.parse_args()

    grid = (build(args.prims, args.resolution)
            if args.prims else build_from_mesh(args.mesh))
    free = float((grid.inflated < 0.5).mean())
    print(f"grid {grid.shape[0]}x{grid.shape[1]} @ {grid.resolution} m")
    print(f"origin {grid.origin}   free fraction {free:.3f}")

    # Sanity anchors measured from the known-good A4 -> B4 full trajectory.
    slot_y = 15.628
    overlays = [
        ("path", [(-2.0, 9.3), (1.5, 9.3), (3.2, 10.1), (3.5, 11.4)],
         (0, 200, 255)),
        ("point", (-4.385, 2.992), (80, 255, 80), "spawn"),
        ("point", (-6.016, slot_y), (0, 0, 255), "A pre-dock"),
        ("point", (3.162, slot_y), (255, 80, 0), "B pre-dock"),
    ]
    render(grid, args.out, overlays)
    print(f"wrote {args.out}")

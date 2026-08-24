"""Kinematically feasible global planning and tracking for the forklift.

This module deliberately contains no Isaac-specific calls.  The global plan is
produced by Hybrid A* using the steering model fitted from 11,838 collector
transitions::

    d(heading) / ds = 0.549 * tan(steer)

The planner collision-checks the complete oriented forklift footprint over
every motion primitive, including poses between lattice nodes.  The tracker
never looks across a forward/reverse cusp and commands a stable zero-speed hold
before changing gear.

Coordinate contract
-------------------
``heading`` is the fourth value returned by ``collect_episode.get_pose()`` and
points toward the forks.  Positive semantic velocity moves along ``heading``.
Steering returned here is semantic steering; the collector's calibrated
``steer_sign`` must be applied exactly once at the hardware boundary.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

YAW_FROM_STEER = 0.5490
STEER_MAX = math.radians(58.0)
MIN_TURN_RADIUS = 1.0 / (YAW_FROM_STEER * math.tan(STEER_MAX))
# The base origin is 0.81 m behind the non-steering front axle.  A rear-steer
# forklift's base velocity is therefore *not* parallel to body heading while
# turning.  Treating it as a unicycle produced paths that the real collector
# followed with metre-scale lateral error even though yaw curvature matched.
BASE_TO_FRONT_AXLE = 0.81

STEP = 0.35
HEADING_BINS = 72
REVERSE_PENALTY = 2.0
SWITCH_PENALTY = 3.0
STEER_PENALTY = 0.35
COST_WEIGHT = 3.0


def wrap(angle: float) -> float:
    """Wrap radians to ``[-pi, pi)``."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def nearest_heading(reference: float, desired: float) -> float:
    """``desired`` expressed on the branch nearest to ``reference``."""
    return float(reference) + wrap(float(desired) - float(reference))


def heading_bins_nearest(desired: float) -> list[float]:
    """72 lattice headings, nearest to ``desired`` first."""
    step = 2.0 * math.pi / HEADING_BINS
    bins = [wrap(-math.pi + (index + 0.5) * step)
            for index in range(HEADING_BINS)]
    bins.sort(key=lambda heading: abs(wrap(heading - desired)))
    return bins


def nearest_free_heading(costmap, x: float, y: float, desired: float, *,
                         footprint: dict | None = None,
                         reference: float | None = None):
    """Free heading at ``(x, y)``, nearest to ``desired`` then ``reference``.

    The requested insert heading is kept when that footprint is free.  If it
    is not -- the 6 m aisle handoff projected along west/east lands in the
    opposite rack -- walk the heading lattice from the start heading outward
    and take the first free bin.
    """
    footprint = dict(footprint or {})
    desired = wrap(desired)
    if costmap.pose_is_free(x, y, desired, **footprint):
        return desired
    preferred = wrap(reference if reference is not None else desired)
    for heading in heading_bins_nearest(preferred):
        if costmap.pose_is_free(x, y, heading, **footprint):
            return heading
    return None


def resolve_planning_goal(costmap, start, goal, handoff: float, *,
                          footprint: dict | None = None):
    """Choose a reachable planning pose from ``start`` toward ``goal``.

    Returns ``((x, y, heading), used_handoff)`` or ``None`` if no free
    heading exists at the goal cell.
    """
    footprint = dict(footprint or {})
    x, y = float(goal[0]), float(goal[1])
    desired = nearest_heading(start[2], goal[2])
    heading = nearest_free_heading(
        costmap, x, y, desired, footprint=footprint, reference=start[2])
    if heading is None:
        return None
    remaining = max(0.0, float(handoff))
    while remaining > 1e-6:
        track = (x - remaining * math.cos(heading),
                 y - remaining * math.sin(heading),
                 heading)
        if costmap.pose_is_free(*track, **footprint):
            return track, remaining
        remaining = max(0.0, remaining - 0.5)
    if costmap.pose_is_free(x, y, heading, **footprint):
        return (x, y, heading), 0.0
    return None


@dataclass(order=True, frozen=True)
class _QueueEntry:
    priority: float
    counter: int
    node_id: int = field(compare=False)


@dataclass(frozen=True)
class _Record:
    state: tuple[float, float, float]
    parent_id: int | None
    gear: int
    steer: float
    cost: float


def _key(costmap, x: float, y: float, heading: float, gear: int):
    row, col = costmap.world_to_cell(x, y)
    heading_bin = int(
        (wrap(heading) + math.pi) / (2.0 * math.pi) * HEADING_BINS
    ) % HEADING_BINS
    # Gear changes have a non-zero cost, so forward and reverse arrivals are
    # distinct search states.  Omitting gear here can discard the only valid
    # continuation at a cusp.
    return row, col, heading_bin, int(math.copysign(1, gear)) if gear else 0


def _motions(steer_samples: int = 5, allow_reverse: bool = True):
    if steer_samples < 3 or steer_samples % 2 == 0:
        raise ValueError("steer_samples must be an odd integer >= 3")
    steers = np.linspace(-STEER_MAX, STEER_MAX, steer_samples)
    gears = (1, -1) if allow_reverse else (1,)
    return [(gear, float(steer)) for gear in gears for steer in steers]


def _propagate(state, gear: int, steer: float,
               distance: float = STEP) -> tuple[float, float, float]:
    """Integrate one exact constant-curvature primitive.

    ``distance`` is a positive arc length and ``gear`` supplies its sign.  The
    unwrapped heading delta is used in the position integral, which avoids the
    classic 179-degree to -179-degree midpoint bug.
    """
    if gear not in (-1, 1):
        raise ValueError("gear must be -1 or +1")
    if not math.isfinite(distance) or distance < 0.0:
        raise ValueError("distance must be finite and non-negative")
    x, y, heading = (float(value) for value in state[:3])
    if not all(math.isfinite(value) for value in (x, y, heading, steer)):
        raise ValueError("state and steer must be finite")
    steer = float(np.clip(steer, -STEER_MAX, STEER_MAX))
    signed_distance = distance * gear
    curvature = YAW_FROM_STEER * math.tan(steer)
    delta = curvature * signed_distance
    if abs(curvature) < 1e-12:
        longitudinal = signed_distance
        lateral = 0.0
    else:
        # The fitted curvature is for the base-origin arc.  Recover the signed
        # ICR distance from the front axle, rotate the rigid body about that
        # ICR, then subtract the base-to-front offset.  At full lock this gives
        # the measured 90-degree displacement: about 1.68 m along the initial
        # heading and only centimetres along the final heading.
        base_radius = 1.0 / abs(curvature)
        if base_radius <= BASE_TO_FRONT_AXLE:
            raise ValueError("fitted turn radius is inside the front axle offset")
        front_radius = math.copysign(
            math.sqrt(base_radius * base_radius
                      - BASE_TO_FRONT_AXLE * BASE_TO_FRONT_AXLE),
            curvature,
        )
        longitudinal = (
            front_radius * math.sin(delta)
            + BASE_TO_FRONT_AXLE * (1.0 - math.cos(delta))
        )
        lateral = (
            front_radius * (1.0 - math.cos(delta))
            - BASE_TO_FRONT_AXLE * math.sin(delta)
        )
    cos_h, sin_h = math.cos(heading), math.sin(heading)
    nx = x + longitudinal * cos_h - lateral * sin_h
    ny = y + longitudinal * sin_h + lateral * cos_h
    return nx, ny, wrap(heading + delta)


def _motion_samples(state, gear: int, steer: float, *,
                    distance: float = STEP,
                    spacing: float = 0.05) -> Iterable[tuple[float, float, float]]:
    if not math.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("spacing must be a positive finite value")
    count = max(1, int(math.ceil(distance / spacing)))
    for index in range(1, count + 1):
        yield _propagate(state, gear, steer, distance * index / count)


def _motion_is_free(costmap, state, gear: int, steer: float, *,
                    distance: float = STEP, footprint: dict | None = None) -> bool:
    footprint = footprint or {}
    spacing = min(0.075, float(costmap.resolution) * 0.5)
    return all(
        costmap.pose_is_free(*sample, **footprint)
        for sample in _motion_samples(
            state, gear, steer, distance=distance, spacing=spacing
        )
    )


def _heuristic(state, goal) -> float:
    distance = math.hypot(state[0] - goal[0], state[1] - goal[1])
    heading = abs(wrap(state[2] - goal[2]))
    return distance + 1.2 * heading * MIN_TURN_RADIUS


def plan(costmap, start, goal, *, max_expansions: int = 240_000,
         goal_tolerance: float = 0.35,
         heading_tolerance: float = math.radians(5.0),
         steer_samples: int = 5, allow_reverse: bool = True,
         footprint: dict | None = None):
    """Plan from ``start`` to ``goal``.

    Args:
        costmap: :class:`costmap.CostMap`-compatible query object.
        start/goal: ``(x, y, heading)`` in metres/radians.
        allow_reverse: if false, expands forward primitives only.  The first
            loaded smoke run should keep this false.
        footprint: optional dimensions forwarded to
            ``costmap.pose_is_free``.

    Returns:
        ``(path, expansions)`` where path is a list of
        ``(x, y, heading, gear)``.  ``path`` is ``None`` on a clean planning
        failure.  Invalid, occupied, or out-of-bounds endpoints fail closed
        without entering the search.
    """
    footprint = dict(footprint or {})
    try:
        start = tuple(float(value) for value in start[:3])
        goal = tuple(float(value) for value in goal[:3])
    except (TypeError, ValueError, IndexError):
        return None, 0
    if len(start) != 3 or len(goal) != 3:
        return None, 0
    if not all(math.isfinite(value) for value in start + goal):
        return None, 0
    if max_expansions <= 0 or goal_tolerance < 0.0 or heading_tolerance < 0.0:
        raise ValueError("planning limits and tolerances must be non-negative")
    if (not costmap.pose_is_free(*start, **footprint)
            or not costmap.pose_is_free(*goal, **footprint)):
        return None, 0

    motions = _motions(steer_samples, allow_reverse)
    records: list[_Record] = [
        _Record(start, None, 0, 0.0, 0.0)
    ]
    start_key = _key(costmap, *start, 0)
    best_cost = {start_key: 0.0}
    open_heap = [_QueueEntry(_heuristic(start, goal), 0, 0)]
    counter = 0
    expansions = 0

    while open_heap and expansions < max_expansions:
        entry = heapq.heappop(open_heap)
        node = records[entry.node_id]
        node_key = _key(costmap, *node.state, node.gear)
        if node.cost > best_cost.get(node_key, math.inf) + 1e-9:
            continue
        expansions += 1
        x, y, heading = node.state
        if (math.hypot(x - goal[0], y - goal[1]) <= goal_tolerance
                and abs(wrap(heading - goal[2])) <= heading_tolerance):
            return _reconstruct(records, entry.node_id), expansions

        for gear, steer in motions:
            if not _motion_is_free(
                costmap, node.state, gear, steer, footprint=footprint
            ):
                continue
            next_state = _propagate(node.state, gear, steer)
            proximity = costmap.cost(next_state[0], next_state[1])
            step_cost = STEP
            if gear < 0:
                step_cost += REVERSE_PENALTY * STEP
            if node.gear and gear != node.gear:
                step_cost += SWITCH_PENALTY
            step_cost += STEER_PENALTY * abs(steer - node.steer)
            step_cost += COST_WEIGHT * proximity * STEP
            new_cost = node.cost + step_cost
            next_key = _key(costmap, *next_state, gear)
            if new_cost >= best_cost.get(next_key, math.inf) - 1e-9:
                continue
            best_cost[next_key] = new_cost
            records.append(_Record(
                next_state, entry.node_id, gear, steer, new_cost
            ))
            next_id = len(records) - 1
            counter += 1
            heapq.heappush(open_heap, _QueueEntry(
                new_cost + _heuristic(next_state, goal), counter, next_id
            ))
    return None, expansions


def _reconstruct(records: list[_Record], node_id: int):
    path = []
    while node_id is not None:
        node = records[node_id]
        path.append((*node.state, node.gear))
        node_id = node.parent_id
    path.reverse()
    # The initial state has no arrival gear.  Give it the first primitive's
    # gear so the tracker does not invent a zero-gear segment.
    first_gear = path[1][3] if len(path) > 1 else 1
    path[0] = (*path[0][:3], first_gear)
    return path


# ---------------------------------------------------------------- tracking


class PurePursuit:
    """Track a Hybrid A* path without crossing forward/reverse cusps."""

    def __init__(self, path, lookahead: float = 1.2,
                 wheelbase_gain: float | None = None, *, goal=None,
                 front_axle_offset: float = BASE_TO_FRONT_AXLE,
                 position_tolerance: float = 0.25,
                 heading_tolerance: float = math.radians(5.0),
                 cusp_tolerance: float = 0.25, cusp_hold_steps: int = 5,
                 finish_hold_steps: int = 3,
                 overshoot_radius: float = 1.3,
                 overshoot_bearing: float = math.radians(100.0)):
        self.path = [tuple(point) for point in path]
        if not self.path:
            raise ValueError("path must not be empty")
        if any(len(point) < 4 for point in self.path):
            raise ValueError("path points must be (x, y, heading, gear)")
        if lookahead <= 0.0:
            raise ValueError("lookahead must be positive")
        self.lookahead = float(lookahead)
        self.gain = float(wheelbase_gain or (1.0 / YAW_FROM_STEER))
        self.front_axle_offset = float(front_axle_offset)
        if self.front_axle_offset < 0.0:
            raise ValueError("front_axle_offset must be non-negative")
        self.position_tolerance = float(position_tolerance)
        self.heading_tolerance = float(heading_tolerance)
        self.cusp_tolerance = float(cusp_tolerance)
        self.cusp_hold_steps = max(1, int(cusp_hold_steps))
        self.finish_hold_steps = max(1, int(finish_hold_steps))
        # Anti-orbit: a goal this close and this far behind the beam has been
        # passed, not missed.  1.3 m is the collector's own figure, comfortably
        # outside the 0.87 m minimum turning circle.
        self.overshoot_radius = float(overshoot_radius)
        self.overshoot_bearing = float(overshoot_bearing)
        self.goal = tuple(goal[:3]) if goal is not None else self.path[-1][:3]

        self.segments = self._build_segments()
        self.segment_index = 0
        self.index = self.segments[0][0]
        self.finished = False
        self.at_cusp = False
        self.cusp_stop_count = 0
        self._cusp_holds = 0
        self._finish_holds = 0
        self.passed_goal = False

    def _build_segments(self):
        gears = [1 if point[3] >= 0 else -1 for point in self.path]
        segments = []
        start = 0
        for index in range(1, len(gears)):
            if gears[index] != gears[index - 1]:
                segments.append((start, index - 1, gears[index - 1]))
                start = index
        segments.append((start, len(gears) - 1, gears[-1]))
        return segments

    @property
    def current_gear(self) -> int:
        return self.segments[self.segment_index][2]

    def _pose_values(self, pose):
        if len(pose) >= 4:
            return float(pose[0]), float(pose[1]), float(pose[3])
        if len(pose) == 3:
            return float(pose[0]), float(pose[1]), float(pose[2])
        raise ValueError("pose must be (x,y,heading) or (x,y,yaw,heading)")

    def _tracking_xy(self, index: int) -> tuple[float, float]:
        point = self.path[index]
        return (
            point[0] + self.front_axle_offset * math.cos(point[2]),
            point[1] + self.front_axle_offset * math.sin(point[2]),
        )

    def _target_index(self, x: float, y: float, *, front_axle: bool) -> int:
        start, end, _gear = self.segments[self.segment_index]
        self.index = min(max(self.index, start), end)

        def point_xy(index):
            return self._tracking_xy(index) if front_axle else self.path[index][:2]

        nearest = min(
            range(self.index, end + 1),
            key=lambda idx: math.hypot(
                point_xy(idx)[0] - x, point_xy(idx)[1] - y),
        )
        self.index = max(self.index, nearest)
        target_index = self.index
        target_x, target_y = point_xy(target_index)
        accumulated = math.hypot(
            target_x - x, target_y - y,
        )
        while target_index < end and accumulated < self.lookahead:
            next_index = target_index + 1
            current_x, current_y = point_xy(target_index)
            next_x, next_y = point_xy(next_index)
            accumulated += math.hypot(
                next_x - current_x, next_y - current_y,
            )
            target_index = next_index
        return target_index

    def target(self, x: float, y: float):
        """Return a base-pose lookahead point within the current gear segment."""
        target_index = self._target_index(x, y, front_axle=False)
        return self.path[target_index]

    def goal_errors(self, pose) -> tuple[float, float]:
        x, y, heading = self._pose_values(pose)
        return (
            math.hypot(self.goal[0] - x, self.goal[1] - y),
            abs(wrap(self.goal[2] - heading)),
        )

    def command(self, pose, speed: float = 0.8):
        """Return semantic ``(velocity, steering)`` for the current segment.

        A gear cusp produces at least ``cusp_hold_steps`` consecutive zero
        commands.  Steering for reverse is sign-corrected to match the fitted
        plant model rather than reusing the forward steering sign.
        """
        if self.finished:
            return 0.0, 0.0
        if not math.isfinite(speed) or speed <= 0.0:
            raise ValueError("speed must be a positive finite magnitude")
        x, y, heading = self._pose_values(pose)
        start, end, gear = self.segments[self.segment_index]
        segment_tail = self.path[end]
        tail_distance = math.hypot(segment_tail[0] - x, segment_tail[1] - y)

        if self.segment_index < len(self.segments) - 1:
            if tail_distance <= self.cusp_tolerance:
                self.at_cusp = True
                self._cusp_holds += 1
                self.cusp_stop_count += 1
                if self._cusp_holds >= self.cusp_hold_steps:
                    self.segment_index += 1
                    self.index = self.segments[self.segment_index][0]
                    self._cusp_holds = 0
                return 0.0, 0.0
        else:
            position_error, heading_error = self.goal_errors((x, y, heading))
            if (position_error <= self.position_tolerance
                    and heading_error <= self.heading_tolerance):
                self.at_cusp = False
                self._finish_holds += 1
                if self._finish_holds >= self.finish_hold_steps:
                    self.finished = True
                return 0.0, 0.0
            # Passed the goal without meeting the heading tolerance.  Pure
            # pursuit cannot fix heading in place -- it can only drive an arc --
            # so demanding both before finishing makes it orbit a goal it has
            # already reached.  Measured in runs/fullnonpriv4: three laps around
            # the tracking goal, heading sweeping the full 360 deg, until the
            # footprint gate caught the truck against the rack.  This is the
            # anti-orbit rule the collector's own follow_waypoints already
            # carries; the radius is a little over the 0.87 m minimum turning
            # circle, inside which the goal is unreachable by construction.
            if position_error <= self.overshoot_radius:
                bearing = wrap(math.atan2(self.goal[1] - y, self.goal[0] - x)
                               - (heading if gear > 0 else wrap(heading + math.pi)))
                if abs(bearing) > self.overshoot_bearing:
                    self.at_cusp = False
                    self.passed_goal = True
                    self.finished = True
                    return 0.0, 0.0

        self.at_cusp = False
        # Track the non-steering front axle, whose velocity is aligned with
        # body heading.  Pure pursuit on the base origin assumes a unicycle and
        # is invalid for this rear-steered geometry.
        front_x = x + self.front_axle_offset * math.cos(heading)
        front_y = y + self.front_axle_offset * math.sin(heading)
        target_index = self._target_index(
            front_x, front_y, front_axle=True
        )
        tx, ty = self._tracking_xy(target_index)
        dx, dy = tx - front_x, ty - front_y
        reference = heading if gear > 0 else wrap(heading + math.pi)
        alpha = wrap(math.atan2(dy, dx) - reference)
        distance = max(math.hypot(dx, dy), 1e-3)
        travel_curvature = 2.0 * math.sin(alpha) / distance
        steer = math.atan(travel_curvature * self.gain * gear)
        steer = float(np.clip(steer, -STEER_MAX, STEER_MAX))
        magnitude = min(float(speed), max(0.12, 0.8 * tail_distance))
        return magnitude * gear, steer


def path_length(path) -> float:
    return sum(
        math.hypot(
            path[index + 1][0] - path[index][0],
            path[index + 1][1] - path[index][1],
        )
        for index in range(len(path) - 1)
    )


def gear_changes(path) -> int:
    return sum(
        1 for index in range(len(path) - 1)
        if (path[index][3] >= 0) != (path[index + 1][3] >= 0)
    )

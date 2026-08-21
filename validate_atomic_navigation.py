"""Offline safety gate for the ForkSentinel atomic navigation stack.

This script deliberately has no Isaac Sim dependency.  It validates the
planner/controller contracts that must hold before an A4 -> B4 simulation is
allowed to start, then plans two handoff routes on the face-derived warehouse
map.  A machine-readable JSON report is always written; any failed check makes
the process exit non-zero.

Usage::

    python validate_atomic_navigation.py \
        --mesh mesh_occupancy.npz --out atomic_navigation_gate.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

import costmap as costmap_module
import nav_planner as planner


EPSILON = 1.0e-9


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


@dataclass
class CheckResult:
    name: str
    passed: bool
    duration_s: float
    details: dict[str, Any]


class GateFailure(AssertionError):
    """An expected navigation safety contract was not satisfied."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GateFailure(message)


def _run_check(name: str, function: Callable[[], dict[str, Any]]) -> CheckResult:
    started = time.perf_counter()
    try:
        details = function() or {}
        return CheckResult(name, True, time.perf_counter() - started, details)
    except Exception as exc:  # report every gate instead of hiding later faults
        return CheckResult(
            name,
            False,
            time.perf_counter() - started,
            {
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(limit=8),
            },
        )


def _open_costmap(size_m: float = 30.0, resolution: float = 0.10):
    cells = int(round(size_m / resolution))
    occupancy = np.zeros((cells, cells), dtype=bool)
    return costmap_module.CostMap(
        (-size_m / 2.0, -size_m / 2.0),
        resolution,
        occupancy,
        np.zeros_like(occupancy, dtype=np.float32),
    )


def _blocked_costmap(x: float, y: float):
    grid = _open_costmap()
    row, col = grid.world_to_cell(x, y)
    _require(grid.in_bounds(row, col), "test obstacle is outside synthetic map")
    grid.occupancy[row, col] = True
    grid.inflated[row, col] = 1.0
    return grid


def _call_plan(costmap, start, goal, **kwargs):
    result = planner.plan(costmap, start, goal, **kwargs)
    _require(
        isinstance(result, tuple) and len(result) == 2,
        "plan must return the stable (path, expansions) pair",
    )
    path, expansions = result
    return path, int(expansions)


def _normalise_path(path) -> list[tuple[float, float, float, int]]:
    _require(path is not None, "planner returned no path")
    output = []
    for index, point in enumerate(path):
        _require(len(point) >= 4, f"path point {index} lacks (x,y,heading,gear)")
        x, y, heading, gear = point[:4]
        values = (float(x), float(y), float(heading))
        _require(all(math.isfinite(value) for value in values),
                 f"path point {index} contains a non-finite value")
        gear = int(gear)
        _require(gear in (-1, 1), f"path point {index} has invalid gear {gear}")
        output.append((values[0], values[1], _wrap(values[2]), gear))
    _require(len(output) >= 2, "path must contain start and at least one successor")
    return output


def _interpolated_footprint_audit(costmap, path, spacing: float | None = None):
    if spacing is None:
        spacing = min(0.075, float(costmap.resolution) * 0.5)
    samples = 0
    minimum_head_cost = 1.0
    for segment_index in range(len(path) - 1):
        first, second = path[segment_index], path[segment_index + 1]
        distance = math.hypot(second[0] - first[0], second[1] - first[1])
        heading_delta = _wrap(second[2] - first[2])
        count = max(1, int(math.ceil(distance / spacing)))
        for sample_index in range(count + 1):
            fraction = sample_index / count
            x = first[0] + fraction * (second[0] - first[0])
            y = first[1] + fraction * (second[1] - first[1])
            heading = _wrap(first[2] + fraction * heading_delta)
            samples += 1
            minimum_head_cost = min(minimum_head_cost, costmap.cost(x, y))
            if not costmap.pose_is_free(x, y, heading):
                raise GateFailure(
                    "oriented forklift footprint collides between path points "
                    f"{segment_index} and {segment_index + 1} at fraction "
                    f"{fraction:.3f}: pose=({x:.3f},{y:.3f},{heading:.3f})"
                )
    return {"interpolated_pose_samples": samples,
            "minimum_base_cell_cost": minimum_head_cost}


def _path_geometry_audit(costmap, path, start, goal,
                         goal_tolerance: float, heading_tolerance: float):
    path = _normalise_path(path)
    start_error = math.hypot(path[0][0] - start[0], path[0][1] - start[1])
    start_heading_error = abs(_wrap(path[0][2] - start[2]))
    _require(start_error <= 1.0e-6 and start_heading_error <= 1.0e-6,
             "reconstructed path does not preserve the exact start state")

    goal_error = math.hypot(path[-1][0] - goal[0], path[-1][1] - goal[1])
    goal_heading_error = abs(_wrap(path[-1][2] - goal[2]))
    _require(goal_error <= goal_tolerance + 1.0e-7,
             f"goal position error {goal_error:.4f} exceeds {goal_tolerance:.4f}")
    _require(goal_heading_error <= heading_tolerance + 1.0e-7,
             "goal heading error "
             f"{math.degrees(goal_heading_error):.3f} deg exceeds "
             f"{math.degrees(heading_tolerance):.3f} deg")

    step_limit = float(getattr(planner, "STEP", 0.45)) * 1.05 + 1.0e-6
    curvature_limit = (
        float(planner.YAW_FROM_STEER)
        * math.tan(float(planner.STEER_MAX))
    )
    maximum_step = 0.0
    maximum_curvature = 0.0
    for index in range(len(path) - 1):
        first, second = path[index], path[index + 1]
        distance = math.hypot(second[0] - first[0], second[1] - first[1])
        _require(distance > 1.0e-8,
                 f"zero-length/discontinuous duplicate at path segment {index}")
        maximum_step = max(maximum_step, distance)
        _require(distance <= step_limit,
                 f"segment {index} length {distance:.4f} exceeds {step_limit:.4f}")
        curvature = abs(_wrap(second[2] - first[2])) / distance
        maximum_curvature = max(maximum_curvature, curvature)
        # Chord length is slightly shorter than arc length.  Five percent is
        # ample for the largest permitted primitive while remaining fail-closed.
        _require(curvature <= curvature_limit * 1.05 + 1.0e-6,
                 f"segment {index} curvature {curvature:.4f} exceeds vehicle "
                 f"limit {curvature_limit:.4f}")

    audit_spacing = min(0.075, float(costmap.resolution) * 0.5)
    footprint = _interpolated_footprint_audit(
        costmap, path, spacing=audit_spacing
    )
    _require(costmap.path_is_free(path, spacing=audit_spacing),
             "CostMap.path_is_free disagrees with the swept-footprint gate")
    return {
        "points": len(path),
        "path_length_m": planner.path_length(path),
        "gear_changes": planner.gear_changes(path),
        "start_error_m": start_error,
        "start_heading_error_deg": math.degrees(start_heading_error),
        "goal_error_m": goal_error,
        "goal_heading_error_deg": math.degrees(goal_heading_error),
        "maximum_segment_m": maximum_step,
        "maximum_curvature_per_m": maximum_curvature,
        "curvature_limit_per_m": curvature_limit,
        **footprint,
    }


def _closed_loop_replay(costmap, path, start, goal, *, speed: float):
    """Replay the public tracker through the planner's rear-steer plant."""
    tracker = planner.PurePursuit(
        path,
        lookahead=0.8,
        wheelbase_gain=1.2,
        goal=goal,
        position_tolerance=0.25,
        heading_tolerance=math.radians(5.0),
        finish_hold_steps=5,
    )
    pose = tuple(float(value) for value in start)
    minimum_clearance = math.inf
    for step_index in range(30_000):
        velocity, steer = tracker.command(pose, speed=speed)
        gear = -1 if velocity < 0.0 else 1
        pose = planner._propagate(
            pose, gear, steer, abs(float(velocity)) / 60.0
        )
        minimum_clearance = min(
            minimum_clearance, costmap.pose_clearance(*pose)
        )
        _require(
            costmap.pose_is_free(*pose),
            "closed-loop tracker left the collision-free map at "
            f"step {step_index}: {pose}",
        )
        if tracker.finished:
            position_error = math.hypot(
                pose[0] - goal[0], pose[1] - goal[1]
            )
            heading_error = abs(_wrap(pose[2] - goal[2]))
            _require(position_error <= 0.25 + 1e-8,
                     "closed-loop replay stopped outside position gate")
            _require(heading_error <= math.radians(5.0) + 1e-8,
                     "closed-loop replay stopped outside heading gate")
            return {
                "steps_60hz": step_index + 1,
                "duration_s": (step_index + 1) / 60.0,
                "end_pose": pose,
                "position_error_m": position_error,
                "heading_error_deg": math.degrees(heading_error),
                "minimum_clearance_m": minimum_clearance,
            }
    raise GateFailure("closed-loop tracker did not finish within 30000 steps")


def check_nearest_heading() -> dict[str, Any]:
    """The planner must take the heading nearest the truck, not a forced 90 deg."""
    north = math.pi / 2.0
    west = math.pi
    snapped = planner.nearest_heading(north, west)
    _require(abs(_wrap(snapped - west)) < 1e-9,
             "nearest wrap of west must still be west")
    _require(abs(snapped - (north + math.pi / 2.0)) < 1e-9,
             "west must be expressed on the branch nearest north")
    grid = _open_costmap()
    heading = planner.nearest_free_heading(grid, 0.0, 0.0, west, reference=north)
    _require(heading is not None, "open map must have a free heading")
    _require(abs(_wrap(heading - west)) < 1e-9,
             "free insert heading must be kept when the footprint is clear")
    resolved = planner.resolve_planning_goal(
        grid, (0.0, -4.0, north), (0.0, 0.0, west), 6.0)
    _require(resolved is not None, "open-map 6 m handoff must resolve")
    track, used = resolved
    _require(abs(used - 6.0) < 1e-9, "open-map handoff should stay 6 m")
    _require(abs(_wrap(track[2] - west)) < 1e-9, "open-map heading should stay west")
    return {
        "snapped_west": snapped,
        "free_heading": heading,
        "handoff_m": used,
    }


def check_wrap_crossing() -> dict[str, Any]:
    """A +179 deg left arc must still travel west after heading wraps negative."""
    _require(hasattr(planner, "_propagate"),
             "nav_planner._propagate is required for deterministic primitive gates")
    start = (0.0, 0.0, math.radians(179.0))
    result = planner._propagate(start, 1, planner.STEER_MAX, planner.STEP)
    _require(len(result) >= 3, "_propagate must return at least (x,y,heading)")
    x, y, heading = map(float, result[:3])
    delta = _wrap(heading - start[2])
    forward_projection = (
        x * math.cos(start[2]) + y * math.sin(start[2])
    )
    _require(heading < 0.0,
             "test primitive did not cross from +pi to -pi as intended")
    _require(delta > 0.0,
             "wrapped left-steer heading delta must remain positive")
    _require(x < -0.5 * planner.STEP,
             f"wrapped primitive moved in the wrong x direction: x={x:.4f}")
    # The base origin sits behind the fixed front axle, so a rear-steer arc has
    # a real lateral component.  It must still make strong forward progress;
    # requiring unicycle-like 85% projection would reject the measured rigid
    # geometry itself.
    _require(forward_projection > 0.70 * planner.STEP,
             "wrapped rear-steer primitive lost forward progress")
    _require(abs(math.hypot(x, y) - planner.STEP) <= 0.05 * planner.STEP,
             "primitive chord length is inconsistent with STEP")
    return {
        "start_heading_deg": math.degrees(start[2]),
        "end_heading_deg": math.degrees(heading),
        "wrapped_delta_deg": math.degrees(delta),
        "end_xy": [x, y],
        "forward_projection_m": forward_projection,
    }


def check_reverse_steering_sign() -> dict[str, Any]:
    """Backing toward vehicle-left needs positive steer for this plant model."""
    reverse_path = [
        (0.0, 0.0, 0.0, -1),
        (-0.50, 0.25, -0.20, -1),
        (-1.00, 0.50, -0.40, -1),
    ]
    tracker = planner.PurePursuit(reverse_path, lookahead=0.10)
    velocity, steer = tracker.command((0.0, 0.0, 0.0, 0.0), speed=0.8)
    _require(velocity < 0.0, "reverse segment must command negative velocity")
    _require(steer > 0.0,
             "reverse steering sign is inverted; expected positive steer when "
             "the reverse travel target is vehicle-left")
    _require(abs(steer) <= planner.STEER_MAX + EPSILON,
             "reverse steering exceeds STEER_MAX")
    return {
        "velocity": velocity,
        "steer_rad": steer,
        "steer_deg": math.degrees(steer),
    }


def check_cusp_stop_contract() -> dict[str, Any]:
    """Lookahead may not cross gear segments and every cusp must visibly stop."""
    path = [
        (0.00, 0.0, 0.0, 1),
        (0.50, 0.0, 0.0, 1),
        (1.00, 0.0, 0.0, 1),
        (0.75, 0.0, 0.0, -1),
        (0.25, 0.0, 0.0, -1),
    ]
    tracker = planner.PurePursuit(path, lookahead=2.0)
    initial_velocity, initial_steer = tracker.command(
        (0.0, 0.0, 0.0, 0.0), speed=0.8
    )
    _require(initial_velocity > 0.0,
             "lookahead crossed the forward/reverse cusp before reaching it")

    hold_steps = int(getattr(tracker, "cusp_hold_steps", 1))
    commands = []
    for _ in range(max(hold_steps + 3, 4)):
        commands.append(tracker.command((1.0, 0.0, 0.0, 0.0), speed=0.8))
    leading_stops = 0
    for velocity, steer in commands:
        if abs(velocity) <= EPSILON and abs(steer) <= EPSILON:
            leading_stops += 1
        else:
            break
    _require(leading_stops >= hold_steps,
             f"cusp exposed only {leading_stops} stop steps, expected {hold_steps}")
    _require(any(velocity < 0.0 for velocity, _ in commands[leading_stops:]),
             "tracker never entered the reverse segment after the cusp stop")
    _require(int(getattr(tracker, "cusp_stop_count", 0)) >= 1,
             "tracker did not record the observable cusp stop")
    _require(int(getattr(tracker, "segment_index", -1)) >= 1,
             "tracker did not advance to the second gear segment")
    return {
        "initial_command": [initial_velocity, initial_steer],
        "cusp_commands": commands,
        "required_hold_steps": hold_steps,
        "observed_leading_stop_steps": leading_stops,
        "cusp_stop_count": int(getattr(tracker, "cusp_stop_count", 0)),
        "final_segment_index": int(getattr(tracker, "segment_index", -1)),
        "final_current_gear": int(getattr(tracker, "current_gear", 0)),
    }


def check_fail_closed_preflight() -> dict[str, Any]:
    cases = []

    # Each obstacle hits the oriented footprint while leaving the base centre
    # itself free.  This specifically guards against centre-point planning.
    start = (0.0, 0.0, 0.0)
    goal = (3.0, 0.0, 0.0)
    obstacle_offset = float(costmap_module.VEHICLE_FRONT) - 0.05
    start_grid = _blocked_costmap(start[0] + obstacle_offset, start[1])
    goal_grid = _blocked_costmap(goal[0] + obstacle_offset, goal[1])

    inputs = [
        ("occupied_start_footprint", start_grid, start, goal),
        ("occupied_goal_footprint", goal_grid, start, goal),
        ("out_of_bounds_start", _open_costmap(), (-15.05, 0.0, 0.0), goal),
        ("out_of_bounds_goal", _open_costmap(), start, (15.05, 0.0, 0.0)),
    ]
    for name, grid, case_start, case_goal in inputs:
        path, expansions = _call_plan(
            grid,
            case_start,
            case_goal,
            max_expansions=2_000,
            goal_tolerance=0.10,
            heading_tolerance=math.radians(3.0),
            allow_reverse=False,
        )
        _require(path is None, f"{name} returned a path instead of failing closed")
        _require(expansions == 0,
                 f"{name} expanded {expansions} nodes before preflight rejection")
        cases.append({"name": name, "path": None, "expansions": expansions})
    return {"cases": cases}


def check_determinism() -> dict[str, Any]:
    grid = _open_costmap()
    start = (-2.0, 0.0, 0.0)
    goal = (2.0, 0.0, 0.0)
    kwargs = dict(
        max_expansions=5_000,
        goal_tolerance=0.25,
        heading_tolerance=math.radians(3.0),
        allow_reverse=False,
    )
    first_path, first_expansions = _call_plan(grid, start, goal, **kwargs)
    second_path, second_expansions = _call_plan(grid, start, goal, **kwargs)
    first = _normalise_path(first_path)
    second = _normalise_path(second_path)
    _require(first_expansions == second_expansions,
             "identical inputs produced different expansion counts")
    _require(len(first) == len(second),
             "identical inputs produced different path lengths")
    _require(np.array_equal(np.asarray(first), np.asarray(second)),
             "identical inputs produced numerically different paths")
    geometry = _path_geometry_audit(
        grid, first, start, goal, 0.25, math.radians(3.0)
    )
    return {"expansions": first_expansions, **geometry}


REAL_HANDOFFS = (
    {
        "name": "spawn_to_a4_pre_turn_unloaded",
        "start": (-4.3854, 2.9924, math.pi),
        "goal": (-5.9590, 13.9510, math.pi / 2.0),
        "allow_reverse": False,
    },
    {
        "name": "a4_transport_corridor_to_b4_pre_turn_loaded",
        "start": (-5.9020, 9.2770, 0.0),
        "goal": (3.1050, 13.9510, math.pi / 2.0),
        "allow_reverse": False,
        "planning_clearance_m": 0.15,
    },
)


def check_real_handoffs(costmap, max_expansions: int) -> dict[str, Any]:
    case_reports = []
    for case in REAL_HANDOFFS:
        start = case["start"]
        goal = case["goal"]
        goal_tolerance = 0.25
        heading_tolerance = math.radians(5.0)
        _require(costmap.pose_is_free(*start),
                 f"{case['name']} start footprint is occupied on mesh map")
        _require(costmap.pose_is_free(*goal),
                 f"{case['name']} goal footprint is occupied on mesh map")
        started = time.perf_counter()
        path, expansions = _call_plan(
            costmap,
            start,
            goal,
            max_expansions=max_expansions,
            goal_tolerance=goal_tolerance,
            heading_tolerance=heading_tolerance,
            allow_reverse=case["allow_reverse"],
            footprint={
                "clearance": float(case.get("planning_clearance_m", 0.15))
            },
        )
        elapsed = time.perf_counter() - started
        geometry = _path_geometry_audit(
            costmap, path, start, goal, goal_tolerance, heading_tolerance
        )
        replay = _closed_loop_replay(
            costmap, path, start, goal,
            speed=(0.55 if "loaded" in case["name"] else 0.60),
        )
        case_reports.append({
            "name": case["name"],
            "start": start,
            "goal": goal,
            "allow_reverse": case["allow_reverse"],
            "expansions": expansions,
            "planning_time_s": elapsed,
            "closed_loop_replay": replay,
            **geometry,
        })
    return {"cases": case_reports}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, default=Path("mesh_occupancy.npz"))
    parser.add_argument("--out", type=Path,
                        default=Path("atomic_navigation_gate.json"))
    parser.add_argument("--max-expansions", type=int, default=180_000,
                        help="maximum expansions for each real warehouse case")
    args = parser.parse_args(argv)

    started_at = time.time()
    results: list[CheckResult] = []
    results.append(_run_check("nearest_planning_heading", check_nearest_heading))
    results.append(_run_check("heading_wrap_across_pi", check_wrap_crossing))
    results.append(_run_check("reverse_steering_sign", check_reverse_steering_sign))
    results.append(_run_check("gear_cusp_segment_and_stop", check_cusp_stop_contract))
    results.append(_run_check("start_goal_fail_closed", check_fail_closed_preflight))
    results.append(_run_check("planner_determinism", check_determinism))

    mesh_path = args.mesh.resolve()
    try:
        warehouse_map = costmap_module.build_from_mesh(mesh_path)
        map_details = {
            "path": str(mesh_path),
            "sha256": _sha256(mesh_path),
            "shape": list(warehouse_map.shape),
            "origin": list(warehouse_map.origin),
            "resolution_m": warehouse_map.resolution,
            "occupied_cells": int(warehouse_map.occupancy.sum()),
        }
        results.append(_run_check(
            "real_warehouse_handoff_plans",
            lambda: check_real_handoffs(warehouse_map, args.max_expansions),
        ))
    except Exception as exc:
        map_details = {
            "path": str(mesh_path),
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        results.append(CheckResult(
            "real_warehouse_handoff_plans",
            False,
            0.0,
            {"error": "could not load face-derived mesh costmap", **map_details},
        ))

    overall_pass = all(result.passed for result in results)
    report = {
        "schema": "forksentinel_atomic_navigation_gate_v1",
        "overall_pass": overall_pass,
        "started_unix_s": started_at,
        "duration_s": time.time() - started_at,
        "python": sys.version,
        "planner": {
            "path": str(Path(planner.__file__).resolve()),
            "sha256": _sha256(Path(planner.__file__).resolve()),
            "step_m": float(planner.STEP),
            "steer_max_deg": math.degrees(float(planner.STEER_MAX)),
            "minimum_turn_radius_m": float(planner.MIN_TURN_RADIUS),
        },
        "costmap": map_details,
        "checks": [
            {
                "name": result.name,
                "passed": result.passed,
                "duration_s": result.duration_s,
                "details": result.details,
            }
            for result in results
        ],
        "failed_checks": [result.name for result in results if not result.passed],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(_jsonable(report), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "overall_pass": overall_pass,
        "report": str(args.out.resolve()),
        "failed_checks": report["failed_checks"],
    }, ensure_ascii=False))
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

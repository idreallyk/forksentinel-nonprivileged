"""Bind the untouched Isaac collector to the fail-closed atomic skill stack.

The collector is executed from :mod:`run_atomic_fulltask` in a private module
namespace.  This adapter receives that namespace, registers one bounded
callback for every skill, and returns the sole :class:`SkillExecutor` used by
the task orchestrator.  Low-level collector helpers are never called directly
from ``run_task``.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from atomic_skills import (
    AtomicContext,
    SkillOutcome,
    SkillSpec,
    build_standard_executor,
    nav_to_pose_spec,
)
from costmap import build_from_mesh
from nav_planner import (
    PurePursuit, gear_changes, path_length, plan, resolve_planning_goal, wrap,
)


ADAPTER_SCHEMA = "forksentinel_atomic_collector_adapter_v1"


def _quat_yaw(quaternion) -> float:
    w, x, y, z = (float(value) for value in quaternion)
    return math.atan2(2.0 * (w * z + x * y),
                      1.0 - 2.0 * (y * y + z * z))


def _rigid_pose(prim) -> dict[str, Any]:
    position, quaternion = prim.get_world_pose()
    return {
        "position": [float(value) for value in position],
        "quaternion_wxyz": [float(value) for value in quaternion],
        "yaw": _quat_yaw(quaternion),
    }


def _pose_error(actual, goal) -> tuple[float, float]:
    return (
        math.hypot(float(actual[0]) - float(goal[0]),
                   float(actual[1]) - float(goal[1])),
        abs(wrap(float(actual[3]) - float(goal[2]))),
    )


def install_atomic_collector(namespace: Mapping[str, Any], mesh_path: str | Path):
    """Install callbacks and instrumentation into a collector namespace."""
    ns = namespace
    required = {
        "get_pose", "step", "command", "sim_time", "step_count", "log",
        "pallet_prim", "box_prim", "robot", "I_LIFT", "get_tilt_deg",
        "verify_carry", "dock_straight", "turn_to_heading", "snap_align",
        "set_lift", "attach_cargo", "detach_cargo", "reverse_straight",
        "reverse_line", "UsdPhysics", "stage", "args", "_carry",
    }
    missing = sorted(name for name in required if name not in ns)
    if missing:
        raise RuntimeError(f"collector namespace missing atomic bindings: {missing}")

    mesh_path = Path(mesh_path).resolve()
    static_map = build_from_mesh(mesh_path)
    original_log = ns["log"]
    initial_pallet = _rigid_pose(ns["pallet_prim"])
    state = {
        "assist_counter": 0,
        "assist_events": [],
        "executor": None,
        "map": static_map,
        "mesh_path": str(mesh_path),
        "initial_pallet_yaw": initial_pallet["yaw"],
        # Source A is approached westbound and destination B eastbound, so a
        # correctly delivered pallet is rotated by pi in world yaw.
        "destination_pallet_yaw": wrap(initial_pallet["yaw"] + math.pi),
    }

    def mark_assist(reason: str) -> None:
        reason = str(reason)
        state["assist_counter"] += 1
        state["assist_events"].append({
            "counter": state["assist_counter"],
            "reason": reason,
            "sim_time_s": float(ns["sim_time"]),
            "step": int(ns["step_count"]),
        })
        executor = state.get("executor")
        if executor is not None:
            executor.mark_assist(reason)

    def instrumented_log(message) -> None:
        text = str(message)
        if "运动学辅助" in text or "切换运动学辅助" in text:
            mark_assist(text)
        original_log(message)

    # Existing helpers resolve their globals from the exec namespace at call
    # time, so this captures reverse/dock fallbacks that are implemented inline.
    ns["log"] = instrumented_log

    if "_turn_crawl" in ns:
        original_turn_crawl = ns["_turn_crawl"]

        def marked_turn_crawl(*args, **kwargs):
            mark_assist("legacy turn kinematic arc fallback")
            return original_turn_crawl(*args, **kwargs)

        ns["_turn_crawl"] = marked_turn_crawl

    if "_dock_crawl" in ns:
        original_dock_crawl = ns["_dock_crawl"]

        def marked_dock_crawl(*args, **kwargs):
            mark_assist("legacy dock kinematic fallback")
            return original_dock_crawl(*args, **kwargs)

        ns["_dock_crawl"] = marked_dock_crawl

    # Injected by run_atomic_fulltask.py right after parse_args.  When set, the
    # pallet and box are ordinary rigid bodies and the fork carries them by
    # contact, so "attached" has to be measured rather than flagged.
    physical_cargo = bool(getattr(ns["args"], "physical_cargo", False))
    physical_carry = {"on": False, "rel": None}

    # 6 deg is what the turn controller itself guarantees; under a scan-matched
    # pose the estimator's heading error (p95 3.3 deg) stacks on top of it.
    nonprivileged_nav = bool(getattr(ns["args"], "nonprivileged_nav", False))
    turn_heading_gate = math.radians(10.0 if nonprivileged_nav else 6.0)

    depth_checkpoint = getattr(ns["args"], "depth_pose_head", None)
    if depth_checkpoint:
        from depth_docking import DepthDockingController
        from depth_pose_head import DepthPoseHead

        def _ego_depth():
            """Live metric ego depth, the same stream the head was trained on."""
            entry = ns.get("annotators", {}).get("ego")
            if not entry or entry[1] is None:
                return None
            data = entry[1].get_data()
            if data is None or getattr(data, "size", 0) == 0:
                return None
            return np.nan_to_num(np.asarray(data, dtype=np.float32),
                                 nan=0.0, posinf=0.0)

        head = DepthPoseHead(
            depth_checkpoint,
            expected_schema="forksentinel_depth_pose_head_v1")
        state["depth_head"] = head
        state["depth_docking"] = DepthDockingController(
            head, _ego_depth, ns, instrumented_log)
        instrumented_log(
            f"深度位姿头已加载: {head.report()['checkpoint_metrics']}")

    place_checkpoint = getattr(ns["args"], "place_pose_head", None)
    if place_checkpoint:
        from depth_pose_head import DepthPoseHead
        from place_docking import PlaceDockingController

        place_head = DepthPoseHead(
            place_checkpoint,
            expected_schema="forksentinel_place_pose_head_v1")
        state["place_head"] = place_head
        state["place_docking"] = PlaceDockingController(
            place_head, _ego_depth, ns, instrumented_log)
        instrumented_log(
            f"放货位姿头已加载: {place_head.report()['checkpoint_metrics']}")

    # Captured before the non-privileged wrapper can be installed: whether the
    # pallet is on the forks is a physical fact, so it is measured against the
    # simulator, not against the estimate.
    _truth_pose_early = ns["get_pose"]

    def _pallet_rel_to_base():
        """Pallet centre expressed in the vehicle frame."""
        pallet_position, _ = ns["pallet_prim"].get_world_pose()
        x, y, _yaw, heading = _truth_pose_early()
        dx = float(pallet_position[0]) - x
        dy = float(pallet_position[1]) - y
        forward = dx * math.cos(heading) + dy * math.sin(heading)
        lateral = -dx * math.sin(heading) + dy * math.cos(heading)
        return forward, lateral, float(pallet_position[2])

    def physical_cargo_attached():
        if not physical_carry["on"] or physical_carry["rel"] is None:
            return False
        forward, lateral, height = _pallet_rel_to_base()
        reference = physical_carry["rel"]
        # Asymmetric on purpose.  Sliding back towards the mast is what a real
        # forklift's backrest is for; sliding forward off the tips is the
        # failure.  This asset has no backrest collider, so entering the slot
        # at beam height walks the load back until the mast itself stops it --
        # measured at a repeatable 0.421 m from the pickup reference, ending at
        # the same 1.656 m offset on two separate runs regardless of how deep
        # the dock went.  The band is set outside that physical stop; a
        # symmetric 0.18 m band called a fully-supported pallet "dropped".
        slip = forward - reference[0]
        return (-0.45 <= slip <= 0.12
                and abs(lateral - reference[1]) <= 0.15
                and height >= reference[2] - 0.06)

    def cargo_attached():
        if physical_cargo:
            return physical_cargo_attached()
        return bool(ns["_carry"].get("on", False))

    def cargo_state():
        return {
            "attached": cargo_attached(),
            "pallet": _rigid_pose(ns["pallet_prim"]),
            "box": _rigid_pose(ns["box_prim"]),
        }

    def clearance(pose):
        return static_map.pose_clearance(
            float(pose["x"]), float(pose["y"]), float(pose["heading"])
        )

    def emergency_stop():
        # Do not advance physics here: a limit exception can originate inside
        # step(), and recursively stepping would hide the original failure.
        ns["command"](0.0, 0.0)

    context = AtomicContext(
        # Bound now, so the executor keeps reading the simulator even when
        # get_pose is later swapped for the scan-matched estimate.  That is
        # deliberate: skill postconditions, the footprint gate and the recorded
        # telemetry are the evaluation, and an evaluation that scored itself
        # against the estimator's own opinion could not detect drift.  Control
        # is what runs non-privileged; scoring stays privileged and is labelled
        # as such.
        get_pose=ns["get_pose"],
        sim_time=lambda: float(ns["sim_time"]),
        step_count=lambda: int(ns["step_count"]),
        emergency_stop=emergency_stop,
        cargo_state=cargo_state,
        cargo_attached=cargo_attached,
        clearance_m=clearance,
        tilt_deg=ns["get_tilt_deg"],
        assist_token=lambda: int(state["assist_counter"]),
        logger=instrumented_log,
    )
    executor = build_standard_executor(context)
    state["executor"] = executor

    def mark_kinematic_carry(runtime) -> None:
        # A contact carry is not an assist: nothing rewrites the cargo pose.
        if physical_cargo:
            return
        if cargo_attached():
            runtime.mark_assist(
                "kinematic cargo carry and per-step pose synchronization"
            )

    def set_fork_friction(static_friction, dynamic_friction):
        """Retune the fork contact material without rebinding it."""
        material = ns.get("VLA_LIFT_CONTACT_MATERIAL")
        if material is None:
            raise RuntimeError(
                "physical cargo requires the fork contact material; run with "
                "--physical-cargo so the collector defines it")
        material_api = ns["UsdPhysics"].MaterialAPI.Get(
            ns["stage"], material.GetPath())
        material_api.GetStaticFrictionAttr().Set(float(static_friction))
        material_api.GetDynamicFrictionAttr().Set(float(dynamic_friction))
        # The combine mode matters as much as the value.  PhysX defaults to
        # averaging the two materials, so a 0.04 tine against the 2.0 cargo
        # material still contacts at 1.02 -- the "low friction" setting does
        # nothing and the tines grip the pallet hard enough to carry it out of
        # the slot with zero relative slip.  The collector's own
        # enable_vla_fork_slide_material sets "min" for exactly this reason.
        material.GetPrim().CreateAttribute(
            "physxMaterial:frictionCombineMode",
            ns["Sdf"].ValueTypeNames.Token,
        ).Set("min")
        instrumented_log(
            f"叉齿接触摩擦 -> static={static_friction} "
            f"dynamic={dynamic_friction} combine=min")

    def arm_physical_cargo():
        """Hand the pallet and box to PhysX before the forks go in."""
        ns["_vla_release_physical_cargo"]()
        # Low fork friction lets the tines slide into the pockets; it is raised
        # again once the pallet is actually resting on them.
        set_fork_friction(0.04, 0.02)
        physical_carry["on"] = False
        physical_carry["rel"] = None

    def nav_to_pose_callback(spec, runtime, _context):
        goal = spec.goal_pose
        # A fast turn can leave the scan-matched heading tens of degrees out,
        # and the stationary gate then freezes that error right where the
        # transit is about to be planned (three batch seeds tracked a
        # hard-right arc into the rack island from exactly this state).
        # Settle first: forced refinements on fresh scans, wide yaw window,
        # stops at the first small correction.
        estimator = ns.get("_NONPRIV")
        if estimator is not None and getattr(estimator, "enabled", False):
            runtime.set_progress("settle_estimate")
            settled = estimator.settle()
            if settled is not None:
                # Truth comparison is telemetry only; nothing steers on it.
                tx, ty, _tyaw, theading = truth_pose()
                sx, sy, _syaw, sheading = ns["get_pose"]()
                instrumented_log(
                    f"导航前位姿整定: {settled}, 整定后估计-真值偏差 "
                    f"{math.hypot(sx - tx, sy - ty):.3f}m / "
                    f"{math.degrees(wrap(sheading - theading)):+.2f}deg")
        start_pose = ns["get_pose"]()
        start = (float(start_pose[0]), float(start_pose[1]), float(start_pose[3]))
        params = dict(spec.params)
        allow_reverse = bool(params.get("allow_reverse", False))
        loaded = bool(params.get("loaded", False))
        planning_clearance = float(params.get("planning_clearance_m", 0.15))
        # Pure pursuit stops as soon as it is inside its goal radius, which can
        # leave the whole residual as cross-track error.  When a terminal line
        # controller follows, hand off this far short of the goal so the Stanley
        # law has runway to null it instead of arriving with no distance left.
        handoff = float(params.get("terminal_handoff_m", 0.0))
        footprint = {"clearance": planning_clearance}
        resolved = resolve_planning_goal(
            static_map, start, goal, handoff, footprint=footprint)
        if resolved is None:
            return SkillOutcome(
                ok=False,
                reason="Hybrid A* found no path after 0 expansions",
                details={"planner_expansions": 0,
                         "planning_goal": None},
            )
        tracking_goal, handoff = resolved
        runtime.set_progress("planning", allow_reverse=allow_reverse, loaded=loaded)
        runtime.checkpoint()
        path, expansions = plan(
            static_map,
            start,
            tracking_goal,
            max_expansions=int(params.get("max_expansions", 240_000)),
            # The lattice step cannot terminate on a millimetre goal, so the
            # planner keeps a coarse acceptance radius while the tracker below
            # holds the tight terminal tolerance the docking line needs.
            goal_tolerance=float(params.get(
                "planner_goal_tolerance_m",
                spec.position_tolerance_m or 0.25)),
            heading_tolerance=float(params.get(
                "planner_heading_tolerance_rad",
                spec.heading_tolerance_rad or math.radians(5.0))),
            steer_samples=int(params.get("steer_samples", 5)),
            allow_reverse=allow_reverse,
            footprint=footprint,
        )
        if not path:
            return SkillOutcome(
                ok=False,
                reason=f"Hybrid A* found no path after {expansions} expansions",
                details={"planner_expansions": expansions},
            )
        if not static_map.path_is_free(
                path, clearance=planning_clearance):
            return SkillOutcome(
                ok=False,
                reason="planner returned a path that failed swept-footprint audit",
                planned_path=path,
                details={"planner_expansions": expansions},
            )
        planned_clearance = static_map.path_min_clearance(path)
        if loaded:
            mark_kinematic_carry(runtime)
        tracker = PurePursuit(
            path,
            lookahead=float(params.get("lookahead", 0.8)),
            wheelbase_gain=float(params.get("wheelbase_gain", 1.2)),
            goal=tracking_goal,
            position_tolerance=float(params.get(
                "tracker_position_tolerance_m",
                spec.position_tolerance_m or 0.25)),
            heading_tolerance=float(params.get(
                "tracker_heading_tolerance_rad",
                spec.heading_tolerance_rad or math.radians(5.0))),
            cusp_hold_steps=int(params.get("cusp_hold_steps", 5)),
            finish_hold_steps=int(params.get("finish_hold_steps", 5)),
        )
        commanded_speed = float(
            params.get("speed", 0.65 if loaded else 0.80)
        )
        runtime.set_progress(
            "tracking", path_points=len(path), expansions=expansions,
            gear_changes=gear_changes(path),
        )
        while not tracker.finished:
            pose = ns["get_pose"]()
            velocity, semantic_steer = tracker.command(pose, speed=commanded_speed)
            runtime.set_progress(
                "cusp_stop" if tracker.at_cusp else "tracking",
                tracker_index=tracker.index,
                tracker_segment=tracker.segment_index,
                tracker_gear=tracker.current_gear,
            )
            ns["step"](velocity, float(ns["steer_sign"]) * semantic_steer)
        ns["step"](0.0, 0.0, n=10)
        terminal_axis = params.get("terminal_line_axis")
        if terminal_axis is not None:
            # Closed-loop line Stanley, physics-stepped like everything else.
            # Under --no-assist the collector raises on stall instead of
            # switching to the kinematic crawl, so this cannot hide an assist.
            runtime.set_progress("terminal_line_refine", axis=terminal_axis)
            # dock_straight reads K_STANLEY_* from module scope at call time.
            # The transport pair (1.4/1.0) is underdamped for a long line hold:
            # a -0.12 m offset overshot to +0.16 m with a ~4 m period.  Borrow
            # the collector's own insertion-validated pair, whose higher
            # heading-to-lateral ratio (3.0/2.5 versus 1.0/1.4) is the damping
            # term, and restore it afterwards so nothing else is perturbed.
            saved_gains = (ns["K_STANLEY_LAT"], ns["K_STANLEY_HDG"])
            ns["K_STANLEY_LAT"] = float(params.get(
                "terminal_line_k_lat", ns["VLA_K_STANLEY_LAT"]))
            ns["K_STANLEY_HDG"] = float(params.get(
                "terminal_line_k_hdg", ns["VLA_K_STANLEY_HDG"]))
            try:
                ns["dock_straight"](
                    float(params["terminal_line_value"]),
                    str(terminal_axis),
                    float(params["terminal_line_direction"]),
                    float(params["terminal_line_stop"]),
                    v=float(params.get("terminal_line_speed", 0.30)),
                    timeout=float(params.get("terminal_line_timeout_s", 30.0)),
                )
            finally:
                ns["K_STANLEY_LAT"], ns["K_STANLEY_HDG"] = saved_gains
            ns["step"](0.0, 0.0, n=10)
        if loaded:
            # verify_carry asserts the kinematic geometry (pallet floating
            # 1.2 cm at z 0.017).  A contact carry holds it at LIFT_CARRY, so
            # that gate would reject a perfectly good load.
            if physical_cargo:
                verify_physical_carry()
            else:
                ns["verify_carry"]()
        # Postconditions are judged against ground truth, never against the
        # estimate: a filter that has drifted is self-consistent, so letting
        # it grade its own work both hides real failures and -- measured in
        # runs/nonpriv_full1 -- fails a truck that was actually 80 mm from
        # its goal because the estimator thought it was 1.6 m away.
        position_error, heading_error = _pose_error(truth_pose(), goal)
        return SkillOutcome(
            reason="goal pose reached and stop hold completed",
            # Carrying is only an assist when the pallet is kinematically
            # pinned to the fork.  Under a contact carry nothing rewrites its
            # pose, so a loaded leg is an ordinary physics-driven leg.
            assist_used=loaded and not physical_cargo,
            assist_reasons=(
                ("kinematic cargo carry and per-step pose synchronization",)
                if (loaded and not physical_cargo) else ()
            ),
            planned_path=path,
            min_clearance_m=planned_clearance,
            goal_position_error_m=position_error,
            goal_heading_error_rad=heading_error,
            details={
                "planner_expansions": expansions,
                "planned_path_length_m": path_length(path),
                "planned_gear_changes": gear_changes(path),
                "planning_clearance_m": planning_clearance,
                "cusp_stop_commands": tracker.cusp_stop_count,
                # True when the tracker handed off because it had driven past
                # the goal without the heading tolerance, rather than by
                # converging on it.  The terminal line controller nulls the
                # residual; this records that it had to.
                "tracker_passed_goal": bool(tracker.passed_goal),
                "mesh_path": str(mesh_path),
            },
        )

    def fine_heading_trim(target_heading, runtime, *, tolerance_rad,
                          shuttle_m=0.14, speed=0.18, max_passes=8):
        """Shuttle in place until the heading is tight enough to dock.

        ``turn_to_heading`` returns as soon as it is within 6 deg, which was
        invisible while snap_align rewrote the heading afterwards.  Six degrees
        is far too coarse here: the vehicle is rear-steered, so the 0.54 m
        docking run sits entirely inside the inverse-response region and cannot
        take out heading error without first pushing the cargo line the wrong
        way.  Drive a short leg forward and the same leg back with the steering
        mirrored, so the yaw contributions add while the translation cancels.
        """
        wrap = ns["wrap"]
        steer_max = float(ns["STEER_MAX"])
        steer_sign = float(ns["steer_sign"])
        step_dt = float(ns["DT"])
        previous_error = None
        for index in range(int(max_passes)):
            _x, _y, _yaw, heading = ns["get_pose"]()
            error = float(wrap(target_heading - heading))
            if abs(error) <= tolerance_rad:
                runtime.set_progress(
                    "fine_heading_trim_done", passes=index,
                    heading_error_deg=math.degrees(error))
                return error
            if (previous_error is not None
                    and abs(error) > abs(previous_error) + math.radians(0.5)):
                # A pass that leaves the heading worse means the shuttle's
                # premise failed, and repeating it compounds the damage:
                # loaded, the drive wheel spins on the forward leg (weight on
                # the front rollers), the mirrored reverse leg then yaws the
                # opposite way, and reval8_8104's skill 012 walked 6 deg out
                # to 66 deg in exactly eight such passes.
                runtime.set_progress(
                    "fine_heading_trim_diverged", passes=index,
                    heading_error_deg=math.degrees(error))
                return error
            previous_error = error
            runtime.set_progress(
                "fine_heading_trim", pass_index=index,
                heading_error_deg=math.degrees(error))
            steer = max(-steer_max, min(steer_max, 3.0 * error))
            leg_steps = max(1, int(shuttle_m / (speed * step_dt)))
            # Let the steering reach the commanded angle at a standstill
            # before each leg moves: the leg is shorter than the actuator's
            # swing, and with the wheel still travelling the mirrored legs
            # mostly cancel -- measured 0.1 deg per pass against the
            # kinematic 1.3 (reval3_8104), which is why eight passes could
            # not close a 5.4 deg entry error.
            for _ in range(30):
                ns["step"](0.0, steer_sign * steer)
            leg_start_x, leg_start_y, _yaw, _h = ns["get_pose"]()
            for _ in range(leg_steps):
                ns["step"](speed, steer_sign * steer)
            leg_end_x, leg_end_y, _yaw, _h = ns["get_pose"]()
            moved = math.hypot(leg_end_x - leg_start_x, leg_end_y - leg_start_y)
            if moved < 0.5 * shuttle_m:
                # The forward leg stalled.  Running the mirrored reverse leg
                # now would contribute only its own yaw -- the opposite of
                # the intended direction -- so stop here instead.
                ns["step"](0.0, 0.0, n=5)
                runtime.set_progress(
                    "fine_heading_trim_stalled", pass_index=index,
                    forward_leg_moved_m=round(moved, 4),
                    heading_error_deg=math.degrees(error))
                _x, _y, _yaw, heading = ns["get_pose"]()
                return float(wrap(target_heading - heading))
            for _ in range(30):
                ns["step"](0.0, steer_sign * -steer)
            for _ in range(leg_steps):
                ns["step"](-speed, steer_sign * -steer)
            ns["step"](0.0, 0.0, n=5)
        _x, _y, _yaw, heading = ns["get_pose"]()
        return float(wrap(target_heading - heading))

    def align_to_pose_callback(spec, runtime, _context):
        params = dict(spec.params)
        target = spec.goal_pose
        mark_kinematic_carry(runtime)
        # turn_to_heading is bang-bang at full lock and returns the first time
        # it is inside 6 deg, so it always stops short by 6 deg minus one step
        # of yaw (0.34 deg at V_TURN) -- 5.4 deg measured, and repeatable.
        # Commanding that much extra lands it on the real target without the
        # lateral drift a post-turn correction would introduce.
        overshoot = float(params.get("turn_overshoot_rad", 0.0))
        _x, _y, _yaw, entry_heading = ns["get_pose"]()
        entry_error = float(ns["wrap"](target[2] - entry_heading))
        commanded_heading = target[2] + math.copysign(overshoot, entry_error)
        runtime.set_progress(
            "turning", target_heading=target[2],
            commanded_heading=commanded_heading)
        ns["turn_to_heading"](
            commanded_heading,
            v=float(params.get("turn_velocity", ns.get("V_TURN", 0.4))),
            timeout=float(params.get("turn_timeout_s", 25.0)),
        )
        trim_tolerance = params.get("heading_trim_tolerance_rad")
        if trim_tolerance is not None:
            fine_heading_trim(
                target[2], runtime,
                tolerance_rad=float(trim_tolerance),
                shuttle_m=float(params.get("heading_trim_shuttle_m", 0.14)),
                speed=float(params.get("heading_trim_speed", 0.18)),
                max_passes=int(params.get("heading_trim_max_passes", 8)),
            )
        if bool(params.get("snap", True)) and not ns["args"].no_assist:
            mark_assist("snap_align pose interpolation")
            runtime.set_progress("snap_align")
            ns["snap_align"](
                target[0], target[1], target[2],
                frames=int(params.get("snap_frames", 90)),
            )
        # Postconditions are judged against ground truth, never against the
        # estimate: a filter that has drifted is self-consistent, so letting
        # it grade its own work both hides real failures and -- measured in
        # runs/nonpriv_full1 -- fails a truck that was actually 80 mm from
        # its goal because the estimator thought it was 1.6 m away.
        position_error, heading_error = _pose_error(truth_pose(), target)
        return SkillOutcome(
            reason="aligned to docking pose",
            goal_position_error_m=position_error,
            goal_heading_error_rad=heading_error,
        )

    def dock_linear_callback(spec, runtime, _context):
        params = dict(spec.params)
        mark_kinematic_carry(runtime)

        # Depth-guided only where the head was trained: the pickup insertion,
        # unloaded, with the pallet in view.  At the destination the carried
        # load fills the ego camera, so the same network has nothing to measure
        # and that dock stays on the privileged path.
        controller = state.get("depth_docking")
        if controller is not None and bool(params.get("depth_guided", False)):
            runtime.set_progress("depth_guided_dock")

            def _arm():
                if physical_cargo:
                    runtime.set_progress("arm_physical_cargo")
                    arm_physical_cargo()
                runtime.set_progress("depth_guided_dock")

            # skip_align is only safe after the measured preturn→insert arc.
            # An in-place yaw at the insert X sweeps the rear into the
            # opposite rack (wide_noalign2 seed 8104).  If the body is still
            # slanted, keep the align law -- do not turn here.
            insert_heading = float(params.get("direction", spec.goal_pose[2]))
            heading_error = abs(wrap(ns["get_pose"]()[3] - insert_heading))
            skip_align = (bool(params.get("skip_align", False))
                          and heading_error <= math.radians(12.0))

            report = controller.dock(
                insert_height=float(params["depth_insert_height_m"]),
                timeout_s=float(params.get("controller_timeout_s", 45.0)),
                on_lower=_arm,
                settle_steps=int(params.get("settle_steps", 60)),
                skip_align=skip_align,
            )
            # The per-command trace belongs in meta.json, not in the log: it is
            # a few hundred rows and would bury the line that says what
            # happened.
            instrumented_log("深度制导对接: " + str(
                {k: v for k, v in report.items()
                 if k not in ("trace", "trace_columns")}))
            position_error, heading_error = _pose_error(
                truth_pose(), spec.goal_pose)
            return SkillOutcome(
                reason="linear dock endpoint reached under depth guidance",
                goal_position_error_m=position_error,
                goal_heading_error_rad=heading_error,
                details={"depth_docking": report},
            )

        # The destination dock has its own head, trained against the bay rather
        # than against the pallet on the forks.
        place = state.get("place_docking")
        if place is not None and bool(params.get("place_guided", False)):
            runtime.set_progress("place_guided_dock")
            report = place.dock(
                timeout_s=float(params.get("controller_timeout_s", 60.0)))
            instrumented_log(f"放货制导对接: {report}")
            position_error, heading_error = _pose_error(
                truth_pose(), spec.goal_pose)
            return SkillOutcome(
                reason="destination dock endpoint reached under depth guidance",
                goal_position_error_m=position_error,
                goal_heading_error_rad=heading_error,
                details={"place_docking": report},
            )

        runtime.set_progress("linear_dock", axis=params["axis"])
        # Same reasoning as the nav terminal leg: the transport gains are
        # underdamped, and here there is only 0.54 m of runway inside the
        # rear-steer inverse-response region, so use the pair the collector
        # already validated for physical fork insertion.
        saved_gains = (ns["K_STANLEY_LAT"], ns["K_STANLEY_HDG"])
        ns["K_STANLEY_LAT"] = float(params.get("k_stanley_lat", 2.5))
        ns["K_STANLEY_HDG"] = float(params.get("k_stanley_hdg", 4.3))
        try:
            ns["dock_straight"](
                float(params["line"]), str(params["axis"]),
                float(params["direction"]), float(params["stop"]),
                v=float(params.get("speed", 0.35)),
                timeout=float(params.get("controller_timeout_s", 45.0)),
            )
        finally:
            ns["K_STANLEY_LAT"], ns["K_STANLEY_HDG"] = saved_gains
        position_error, heading_error = _pose_error(
            ns["get_pose"](), spec.goal_pose
        )
        return SkillOutcome(
            reason="linear dock endpoint reached",
            goal_position_error_m=position_error,
            goal_heading_error_rad=heading_error,
        )

    def set_fork_height_callback(spec, runtime, _context):
        params = dict(spec.params)
        mark_kinematic_carry(runtime)
        if physical_cargo and bool(params.get("arm_physical_cargo", False)):
            # Last point before the tines enter the pockets: hand the cargo to
            # PhysX and drop the fork friction so the tines can slide in.
            runtime.set_progress("arm_physical_cargo")
            arm_physical_cargo()
        target = float(params["height"])
        runtime.set_progress("fork_height", target_height_m=target)
        ns["set_lift"](target, settle=int(params.get("settle_steps", 60)))
        measured = float(ns["robot"].get_joint_positions()[ns["I_LIFT"]])
        error = abs(measured - target)
        tolerance = float(params.get("joint_tolerance_m", 0.06))
        return SkillOutcome(
            ok=error <= tolerance,
            reason=("fork height settled" if error <= tolerance else
                    f"fork height error {error:.3f}m exceeds {tolerance:.3f}m"),
            details={
                "target_height_m": target,
                "measured_height_m": measured,
                "height_error_m": error,
            },
        )

    def verify_physical_carry():
        """Carry gate for a contact carry: no pose rewriting to lean on."""
        forward, lateral, height = _pallet_rel_to_base()
        reference = physical_carry["rel"]
        if reference is None:
            raise RuntimeError("physical carry gate ran before the lift")
        tilt = float(ns["_vla_pallet_tilt_deg"](
            _rigid_pose(ns["pallet_prim"])["quaternion_wxyz"]))
        slip_signed = forward - reference[0]
        slip_forward = abs(slip_signed)
        slip_lateral = abs(lateral - reference[1])
        drop = reference[2] - height
        failures = []
        if not -0.45 <= slip_signed <= 0.12:
            failures.append(f"pallet slid {slip_signed:+.3f}m along the tines")
        if slip_lateral > 0.15:
            failures.append(f"pallet slid {slip_lateral:.3f}m across the tines")
        if drop > 0.06:
            failures.append(f"pallet dropped {drop:.3f}m off the tines")
        if tilt > 8.0:
            failures.append(f"pallet tilt {tilt:.2f}deg")
        instrumented_log(
            f"物理载货核验: 纵滑={slip_forward:.3f} 横滑={slip_lateral:.3f} "
            f"掉落={drop:.3f} 倾角={tilt:.2f}deg")
        if failures:
            raise RuntimeError("物理载货核验失败: " + "; ".join(failures))

    def acquire_cargo_callback(spec, runtime, _context):
        if not physical_cargo:
            runtime.set_progress("kinematic_attach")
            mark_assist("kinematic cargo attachment and collision disable")
            ns["attach_cargo"]()
            ns["step"](0.0, 0.0, n=45)
            ns["verify_carry"]()
            return SkillOutcome(
                reason="cargo attached and carry gate passed",
                assist_used=True,
                assist_reasons=(
                    "kinematic cargo attachment and collision disable",),
            )
        params = dict(spec.params)
        runtime.set_progress("physical_lift")
        # The tines are already inside the pockets.  Raising the mast lifts the
        # pallet by contact only -- no kinematic flag, no collision suppression
        # and no per-frame pose synchronisation.
        # The kinematic task never raised the mast at all -- a floating pallet
        # needs no clearance.  A contact carry does: the load has to come off
        # the rack before the vehicle reverses out.
        ns["set_lift"](float(params.get("carry_height", ns["LIFT_CARRY"])),
                       settle=int(params.get("settle_steps", 90)))
        ns["step"](0.0, 0.0, n=60)
        # Grip for transport now that the load is seated on the tines.
        set_fork_friction(2.0, 1.5)
        ns["step"](0.0, 0.0, n=30)
        forward, lateral, height = _pallet_rel_to_base()
        physical_carry["rel"] = (forward, lateral, height)
        physical_carry["on"] = True
        verify_physical_carry()
        return SkillOutcome(
            reason="cargo lifted by fork contact and carry gate passed",
            details={
                "carry_mode": "dynamic_contact_only",
                "pallet_forward_m": round(forward, 4),
                "pallet_lateral_m": round(lateral, 4),
                "pallet_height_m": round(height, 4),
            },
        )

    def verify_cargo_callback(_spec, runtime, _context):
        runtime.set_progress("verify_carry")
        if physical_cargo:
            verify_physical_carry()
            return SkillOutcome(reason="physical carry gate passed")
        ns["verify_carry"]()
        return SkillOutcome(reason="cargo carry gate passed")

    def reverse_distance_callback(spec, runtime, _context):
        params = dict(spec.params)
        mark_kinematic_carry(runtime)
        runtime.set_progress("reverse_distance", distance_m=params["distance_m"])
        ns["reverse_straight"](
            float(params["distance_m"]), float(params["direction"]),
            v=float(params.get("speed", 0.5)),
            timeout=float(params.get("controller_timeout_s", 30.0)),
        )
        if spec.goal_pose is None:
            return SkillOutcome(reason="reverse distance completed")
        # Postconditions are judged against ground truth, never against the
        # estimate: a filter that has drifted is self-consistent, so letting
        # it grade its own work both hides real failures and -- measured in
        # runs/nonpriv_full1 -- fails a truck that was actually 80 mm from
        # its goal because the estimator thought it was 1.6 m away.
        position_error, heading_error = _pose_error(truth_pose(), spec.goal_pose)
        return SkillOutcome(
            reason="reverse distance completed",
            goal_position_error_m=position_error,
            goal_heading_error_rad=heading_error,
        )

    def turn_to_heading_callback(spec, runtime, _context):
        params = dict(spec.params)
        target_heading = float(
            params.get("heading", spec.goal_pose[2] if spec.goal_pose else 0.0)
        )
        mark_kinematic_carry(runtime)
        runtime.set_progress("turn_to_heading", target_heading=target_heading)
        ns["turn_to_heading"](
            target_heading,
            v=float(params.get("turn_velocity", ns.get("V_TURN", 0.4))),
            timeout=float(params.get("controller_timeout_s", 25.0)),
        )
        if spec.goal_pose is None:
            heading_error = abs(wrap(ns["get_pose"]()[3] - target_heading))
            return SkillOutcome(
                # The collector's turn_to_heading is bang-bang at full lock and
                # returns the first time it is inside 6 deg, so it delivers a
                # heading that already sits against this gate -- privileged runs
                # land at 5.4 deg and pass by 0.6.  Add the estimator's own
                # heading error on top (p95 3.3 deg) and it tips over: this run
                # measured 6.36 deg and failed by 0.36.  The gate has to admit
                # the controller's inherent error plus the pose source's.
                ok=heading_error <= float(
                    params.get("heading_gate_rad", turn_heading_gate)),
                reason="heading turn completed",
                details={"heading_error_rad": heading_error},
            )
        # Postconditions are judged against ground truth, never against the
        # estimate: a filter that has drifted is self-consistent, so letting
        # it grade its own work both hides real failures and -- measured in
        # runs/nonpriv_full1 -- fails a truck that was actually 80 mm from
        # its goal because the estimator thought it was 1.6 m away.
        position_error, heading_error = _pose_error(truth_pose(), spec.goal_pose)
        return SkillOutcome(
            reason="heading turn completed",
            goal_position_error_m=position_error,
            goal_heading_error_rad=heading_error,
        )

    def reverse_line_to_callback(spec, runtime, _context):
        params = dict(spec.params)
        mark_kinematic_carry(runtime)
        runtime.set_progress("reverse_line", stop_y=params["stop_y"])
        ns["reverse_line"](
            float(params["line_x"]), float(params["stop_y"]),
            v=float(params.get("speed", 0.6)),
            timeout=float(params.get("controller_timeout_s", 45.0)),
        )
        # Postconditions are judged against ground truth, never against the
        # estimate: a filter that has drifted is self-consistent, so letting
        # it grade its own work both hides real failures and -- measured in
        # runs/nonpriv_full1 -- fails a truck that was actually 80 mm from
        # its goal because the estimator thought it was 1.6 m away.
        position_error, heading_error = _pose_error(truth_pose(), spec.goal_pose)
        return SkillOutcome(
            reason="reverse aisle exit completed",
            goal_position_error_m=position_error,
            goal_heading_error_rad=heading_error,
        )

    def release_cargo_callback(spec, runtime, _context):
        params = dict(spec.params)
        if physical_cargo:
            # Setting the pallet down is just lowering the mast: the load
            # transfers to the rack beam by contact, and dropping the fork
            # friction lets the tines withdraw without dragging it back out.
            runtime.set_progress("physical_lower_and_release")
            release_height = float(params.get("height", ns["INSERT_LIFT"]))
            ns["set_lift"](
                release_height,
                settle=int(params.get("settle_steps", 120)),
            )
            ns["step"](0.0, 0.0, n=60)
            # Seat first, then back the fork off.  Going straight to a single
            # height cannot work reliably: the load transfers at lift -0.1625
            # and the tine reaches the pocket floor a few mm later, and the
            # loaded position drive carries ~1.5 cm of steady-state error, so
            # the usable band is smaller than the actuator's own accuracy.
            # Overshooting pressed the pallet 3 mm into the ground, and that
            # contact force let even mu=0.02 tines drag it out of the slot.
            # Lowering past the transition and then relaxing lands inside the
            # band from above, whatever the drive's error happens to be.
            relax = float(params.get("relax_m", 0.0))
            if relax > 0.0:
                runtime.set_progress("relax_fork_off_load")
                ns["set_lift"](release_height + relax,
                               settle=int(params.get("relax_steps", 90)))
                ns["step"](0.0, 0.0, n=45)
            set_fork_friction(0.04, 0.02)
            physical_carry["on"] = False
            physical_carry["rel"] = None
            ns["step"](0.0, 0.0, n=int(params.get("post_release_steps", 30)))
            return SkillOutcome(
                reason="cargo set down on the rack by fork contact",
                details={"release_mode": "dynamic_contact_only"},
            )
        runtime.set_progress("lower_and_release")
        mark_assist(
            "kinematic cargo release and delivered pallet/box stabilization"
        )
        ns["set_lift"](
            float(params.get("height", ns["INSERT_LIFT"])),
            settle=int(params.get("settle_steps", 120)),
        )
        ns["detach_cargo"]()
        # The baseline carry is explicitly assisted.  Freeze both bodies after
        # placement: freezing only the pallet leaves the now-dynamic cardboard
        # box free to slide off while the forks withdraw (observed 0.855 m in
        # smoke3).  This is recorded as assistance, never as a physical success.
        for cargo_path in ("/World/cargo_pallet", "/World/cargo_box"):
            ns["UsdPhysics"].RigidBodyAPI(
                ns["stage"].GetPrimAtPath(cargo_path)
            ).GetKinematicEnabledAttr().Set(True)
        ns["step"](0.0, 0.0, n=int(params.get("post_release_steps", 30)))
        return SkillOutcome(
            reason="cargo released and stabilized in destination slot",
            assist_used=True,
            assist_reasons=(
                "kinematic cargo release and delivered pallet/box stabilization",
            ),
        )

    def verify_delivery_callback(spec, runtime, _context):
        params = dict(spec.params)
        pallet = _rigid_pose(ns["pallet_prim"])
        box = _rigid_pose(ns["box_prim"])
        # Scoring the delivery, so ground truth: withdrawal distance is a
        # physical outcome, not an estimate.
        base = truth_pose()
        destination = params.get("destination_xy", ns["DST"][:2])
        delivery_error = math.hypot(
            pallet["position"][0] - float(destination[0]),
            pallet["position"][1] - float(destination[1]),
        )
        # The gate was written for a floor slot, where the resting height is
        # zero.  A beam placement rests at the deck height instead, so compare
        # against the expected surface rather than against the ground.
        expected_z = float(params.get("expected_pallet_z_m", 0.0))
        z_error = abs(pallet["position"][2] - expected_z)
        yaw_error = abs(wrap(
            pallet["yaw"] - float(state["destination_pallet_yaw"])
        ))
        pallet_tilt = float(ns["_vla_pallet_tilt_deg"](
            pallet["quaternion_wxyz"]
        ))
        box_xy = math.hypot(
            box["position"][0] - pallet["position"][0],
            box["position"][1] - pallet["position"][1],
        )
        box_dz = box["position"][2] - pallet["position"][2]
        base_to_pallet = math.hypot(
            float(base[0]) - pallet["position"][0],
            float(base[1]) - pallet["position"][1],
        )
        failures = []
        if delivery_error > float(spec.position_tolerance_m or 0.35):
            failures.append(f"pallet XY error {delivery_error:.3f}m")
        if z_error > float(params.get("max_abs_pallet_z_m", 0.25)):
            failures.append(f"pallet |z| {z_error:.3f}m")
        if yaw_error > float(spec.heading_tolerance_rad or math.radians(10)):
            failures.append(f"pallet yaw error {math.degrees(yaw_error):.2f}deg")
        if pallet_tilt > float(params.get("max_pallet_tilt_deg", 5.0)):
            failures.append(f"pallet tilt {pallet_tilt:.2f}deg")
        if box_xy > float(params.get("max_box_xy_m", 0.35)):
            failures.append(f"box/pallet XY separation {box_xy:.3f}m")
        if not (-0.05 <= box_dz <= float(params.get("max_box_dz_m", 2.0))):
            failures.append(f"box/pallet dz {box_dz:.3f}m")
        if base_to_pallet < float(params.get("min_base_to_pallet_m", 2.5)):
            failures.append(f"forklift withdrawal only {base_to_pallet:.3f}m")
        details = {
            "pallet": pallet,
            "box": box,
            "destination_xy": [float(destination[0]), float(destination[1])],
            "delivery_xy_error_m": delivery_error,
            "pallet_abs_z_m": z_error,
            "pallet_yaw_error_deg": math.degrees(yaw_error),
            "pallet_tilt_deg": pallet_tilt,
            "box_pallet_xy_m": box_xy,
            "box_pallet_dz_m": box_dz,
            "base_to_pallet_m": base_to_pallet,
            "failures": failures,
        }
        return SkillOutcome(
            ok=not failures,
            reason=("delivery gate passed" if not failures else "; ".join(failures)),
            goal_position_error_m=delivery_error,
            goal_heading_error_rad=yaw_error,
            max_tilt_deg=pallet_tilt,
            details=details,
        )

    def settle_callback(spec, runtime, _context):
        steps = int(spec.params.get("steps", 45))
        runtime.set_progress("settling", steps=steps)
        mark_kinematic_carry(runtime)
        ns["step"](0.0, 0.0, n=steps)
        return SkillOutcome(reason="settle hold completed")

    callbacks = {
        "nav_to_pose": nav_to_pose_callback,
        "align_to_pose": align_to_pose_callback,
        "dock_linear": dock_linear_callback,
        "set_fork_height": set_fork_height_callback,
        "acquire_cargo": acquire_cargo_callback,
        "verify_cargo": verify_cargo_callback,
        "reverse_distance": reverse_distance_callback,
        "turn_to_heading": turn_to_heading_callback,
        "reverse_line_to": reverse_line_to_callback,
        "release_cargo": release_cargo_callback,
        "verify_delivery": verify_delivery_callback,
        "settle": settle_callback,
    }
    for key, callback in callbacks.items():
        context.register_callback(key, callback)

    # When set, every gate that consumes simulator ground truth is demoted to a
    # recorder: the verdict is still computed and written to the trace, but it
    # no longer halts the run.  That is the trajectory with no truth in the loop
    # at all -- the configuration a real truck is in, where nothing tells it
    # "you have hit a rack" or "you missed the goal" except its own sensors.
    truth_gates_advisory = bool(getattr(ns["args"], "no_truth_gates", False))
    state["advisory_gate_events"] = []

    def record_advisory(kind: str, detail: str) -> None:
        state["advisory_gate_events"].append({
            "kind": kind,
            "detail": detail,
            "skill": getattr(state.get("executor"), "active_skill", None),
            "sim_time_s": float(ns["sim_time"]),
            "step": int(ns["step_count"]),
        })
        instrumented_log(f"[advisory] {kind}: {detail}")

    # Bound once, like the evaluation context above.  ns["get_pose"] is a live
    # dict lookup, so once the non-privileged wrapper is installed this gate
    # would judge the footprint from the estimate -- and with ~0.13 m of
    # estimator error it fails a vehicle that never left free space.  Whether
    # the truck actually hit anything is a question about the world, not about
    # what the truck believes.
    truth_pose = ns["get_pose"]

    def atomic_checkpoint() -> None:
        executor.checkpoint("control")
        # Only nav uses this box.  At the dock and the post-acquire turn the
        # forks (and the carried pallet) legitimately overlap the rack cell,
        # so the conservative rectangle fails poses that are physically fine
        # (8104d lost a completed pickup to it at the measured arc pose).
        # The opposite-rack hit came from an in-place yaw at the mouth, which
        # is no longer commanded anywhere.
        if executor.active_skill == "nav_to_pose":
            x, y, _yaw, heading = truth_pose()
            if not static_map.pose_is_free(x, y, heading):
                message = (
                    "executed nav footprint left the collision-free map at "
                    f"({x:.3f}, {y:.3f}, {math.degrees(heading):.1f}deg)")
                if truth_gates_advisory and not state.get("_footprint_reported"):
                    state["_footprint_reported"] = True
                    record_advisory("footprint", message)
                # A crash is a physical outcome, not a truth-gated decision:
                # once the vehicle is off the collision-free map the episode
                # is already lost, and letting it grind on only wastes wall
                # time and batters the scene (reval7_8104 spent another 133 s
                # pushing into the rack before its own timeout).  Stop in both
                # modes; the advisory record above keeps the batch accounting.
                raise RuntimeError(message)

    ns["_ATOMIC_STATE"] = state
    ns["_ATOMIC_CHECKPOINT"] = atomic_checkpoint
    ns["_ATOMIC_MARK_ASSIST"] = mark_assist
    return executor


def build_fulltask_specs(namespace: Mapping[str, Any]):
    """Return the canonical A4-to-B4 task as atomic skills only."""
    ns = namespace
    src_x, src_y = (float(ns["SRC"][0]), float(ns["SRC"][1]))
    dst_x, dst_y = (float(ns["DST"][0]), float(ns["DST"][1]))
    legacy_assist_allowed = not bool(ns["args"].no_assist)
    depth_guided_pickup = bool(getattr(ns["args"], "depth_pose_head", None))
    place_guided_destination = bool(getattr(ns["args"], "place_pose_head", None))
    west, east, north = math.pi, 0.0, math.pi / 2.0
    dock_a_x = (src_x + ns["RACK_HALF_DEPTH"]) + ns["MAST_REACH"] + ns["INSERT_BACKOFF"]
    arc_a_x = (src_x + ns["RACK_HALF_DEPTH"] + 0.10) + ns["FORK_TIP"]
    line_a_x = arc_a_x + ns["ARC_LAT"]
    turn_a_y = src_y - ns["ARC_FWD"]
    insert_a_length = arc_a_x - dock_a_x
    # Measured north->west turn displacement of the base origin, seed 8104
    # unloaded: (+0.1122, +1.6772).  ARC_FWD matches to 0.2 mm but ARC_LAT has
    # the wrong sign, so the pre-turn pose was placed 0.169 m off along x.  The
    # error stayed invisible while snap_align rewrote the pose after the turn.
    # Measured with the overshoot applied and a settled entry pose (8 mm,
    # 0.15 deg): the extra arc lands almost entirely on dy, not dx as a
    # mean-heading estimate predicts, so this is taken from the run rather
    # than extrapolated.
    turn_a_dx, turn_a_dy = 0.0376, 1.7690
    # Tried and rejected: standing 0.62 m further back to give the align phase
    # the 0.77 m of runway every training segment had.  The aisle does not have
    # the room -- facing the rack the truck plus forks spans most of it, and at
    # preturn x = -5.43 the swept turn footprint hits the opposite rack
    # (runs/fullnonpriv7 stalled the turn at 110 deg; the costmap confirms only
    # a ~0.2 m window exists).  The runway is bought back by re-approaching
    # instead, in depth_docking.py.
    preturn_a_x = arc_a_x - turn_a_dx
    preturn_a_y = src_y - turn_a_dy
    dock_b_x = (dst_x - ns["RACK_HALF_DEPTH"]) - ns["MAST_REACH"] - ns["INSERT_BACKOFF"]
    arc_b_x = (dst_x - ns["RACK_HALF_DEPTH"] - 0.10) - ns["FORK_TIP"]
    line_b_x = arc_b_x - ns["ARC_LAT"]
    turn_b_y = dst_y - ns["ARC_FWD"]
    # Measured on the loaded B turn, not mirrored from A: the north->east arc
    # advances (+0.1151, +1.9243) versus A's (+0.0376, +1.7690).  It is 0.155 m
    # longer in y because this turn is taken under load, and rear steering is
    # not left/right symmetric, so the mirror assumption was worth 0.27 m.
    turn_b_dx, turn_b_dy = 0.1151, 1.9243
    # First rack beam deck at the destination, measured with
    # probe_place_geometry.py: the warehouse's own boxes rest at z 1.300.
    # Carried, the pallet origin tracks the lift joint as origin = lift+0.1475.
    # Floor placement, now that the lift joint's travel is extended at runtime
    # from -0.150 to -0.175.  Beam placement was tried first and reached 19/20,
    # but the load walks 0.42 m back along the backrest-less tines on the way
    # in, which left the pallet perched on the 1.325 frame rail instead of
    # seated on the 1.300 deck.  On the floor there is no rail to catch it.
    # Insert at -0.141 leaves the pallet hanging 9.5 mm at the old floor of
    # -0.150; -0.170 clears that with margin and stays inside the new limit.
    floor_release_lift = -0.170
    preturn_b_x = arc_b_x - turn_b_dx
    preturn_b_y = dst_y - turn_b_dy
    # Postconditions are written against ground truth.  Under a scan-matched
    # pose the estimator itself carries error -- measured on a full trajectory:
    # median 0.067 m, p95 0.252 m, heading p95 3.3 deg -- so a 0.06 m gate
    # would fail on the pose source, not on control.  Widen the navigation
    # gates to the estimator's demonstrated accuracy; docking keeps its tight
    # gate because it still reads ground truth until the depth head lands.
    nonprivileged_nav = bool(getattr(ns["args"], "nonprivileged_nav", False))
    nav_position_tol = 0.22 if nonprivileged_nav else 0.06
    nav_heading_tol = math.radians(6.0 if nonprivileged_nav else 3.5)
    align_position_tol = 0.30 if nonprivileged_nav else 0.12
    align_heading_tol = math.radians(6.0 if nonprivileged_nav else 2.0)

    specs = [
        nav_to_pose_spec(
            (preturn_a_x, preturn_a_y, north), timeout_s=160.0, max_steps=9600,
            allow_reverse=False, loaded=False, allow_assist=False,
            # Whatever y error survives here is rotated into pure cross-track
            # error by the 90-degree turn, and the docking run is only
            # (arc_a_x - dock_a_x) = 0.54 m long -- far too short to null it.
            # The aisle runs along y, so the accuracy has to be bought here.
            position_tolerance_m=nav_position_tol,
            heading_tolerance_rad=nav_heading_tol, speed=0.60,
            planner_goal_tolerance_m=0.30,
            planner_heading_tolerance_rad=math.radians(6.0),
            # Pure pursuit degenerates near its own tail (curvature ~ 1/d), so
            # it hands off at 0.30 m to the collector's line Stanley, which is
            # the same controller the docking phase already relies on.
            tracker_position_tolerance_m=0.30,
            tracker_heading_tolerance_rad=math.radians(6.0),
            # Stanley is second order here: closing 0.17 m of cross-track first
            # swings the heading ~12 deg, so a 1.3 m runway ends mid-cycle with
            # the error still growing.  Hand off 6 m out, where pure pursuit has
            # not yet drifted off the aisle centreline (0.03 m at y=5.7 versus
            # 0.17 m at y=12.4) and the line controller has room to settle.
            terminal_handoff_m=6.00,
            # Closing the loop on the identified plant (dpsi/ds = 0.549*steer,
            # de/ds = -psi) gives e'' + k*K_H*e' + k*K_L*e = 0, so
            # zeta = K_H*sqrt(k)/(2*sqrt(K_L)).  The transport pair is zeta
            # 0.31 and the VLA pair 0.70; K_H = 2*sqrt(K_L)/sqrt(k) = 4.3 is
            # critical, with omega_n = 1.17 rad/m and ~4.3 m to settle inside
            # the 6 m runway.
            terminal_line_k_lat=2.5, terminal_line_k_hdg=4.3,
            terminal_line_axis="y", terminal_line_value=preturn_a_x,
            terminal_line_direction=north,
            # dock_straight stops on line crossing and then coasts through the
            # stop hold; measured overshoot at 0.35 m/s is 0.042 m, and that
            # along-aisle error becomes cross-track error at the dock.
            terminal_line_stop=preturn_a_y - 0.042,
            terminal_line_speed=0.35, terminal_line_timeout_s=60.0,
            lookahead=0.8, wheelbase_gain=1.2,
            planning_clearance_m=0.15, max_expansions=180_000,
        ),
        SkillSpec(
            "align_to_pose", (arc_a_x, src_y, west), timeout_s=90.0,
            max_steps=5400, position_tolerance_m=align_position_tol,
            heading_tolerance_rad=align_heading_tol,
            params={"turn_velocity": ns["V_TURN"], "snap_frames": 90,
                    "turn_overshoot_rad": math.radians(5.66),
                    # Safety net only: the shuttle buys heading at the cost of
                    # ~0.10 m of lateral drift, which the 0.54 m dock cannot
                    # absorb, so it must not fire in the nominal case.
                    "heading_trim_tolerance_rad": math.radians(2.0)},
            allow_assist=legacy_assist_allowed, require_cargo_before=False,
            require_cargo_after=False,
        ),
        SkillSpec(
            "set_fork_height", timeout_s=20.0, max_steps=900,
            # INSERT_LIFT (-0.105) was never valid against pallet collision:
            # the pocket opening spans z 0.020-0.092 and at -0.105 the tine's
            # upper edge fouls the top deck.  Every no-assist run stalled at
            # the same x (-6.31) regardless of cross-track error (0.116 m down
            # to 0.024 m), which is a fixed obstruction, not misalignment.
            # VLA_INSERT_LIFT (-0.145) is the height measured against the real
            # collider.  The legacy path never noticed because _dock_crawl
            # pushed through and attach_cargo then disabled collision.
            # Neither collector constant completes a physical cycle, and the
            # usable band is narrow.  The lift joint bottoms out at -0.150.
            #   -0.148: tines enter the pocket and carry securely, but the
            #           pallet still hangs 13.9 mm at release, so the forks
            #           drag it back out of the destination slot.
            #   -0.133: no stall going in, but the tines ride over the top
            #           deck instead of entering the pocket -- the load is held
            #           by friction alone and is thrown off in the first turn
            #           (dropped 0.111 m, tilt 21.8 deg).
            # Bisect: at -0.141 the tines should still capture the pocket while
            # leaving ~9 mm of set-down travel against a ~7 mm hang.
            # Under depth guidance the mast stays up for the approach and comes
            # down inside dock_linear at the phase boundary, because the ego
            # camera rides the carriage: every training approach flies at
            # -0.0035 and lowers at a standstill at e_long = -0.548.  Docking
            # the whole way at insertion height put the camera 139 mm below
            # anything the head had seen, and in runs/fullnonpriv2 it reported
            # 188 mm of cross-track from the first frame and never advanced.
            params={"height": 0.0 if depth_guided_pickup else -0.141,
                    "settle_steps": 60,
                    "arm_physical_cargo": not depth_guided_pickup},
            position_tolerance_m=None, heading_tolerance_rad=None,
            require_cargo_before=False, require_cargo_after=False,
        ),
        SkillSpec(
            "dock_linear", (dock_a_x, src_y, west), timeout_s=265.0,
            max_steps=16000, position_tolerance_m=0.14,
            heading_tolerance_rad=math.radians(7.0),
            params={"line": src_y, "axis": "x", "direction": west,
                    "stop": dock_a_x, "speed": 0.35,
                    # 0.62 m of extra standoff at the align phase's 0.08-0.15
                    # m/s needs the budget to grow with it.  The retries need
                    # more still, and the budget is sized from what they have
                    # been measured to cost and to buy rather than guessed at.
                    # The nav hand-off varies by 5-25 cm along the aisle; each
                    # trim/back-off/approach cycle costs ~25 s and takes about
                    # a quarter off the cross-track, so the widest hand-off
                    # seen needs seven cycles to reach the gate.  180 s bought
                    # six of them and cut reval13_9033 off mid-convergence at
                    # 20.5 mm, having walked 117 -> 96 -> 63 -> 58 -> 59 -> 33
                    # -> 20.5: the loop was working, the clock was not.
                    "controller_timeout_s": 240.0,
                    # Only this dock.  The head was trained facing an unloaded
                    # pallet; at the destination the carried load fills the ego
                    # camera and there is nothing left for it to measure.  It
                    # is also the only dock that needs the head: cross-track
                    # here runs along the aisle, the axis the lidar cannot see.
                    "depth_guided": depth_guided_pickup,
                    # Training inserted at -0.148; -0.141 is the collider-
                    # measured height that also survives release at the
                    # destination.  7 mm of mast is second-order against the
                    # 139 mm the approach was off by.
                    "depth_insert_height_m": -0.141,
                    "settle_steps": 60,
                    # After align_to_pose: if the head already reads inside
                    # the insertion ceiling, skip the align law and insert.
                    "skip_align": bool(getattr(ns["args"], "skip_align", False))},
            allow_assist=legacy_assist_allowed,
            require_cargo_before=False, require_cargo_after=False,
        ),
        SkillSpec(
            "acquire_cargo", timeout_s=30.0, max_steps=1800,
            position_tolerance_m=None, heading_tolerance_rad=None,
            allow_assist=True, require_cargo_before=False,
            require_cargo_after=True,
        ),
        SkillSpec(
            "reverse_distance", (arc_a_x, src_y, west), timeout_s=35.0,
            max_steps=2100, position_tolerance_m=0.25,
            heading_tolerance_rad=math.radians(8.0),
            params={"distance_m": insert_a_length, "direction": west,
                    "speed": 0.50, "controller_timeout_s": 25.0,
                    "loaded": True},
            allow_assist=True, require_cargo_before=True,
            require_cargo_after=True,
        ),
        SkillSpec(
            "turn_to_heading", (line_a_x, turn_a_y, north), timeout_s=35.0,
            max_steps=2100, position_tolerance_m=0.40,
            heading_tolerance_rad=math.radians(7.0),
            params={"heading": north, "turn_velocity": -0.45,
                    "controller_timeout_s": 25.0, "loaded": True},
            allow_assist=True, require_cargo_before=True,
            require_cargo_after=True,
        ),
        SkillSpec(
            "reverse_line_to", (line_a_x, 7.60, north), timeout_s=55.0,
            max_steps=3300, position_tolerance_m=0.30,
            heading_tolerance_rad=math.radians(8.0),
            params={"line_x": line_a_x, "stop_y": 7.60, "speed": 0.60,
                    "controller_timeout_s": 45.0, "loaded": True},
            allow_assist=True, require_cargo_before=True,
            require_cargo_after=True,
        ),
        SkillSpec(
            "verify_cargo", timeout_s=2.0, max_steps=60,
            position_tolerance_m=None, heading_tolerance_rad=None,
            require_cargo_before=True, require_cargo_after=True,
        ),
        SkillSpec(
            "turn_to_heading", timeout_s=35.0, max_steps=2100,
            params={"heading": east, "turn_velocity": ns["V_TURN"],
                    "controller_timeout_s": 25.0, "loaded": True},
            position_tolerance_m=None, heading_tolerance_rad=None,
            enforce_goal=False, allow_assist=True,
            require_cargo_before=True, require_cargo_after=True,
            tags={"purpose": "enter the south transport corridor"},
        ),
        nav_to_pose_spec(
            (preturn_b_x, preturn_b_y, north), timeout_s=190.0, max_steps=11400,
            allow_reverse=False, loaded=True, allow_assist=True,
            position_tolerance_m=nav_position_tol,
            heading_tolerance_rad=nav_heading_tol, speed=0.55,
            planner_goal_tolerance_m=0.30,
            planner_heading_tolerance_rad=math.radians(6.0),
            tracker_position_tolerance_m=0.30,
            tracker_heading_tolerance_rad=math.radians(6.0),
            terminal_handoff_m=6.00,
            # Closing the loop on the identified plant (dpsi/ds = 0.549*steer,
            # de/ds = -psi) gives e'' + k*K_H*e' + k*K_L*e = 0, so
            # zeta = K_H*sqrt(k)/(2*sqrt(K_L)).  The transport pair is zeta
            # 0.31 and the VLA pair 0.70; K_H = 2*sqrt(K_L)/sqrt(k) = 4.3 is
            # critical, with omega_n = 1.17 rad/m and ~4.3 m to settle inside
            # the 6 m runway.
            terminal_line_k_lat=2.5, terminal_line_k_hdg=4.3,
            terminal_line_axis="y", terminal_line_value=preturn_b_x,
            terminal_line_direction=north,
            terminal_line_stop=preturn_b_y - 0.042,
            terminal_line_speed=0.35, terminal_line_timeout_s=60.0,
            lookahead=0.8, wheelbase_gain=1.2,
            planning_clearance_m=0.15, max_expansions=180_000,
        ),
        SkillSpec(
            "align_to_pose", (arc_b_x, dst_y, east), timeout_s=90.0,
            max_steps=5400, position_tolerance_m=align_position_tol,
            heading_tolerance_rad=align_heading_tol,
            params={"turn_velocity": ns["V_TURN"], "snap_frames": 90,
                    "loaded": True,
                    "turn_overshoot_rad": math.radians(5.66),
                    "heading_trim_tolerance_rad": math.radians(2.0),
                    # Loaded, 0.18 m/s stalls: the load transfers weight onto
                    # the front rollers and the drive wheel just spins (the
                    # dock B spec below documents the same at 0.20 m/s).
                    # 0.35 m/s carries enough momentum for the trim legs.
                    "heading_trim_speed": 0.35},
            allow_assist=True, require_cargo_before=True,
            require_cargo_after=True,
        ),
        SkillSpec(
            "dock_linear", (dock_b_x, dst_y, east), timeout_s=110.0,
            max_steps=6600, position_tolerance_m=0.14,
            heading_tolerance_rad=math.radians(7.0),
            # Do not slow this down.  At beam height the load sits 1.19 m up
            # and 1.9 m forward, which transfers weight onto the front rollers
            # and unloads the rear drive wheel: at 0.20 m/s the wheel just
            # spun (measured velocity flipped sign and oscillated while the
            # base advanced 2 mm) and the stall guard fired.  0.35 m/s carries
            # enough momentum to keep the entry moving.
            params={"line": dst_y, "axis": "x", "direction": east,
                    "stop": dock_b_x, "speed": 0.35,
                    "controller_timeout_s": 90.0, "loaded": True,
                    "place_guided": place_guided_destination},
            allow_assist=True, require_cargo_before=True,
            require_cargo_after=True,
        ),
        SkillSpec(
            "release_cargo", timeout_s=25.0, max_steps=1500,
            # Only reachable because the joint's lower limit was extended from
            # -0.150 to -0.175 at runtime.  At the authored floor the pallet
            # stayed 9.5 mm up on the tines, and with nothing under it to
            # resist their friction it tracked the base out of the slot.
            params={"height": floor_release_lift, "relax_m": 0.008,
                    "settle_steps": 180, "relax_steps": 120,
                    "post_release_steps": 60},
            position_tolerance_m=None, heading_tolerance_rad=None,
            allow_assist=True, require_cargo_before=True,
            require_cargo_after=False,
        ),
        SkillSpec(
            "reverse_distance", (dock_b_x - 1.50, dst_y, east),
            timeout_s=40.0, max_steps=2400, position_tolerance_m=0.30,
            heading_tolerance_rad=math.radians(8.0),
            params={"distance_m": 1.50, "direction": east, "speed": 0.50,
                    "controller_timeout_s": 30.0, "loaded": False},
            allow_assist=legacy_assist_allowed,
            require_cargo_before=False, require_cargo_after=False,
        ),
        SkillSpec(
            "set_fork_height", timeout_s=5.0, max_steps=180,
            params={"height": 0.0, "settle_steps": 45},
            position_tolerance_m=None, heading_tolerance_rad=None,
            require_cargo_before=False, require_cargo_after=False,
        ),
        SkillSpec(
            "settle", timeout_s=3.0, max_steps=120,
            params={"steps": 45}, position_tolerance_m=None,
            heading_tolerance_rad=None, require_cargo_before=False,
            require_cargo_after=False,
        ),
        SkillSpec(
            "verify_delivery", timeout_s=2.0, max_steps=60,
            params={"destination_xy": (dst_x, dst_y),
                    "expected_pallet_z_m": 0.0,
                    "max_abs_pallet_z_m": 0.25,
                    "max_pallet_tilt_deg": 5.0,
                    "max_box_xy_m": 0.35,
                    "min_base_to_pallet_m": 2.5},
            position_tolerance_m=0.35,
            heading_tolerance_rad=math.radians(10.0),
            require_cargo_before=False, require_cargo_after=False,
        ),
    ]
    if bool(getattr(ns["args"], "no_align", False)):
        # This aisle cannot take a 90 deg yaw at the insert X: the rear
        # corner sweeps into the opposite rack (wide_noalign2 seed 8104).
        # Keep the measured preturn→west / preturn→east arc.  --no-align
        # only skips the insert-phase align law, same as --skip-align.
        specs = _skip_insert_align(specs)
    if bool(getattr(ns["args"], "no_truth_gates", False)):
        # Strip every pose postcondition.  The error is still computed against
        # ground truth and recorded -- that is the measurement -- but it no
        # longer decides whether the run continues, so what completes is decided
        # by the sensors alone.  Cargo and delivery verification stay as gates:
        # they answer "did the physical task succeed", which is the thing being
        # measured, and load sensing is something a real truck has.
        specs = [
            spec if spec.name == "verify_delivery"
            else dataclasses.replace(
                spec, position_tolerance_m=None,
                heading_tolerance_rad=None, enforce_goal=False)
            for spec in specs
        ]
    return specs


def _skip_insert_align(specs: list) -> list:
    """Keep the aisle turn; skip the insert-phase align law if the head is in.

    Planning straight to an insert-facing pose, then yawing at the pocket,
    puts the rear into the opposite cabinet.  The north→west / north→east
    motion stays on align_to_pose, which starts 1.8 m south of the slot.
    """
    rewritten = []
    for spec in specs:
        if spec.name == "dock_linear":
            params = dict(spec.params)
            params["skip_align"] = True
            spec = dataclasses.replace(spec, params=params)
        rewritten.append(spec)
    return rewritten


def integration_metadata(namespace: Mapping[str, Any]) -> dict[str, Any]:
    state = namespace.get("_ATOMIC_STATE") or {}
    return {
        "schema": ADAPTER_SCHEMA,
        "mesh_path": state.get("mesh_path"),
        "assist_events": list(state.get("assist_events", ())),
        "assist_event_count": int(state.get("assist_counter", 0)),
        "coordinate_contract": (
            "pose=(x,y,yaw,heading); positive semantic velocity follows heading; "
            "semantic steer is multiplied by calibrated steer_sign exactly once"
        ),
    }

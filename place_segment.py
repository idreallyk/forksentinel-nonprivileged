"""The placement segment, injected into the pinned collector at load time.

The collector only knows how to collect the *pickup* dock, and it may not be
edited, so this module supplies the destination-side counterpart as source text
that ``run_place_segment.py`` splices into the collector's own namespace.

Why a new segment at all: the pickup head answers "where are my tines relative
to the pallet in front of me".  At the destination the pallet in front of the
camera is the one already on the forks, so that head reports "fully inserted,
0.22 m" for the whole approach -- literally true, and useless.  Measured on
runs/nonpriv_full2: over 0.90 m of travel its e_long moved 117 mm and was not
even monotonic, against 983 mm on the pickup dock.  A head for this segment
needs targets expressed against the destination bay, which means episodes that
record the destination bay.

Everything the segment leans on is measured rather than assumed:
the carried-load offset comes from a completed physical run, and the episode
refuses to record unless the load is genuinely riding the tines.
"""

from __future__ import annotations

# Carried-pallet pose in the vehicle frame, measured on runs/nonpriv_full2 at
# 013:dock_linear with the mast at LIFT_CARRY: forward 1.9290, lateral 0.0790,
# world z 0.4901, box 0.1380 above the pallet.  The load walks back along the
# backrest-less tines during a real pickup, so this is where it actually ends
# up rather than where a nominal insertion would put it.
CARRY_FORWARD_M = 1.9290
CARRY_LATERAL_M = 0.0790
CARRY_Z_M = 0.4901
BOX_ABOVE_PALLET_M = 0.1380

PLACE_SEGMENT_SOURCE = '''

# ---- placement segment (injected; collector file remains untouched) ----
PLACE_CARRY_FORWARD_M = {carry_forward}
PLACE_CARRY_LATERAL_M = {carry_lateral}
PLACE_CARRY_Z_M = {carry_z}
PLACE_BOX_ABOVE_PALLET_M = {box_above}


def _place_set_fork_friction(static_friction, dynamic_friction):
    """Retune the bound fork contact material without rebinding it."""
    if VLA_LIFT_CONTACT_MATERIAL is None:
        raise RuntimeError("placement segment requires the fork contact material")
    material_api = UsdPhysics.MaterialAPI.Get(
        stage, VLA_LIFT_CONTACT_MATERIAL.GetPath())
    material_api.GetStaticFrictionAttr().Set(float(static_friction))
    material_api.GetDynamicFrictionAttr().Set(float(dynamic_friction))
    # The combine mode matters as much as the value: PhysX averages by default,
    # so a low tine against high-friction cargo would still grip.
    VLA_LIFT_CONTACT_MATERIAL.GetPrim().CreateAttribute(
        "physxMaterial:frictionCombineMode",
        Sdf.ValueTypeNames.Token,
    ).Set("min")


def _place_sample_perturbation(seed, rng):
    """Same stratified curriculum shape as the pickup segment.

    The ranges are the pickup ones: they were chosen to be visibly non-trivial
    but aisle-safe, and the destination approach has the same aisle width and
    the same rear-steer plant, so there is no reason to invent new numbers.
    """
    difficulty = ("easy", "medium", "medium", "hard", "hard")[seed % 5]
    ranges = {{
        "easy": ((0.025, 0.04), (1.0, 1.5), (0.58, 0.62)),
        "medium": ((0.04, 0.055), (1.5, 2.0), (0.60, 0.64)),
        "hard": ((0.055, 0.07), (2.0, 2.5), (0.62, 0.66)),
    }}
    lateral_range, yaw_range, approach_range = ranges[difficulty]
    lateral = float(rng.uniform(*lateral_range))
    yaw_deg = float(rng.uniform(*yaw_range))
    lateral *= -1.0 if int(rng.randint(0, 2)) == 0 else 1.0
    yaw_deg *= -1.0 if int(rng.randint(0, 2)) == 0 else 1.0
    return {{
        "difficulty": difficulty,
        "planned_lateral_offset_m": lateral,
        "planned_yaw_offset_deg": yaw_deg,
        "planned_approach_distance_m": float(rng.uniform(*approach_range)),
        # How far back along the tines the load is riding.  In a real cycle
        # this varies with how the pickup went; holding it fixed would let the
        # head treat the carried pallet as a landmark, which it is not.
        "carry_forward_offset_m": float(rng.uniform(-0.12, 0.12)),
        "carry_lateral_offset_m": float(rng.uniform(-0.05, 0.05)),
    }}


def _place_dock_fork_tips(line_y, direction, stop_x, v, timeout,
                          tip_tolerance, heading_tolerance_deg,
                          tip_gain, heading_gain, max_steer_deg,
                          fine_phase_name=None,
                          fine_phase_at_remaining=0.25):
    """The expert's fork-tip dock, with the cross-track sign made frame-correct.

    ``_vla_dock_fork_tips`` computes ``steer = tip_gain * (tip_y - line_y)
    + ...``, which is only correct for a westbound approach.  It has never been
    flown any other way, so the hard-coded sign went unnoticed; used eastbound
    it is positive feedback, and the first placement episode diverged to
    0.379 m of cross-track and -12.4 deg of heading before the terminal gate
    caught it.  ``dock_straight`` gets this right by flipping the lateral term
    with ``cos(direction)``, and this does the same.

    At ``direction = pi`` the expression below reduces to the expert's exactly,
    so pickup behaviour is unchanged and the two segments stay comparable.
    """
    global phase_name
    t0 = sim_time
    max_steer = math.radians(max_steer_deg)
    while True:
        if sim_time - t0 > timeout:
            raise PhaseTimeout(
                f"place fork-tip dock timeout: stop_x={{stop_x:.3f}}, "
                f"pose={{get_pose()}}")
        x, y, yaw, heading = get_pose()
        tips = _vla_planar_fork_tips([x, y, yaw])
        # Cross-track in the direction-of-travel frame, not in world y.
        cross = (float(tips["center_xy"][1]) - line_y) * math.cos(direction)
        heading_error = wrap(direction - heading)
        done = (x - stop_x) * math.copysign(1, math.cos(direction)) >= 0
        if done:
            if (abs(cross) > tip_tolerance
                    or abs(heading_error) > math.radians(heading_tolerance_deg)):
                raise RuntimeError(
                    "place fork-tip alignment gate failed: "
                    f"cross={{cross:+.3f}}m "
                    f"heading={{math.degrees(heading_error):+.2f}}deg "
                    f"(limits={{tip_tolerance:.3f}}m/"
                    f"{{heading_tolerance_deg:.1f}}deg)")
            vla_policy_step(0.0, 0.0, 0.0)
            return
        steer = float(np.clip(-tip_gain * cross + heading_gain * heading_error,
                              -max_steer, max_steer))
        remaining = abs(float(x - stop_x))
        if fine_phase_name is not None and remaining <= fine_phase_at_remaining:
            phase_name = fine_phase_name
        command_speed = min(v, max(0.08, 0.65 * remaining))
        vla_policy_step(command_speed, steer_sign * steer, 0.0)


def _place_put_load_on_forks(forward, lateral, height, rest_yaw):
    """Set the pallet and box onto the tines at a given vehicle-frame offset."""
    x, y, _yaw, heading = get_pose()
    east_x = math.cos(heading)
    east_y = math.sin(heading)
    px = x + forward * east_x - lateral * east_y
    py = y + forward * east_y + lateral * east_x
    # Carried, the pallet is rotated by pi from its resting yaw: the truck
    # picked it up facing west and now faces east.
    yaw = wrap(rest_yaw + math.pi)
    quaternion = np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])
    for prim, path, position in (
            (pallet_prim, "/World/cargo_pallet", (px, py, height)),
            (box_prim, "/World/cargo_box",
             (px, py, height + PLACE_BOX_ABOVE_PALLET_M))):
        prim.set_world_pose(np.array(position), quaternion)
        ops = UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps()
        ops[0].Set(Gf.Vec3d(*(float(value) for value in position)))
        ops[1].Set(Gf.Quatf(*(float(value) for value in quaternion)))


def _place_load_rel_to_base():
    position, _ = pallet_prim.get_world_pose()
    x, y, _yaw, heading = get_pose()
    dx = float(position[0]) - x
    dy = float(position[1]) - y
    return (dx * math.cos(heading) + dy * math.sin(heading),
            -dx * math.sin(heading) + dy * math.cos(heading),
            float(position[2]))


def run_place_segment(seed):
    """Physics-only placement segment: approach the destination bay loaded.

    Recording starts only after the load is verified to be riding the tines,
    so a spawn that dropped the pallet produces a failed episode rather than a
    silently mislabelled one.
    """
    global phase_name, ep_seed, _vla_initial_perturbation, _vla_lift_target
    ep_seed = seed
    # Module-level and never reset by the collector, so without this the second
    # episode inherits the first one's mast target.
    _vla_lift_target = None
    dst_x, dst_y = float(DST[0]), float(DST[1])
    east = 0.0
    arc_b_x = (dst_x - RACK_HALF_DEPTH - 0.10) - FORK_TIP
    dock_b_x = (dst_x - RACK_HALF_DEPTH) - MAST_REACH - INSERT_BACKOFF

    reset_cargo()
    # REST_PALLET is captured after warmup, so the resting yaw is read here
    # rather than baked in at import time.
    rest_quaternion = pallet_prim.get_world_pose()[1]
    rest_yaw = 2.0 * math.atan2(float(rest_quaternion[3]),
                                float(rest_quaternion[0]))
    clear_slot(DST, "place_destination")
    set_lift(LIFT_CARRY, settle=25)

    rng = np.random.RandomState((seed * 2654435761) % (2 ** 31))
    perturbation = _place_sample_perturbation(seed, rng)
    approach = perturbation["planned_approach_distance_m"]
    jitter_y = perturbation["planned_lateral_offset_m"]
    jitter_heading = math.radians(perturbation["planned_yaw_offset_deg"])

    # Eastbound: the approach starts short of the arc end, at smaller x.
    x0 = arc_b_x - approach
    y0 = dst_y + jitter_y
    yaw0 = wrap(east + jitter_heading - math.pi)
    position, _ = robot.get_world_pose()
    robot.set_world_pose(
        np.array([x0, y0, position[2]]),
        np.array([math.cos(yaw0 / 2.0), 0.0, 0.0, math.sin(yaw0 / 2.0)]))
    anchor_base()
    robot.set_joint_velocities(np.zeros(robot.num_dof))
    step(0, 0, n=20)

    _place_put_load_on_forks(
        PLACE_CARRY_FORWARD_M + perturbation["carry_forward_offset_m"],
        PLACE_CARRY_LATERAL_M + perturbation["carry_lateral_offset_m"],
        PLACE_CARRY_Z_M, rest_yaw)
    _vla_release_physical_cargo()
    _place_set_fork_friction(2.0, 1.5)   # grip: the load must ride, not slide
    reference = _place_load_rel_to_base()
    step(0, 0, n=45)
    settled = _place_load_rel_to_base()

    drop = reference[2] - settled[2]
    slid = math.hypot(settled[0] - reference[0], settled[1] - reference[1])
    tilt = float(_vla_pallet_tilt_deg(
        [float(value) for value in pallet_prim.get_world_pose()[1]]))
    if drop > 0.05 or slid > 0.10 or tilt > 6.0:
        raise RuntimeError(
            "placement spawn did not seat the load: "
            f"drop={{drop:.3f}}m slid={{slid:.3f}}m tilt={{tilt:.2f}}deg")

    measured_x, measured_y, _, measured_heading = get_pose()
    _vla_initial_perturbation = {{
        **perturbation,
        "segment": "place",
        "dst_slot": args.dst_slot,
        "measured_lateral_offset_m": round(float(measured_y - dst_y), 6),
        "measured_yaw_offset_deg": round(
            math.degrees(wrap(measured_heading - east)), 6),
        "measured_approach_distance_m": round(float(arc_b_x - measured_x), 6),
        "measured_carry_forward_m": round(settled[0], 6),
        "measured_carry_lateral_m": round(settled[1], 6),
        "seated_drop_m": round(drop, 6),
        "seated_tilt_deg": round(tilt, 4),
    }}
    log(f"place segment start: ({{measured_x:.3f}},{{measured_y:.3f}}), "
        f"perturbation={{_vla_initial_perturbation}}")

    # The expert law, unchanged: this is the same controller the pickup episodes
    # were flown with, so a head trained here inherits the same action
    # distribution and the same regression target for the control gains.
    phase_name = "coarse_align_place"
    _place_dock_fork_tips(
        dst_y,
        east,
        dock_b_x,
        v=0.15,
        timeout=25.0,
        tip_tolerance=0.030,
        heading_tolerance_deg=2.0,
        tip_gain=3.0,
        heading_gain=2.0,
        max_steer_deg=20.0,
        fine_phase_name="fine_align_place",
    )
    phase_name = "done"
    vla_policy_step(0.0, 0.0, 0.0)
# ---- end placement segment ----
'''

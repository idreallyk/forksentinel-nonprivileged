"""Run the validated no-anomaly A4-to-B4 task using atomic skills only.

The original collector is hash-bound and never edited.  This runner applies a
small in-memory transformation that:

* installs the face-map planner and fail-closed ``SkillExecutor``;
* replaces ``run_task`` with an atomic-skill-only orchestrator;
* checkpoints every physics step against the active skill budget;
* writes active-skill telemetry per frame and the full trace to ``meta.json``;
* uses JPEG and disables the unused third RGB-D stream for the first smoke.

Example::

    C:\\isaacsim\\python.bat run_atomic_fulltask.py --row 3 --src-slot 4 \\
        --dst-slot 4 --seed 8104 --out C:\\path\\to\\episode --no-video
"""

from __future__ import annotations

import ast
import hashlib
import os
import sys
from pathlib import Path

import scan_rate_gate


HERE = Path(__file__).resolve().parent
COLLECTOR_DIR = Path(os.environ.get(
    "FORKSENTINEL_COLLECTOR_DIR",
    r"C:\Users\70650\Desktop\Forklift_DATACOLLECTION",
))
SOURCE = COLLECTOR_DIR / "collect_episode.py"
MESH = Path(os.environ.get(
    "FORKSENTINEL_MESH_OCCUPANCY",
    str(HERE / "mesh_occupancy.npz"),
))
# The pickup head, retrained on 214 row-3 episodes: e_lat RMSE 1.54 mm, e_yaw
# 0.068 deg.  The original v3 head (800 episodes across rows 0 and 2, kept as
# pose_head_isaac.pt) is not usable here.  It scored 2.17 mm on its own split
# but carried a -33 mm bias on row 3, and in runs/fullnonpriv1 that bias put
# the sign of the correction wrong at a +54 mm entry: the tines missed the
# pockets, the view left the training distribution, e_long froze, and the truck
# drove 1.665 m instead of 0.855 m -- through the pallet and into the rack.
# M4/M5 survived it only because their entry cross-track happened to be small.
#
# This file is the re-serialised copy written by export_pose_head_for_isaac.py:
# the trained checkpoints are pickled under numpy 2.3 and Isaac Sim's numpy 1.x
# cannot unpickle them.  Same weights, verified by hashing the tensor values on
# both sides.
DEPTH_POSE_HEAD = Path(os.environ.get(
    "FORKSENTINEL_DEPTH_POSE_HEAD",
    str(HERE / "pose_head_r3_isaac.pt"),
))
# The destination head, trained on placement episodes.  The pickup head cannot
# stand in for it: at the destination its target -- the pallet in front of the
# camera -- is the one already on the forks, so it reports "fully inserted" for
# the whole approach.
PLACE_POSE_HEAD = Path(os.environ.get(
    "FORKSENTINEL_PLACE_POSE_HEAD",
    str(HERE / "place_head_isaac.pt"),
))
EXPECTED_COLLECTOR_SHA256 = (
    "bec8b9a9feaff2948d29dbf0c826a1cf"
    "145a7f9fa40c612a785cfd55ee2d3a13"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def replace_once(source: str, old: str, new: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"collector drift: expected one occurrence, got {count}: {old[:90]!r}"
        )
    return source.replace(old, new, 1)


INSTALL = '''
# ---- atomic full-task binding (in-memory; collector file remains untouched) ----
import sys as _atomic_sys
_atomic_sys.path.insert(0, r"{kit}")
from atomic_collector_adapter import build_fulltask_specs as _build_atomic_specs
from atomic_collector_adapter import integration_metadata as _atomic_integration_metadata
from atomic_collector_adapter import install_atomic_collector as _install_atomic_collector

if args.segment or args.vla_v2 or args.vla_v3 or args.cam_sweep:
    raise RuntimeError("atomic full-task runner only accepts the normal full-task mode")
# Ground bays 4/7/10 are the empty painted slots; every other index still
# holds a warehouse pallet.  Geometry in build_fulltask_specs is taken from
# SRC/DST, so any of these three pairs is a real task, not just A4->B4.
_EMPTY_BAYS = (4, 7, 10)
if args.row != 3 or args.src_slot not in _EMPTY_BAYS or args.dst_slot not in _EMPTY_BAYS:
    raise RuntimeError(
        "atomic full-task is locked to row 3 and empty bays 4/7/10")
if args.smoke:
    raise RuntimeError("--smoke bypasses the requested A4-to-B4 full task")

_ATOMIC_EXECUTOR = _install_atomic_collector(globals(), r"{mesh}")
_ATOMIC_SPECS = _build_atomic_specs(globals())
_ATOMIC_EXECUTOR.assert_ready(_ATOMIC_SPECS)
# ---- end atomic full-task binding ----
'''


ATOMIC_RUN_TASK = '''def run_task():
    global phase_name, recording
    recording = True
    _ATOMIC_EXECUTOR.assert_ready(_ATOMIC_SPECS)
    dump_meta("running")
    log("=== atomic-skill recording started ===")
    for _atomic_spec in _ATOMIC_SPECS:
        phase_name = f"atomic:{_atomic_spec.name}"
        _ATOMIC_EXECUTOR.run(_atomic_spec)
    recording = False
    log("=== atomic-skill task completed ===")


'''


ROS2_SENSOR_KEEP_SOURCE = '''_ROS2_SENSOR_KEEP = {
    "/World/ROS_Clock",
    f"{FORKLIFT}/ros_clock",
    f"{FORKLIFT}/ros_lidars",
    f"{FORKLIFT}/transform_tree_odometry",
    f"{FORKLIFT}/joint_state_pub",
}
'''


def ros2_sensor_transform(source: str, enabled: bool) -> str:
    """Publish the vehicle's own sensors over ROS 2 while keeping local control.

    The asset already carries the whole official bridge -- ``/clock``,
    ``front_2d_lidar/scan``, odometry plus the map/odom/base_link TF tree,
    ``joint_states`` -- and the collector deactivates all of it so the
    publishers do not fight its in-process ``step()``.

    Only the sensing graphs come back.  ``{FORKLIFT}/drive`` stays disabled on
    purpose: it holds the Ackermann subscriber and articulation controllers,
    which would fight ``step()`` for the joints.  So Isaac keeps driving the
    validated trajectory locally while Nav2 sees the sensor stream and can be
    scored against ground truth before it is ever given control.
    """
    if not enabled:
        return source
    # A standalone SimulationApp does not load isaacsim.ros2.bridge, so every
    # ROS2* node in the asset's graphs resolves to nothing -- the first attempt
    # produced 28 "Could not find node type interface for
    # 'isaacsim.ros2.bridge.*'" warnings and published no topics at all.
    # Enabling the graphs is useless until the extension backing them exists.
    # open_usd loads the stage inside the SimulationApp constructor, before any
    # extension can be enabled, so every ROS2* node in the asset's graphs fails
    # to resolve (28 "Could not find node type interface" warnings) and stays
    # broken -- toggling the prims afterwards does not re-resolve them.  Boot
    # without the scene, bring the bridge up, then open the stage so the graphs
    # resolve against a live extension.
    source = replace_once(
        source,
        '    "open_usd": SCENE.replace("\\\\", "/"),\n',
        "",
    )
    source = replace_once(
        source,
        '    "create_new_stage": False,\n'
        "})\n",
        '    "create_new_stage": False,\n'
        "})\n"
        "from isaacsim.core.utils.extensions import enable_extension "
        "# noqa: E402\n"
        'enable_extension("isaacsim.ros2.bridge")\n'
        "for _ in range(10):\n"
        "    sim_app.update()\n"
        "import omni.usd as _ros2_omni_usd  # noqa: E402\n"
        '_ros2_omni_usd.get_context().open_stage(SCENE.replace("\\\\", "/"))\n'
        "for _ in range(10):\n"
        "    sim_app.update()\n",
    )
    source = replace_once(
        source,
        "    prim = stage.GetPrimAtPath(p)\n"
        "    if prim and prim.IsValid():\n"
        "        prim.SetActive(False)\n"
        'log("ROS OmniGraph 已停用(仅本次运行, 不写回场景文件)")\n',
        "    prim = stage.GetPrimAtPath(p)\n"
        "    if not (prim and prim.IsValid()):\n"
        "        continue\n"
        "    if p in _ROS2_SENSOR_KEEP:\n"
        "        # SimulationApp opens the stage during construction, so the\n"
        "        # graphs were evaluated before the bridge extension existed\n"
        "        # and every ROS2* node failed to resolve.  The extension is\n"
        "        # loaded by now; toggling forces OmniGraph to resolve again.\n"
        "        prim.SetActive(False)\n"
        "        prim.SetActive(True)\n"
        "        continue\n"
        "    if prim and prim.IsValid():\n"
        "        prim.SetActive(False)\n"
        'log("ROS OmniGraph 已停用(仅本次运行, 不写回场景文件); '
        '传感器图保留: " + ", ".join(sorted(_ROS2_SENSOR_KEEP)))\n',
    )
    return replace_once(
        source,
        "# 关掉 ROS / 旧图，避免和脚本控制打架\n",
        "# 关掉 ROS / 旧图，避免和脚本控制打架\n" + ROS2_SENSOR_KEEP_SOURCE,
    )


def nonprivileged_nav_transform(source: str, enabled: bool) -> str:
    """Drive the navigation skills from the scan-matched pose.

    Replaces ``get_pose`` in the collector namespace rather than the sixteen
    call sites in the adapter, because the collector's own control primitives
    (dock_straight, turn_to_heading, reverse_straight, reverse_line) read it
    too and would otherwise keep seeing ground truth.

    Docking is left privileged here; it needs millimetre cross-track on the
    axis the lidar cannot resolve, and that is the depth head's job.  Splitting
    the two swaps keeps a closed-loop failure attributable to one change.
    """
    if not enabled:
        return source
    # The adapter reads this to widen its navigation postconditions to the
    # estimator's demonstrated accuracy.
    source = replace_once(
        source,
        "args = parser.parse_args()\n",
        "args = parser.parse_args()\nargs.nonprivileged_nav = True\n",
    )
    calibration = HERE / "runs" / "lidar_ok1" / "scan_map_alignment.json"
    occupancy = HERE / "lidar_occupancy.npz"
    # Anchored on the line after the executor is built: the install line itself
    # has already had its {mesh} placeholder substituted by this point.  Landing
    # here also guarantees the swap happens after install_atomic_collector has
    # captured the true get_pose for the evaluation context.
    source = replace_once(
        source,
        "_ATOMIC_SPECS = _build_atomic_specs(globals())\n",
        "from nonprivileged_pose import NonPrivilegedPose as _NonPrivPose\n"
        "_NONPRIV = _NonPrivPose(\n"
        f'    globals(), r"{calibration}", r"{occupancy}",\n'
        "    _LIDAR_RECORDER, log)\n"
        "_NONPRIV.active_skill = lambda: _ATOMIC_EXECUTOR.active_skill\n"
        "get_pose = _NONPRIV.get_pose\n"
        "_ATOMIC_SPECS = _build_atomic_specs(globals())\n",
    )
    # Feed the estimator every physics step, whichever skill is running, so it
    # stays tracked through the privileged phases instead of being re-seeded.
    source = replace_once(
        source,
        "        _ATOMIC_CHECKPOINT()\n",
        "        _ATOMIC_CHECKPOINT()\n"
        "        _NONPRIV.checkpoint()\n",
    )
    # Anchored on the task itself, not on any of the startup lines before it:
    # the filter is seeded from the truth pose, so it has to be seeded from the
    # pose the task actually begins at.  Anchored earlier it was seeded ahead of
    # the lidar rate check, whose steps bypass the collector's step() and so
    # tick no estimator -- the truck crept 2.485 m during the check and the
    # filter kept the pose it had been given, 2.485 m behind, for the whole
    # episode.  A local scan matcher searches +-0.12 m; it never came back.
    source = replace_once(
        source,
        "            run_task()\n",
        "            _NONPRIV.start()\n"
        "            run_task()\n",
    )
    return replace_once(
        source,
        '    meta["lidar_recording"] = _LIDAR_RECORDER.save(\n',
        '    meta["nonprivileged_pose"] = _NONPRIV.report()\n'
        '    meta["lidar_recording"] = _LIDAR_RECORDER.save(\n',
    )


def no_truth_gates_transform(source: str, enabled: bool) -> str:
    """Demote every ground-truth gate to a recorder.

    The run then consumes no simulator truth at all beyond the initial pose the
    robot is given by the problem statement: no per-skill pose postcondition
    decides whether to continue, and no 60 Hz footprint check aborts on a
    collision the truck could not have sensed.  Both verdicts are still computed
    and written to the trace, so what would have fired is still measurable --
    it just no longer changes the trajectory.
    """
    if not enabled:
        return source
    source = replace_once(
        source,
        "args = parser.parse_args()\n",
        "args = parser.parse_args()\nargs.no_truth_gates = True\n",
    )
    return replace_once(
        source,
        '    meta["atomic_skills"] = _ATOMIC_EXECUTOR.telemetry()\n',
        '    meta["advisory_gate_events"] = _ATOMIC_STATE.get(\n'
        '        "advisory_gate_events", [])\n'
        '    meta["atomic_skills"] = _ATOMIC_EXECUTOR.telemetry()\n',
    )


def pallet_damage_transform(source: str, key: str | None) -> str:
    """Damage the source pallet before the run, per NWPCA §7.1.

    Applied once, right after the collector finishes building the pallet and
    its hand-made colliders, so both the visual mesh the depth head reads and
    the primitive boxes the tines hit are damaged together.  ``reset_cargo``
    only rewrites poses, so the damage survives every episode-level reset.

    Nothing is written back to the asset: the edit lives in this session's
    stage, exactly like every other runtime change in this runner.
    """
    if key is None:
        return source
    # Anchored before the SingleRigidPrim wrappers exist.  Editing a collider
    # between constructing one and initialising it invalidates its physics view
    # -- the first attempt died in RigidPrim._on_physics_ready with "Failed to
    # get rigid body velocities" -- so the damage lands while the pallet is
    # still only USD.
    source = replace_once(
        source,
        '    box = stage.DefinePrim("/World/cargo_box", "Xform")\n',
        "    import sys as _damage_sys\n"
        f'    _damage_sys.path.insert(0, r"{HERE}")\n'
        "    from pallet_damage import PalletDamage as _PalletDamage\n"
        "    from pallet_damage import build_graded_catalogue as _damage_catalogue\n"
        "    _damage = _PalletDamage(stage, UsdGeom, UsdPhysics, Gf, logger=log)\n"
        '    globals()["_PALLET_DAMAGE_REPORT"] = _damage.apply(\n'
        f'        r"{key}", _damage_catalogue())\n'
        '    box = stage.DefinePrim("/World/cargo_box", "Xform")\n',
    )
    return replace_once(
        source,
        '    meta["atomic_skills"] = _ATOMIC_EXECUTOR.telemetry()\n',
        '    meta["pallet_damage"] = _PALLET_DAMAGE_REPORT\n'
        '    meta["atomic_skills"] = _ATOMIC_EXECUTOR.telemetry()\n',
    )


def place_dock_transform(source: str, checkpoint: Path | None) -> str:
    """Drive the destination dock from the placement pose head.

    Same shape as depth_dock_transform: the adapter builds the head and the
    controller when it installs, and only the 013 spec carries ``place_guided``.
    """
    if checkpoint is None:
        return source
    source = replace_once(
        source,
        "args = parser.parse_args()\n",
        "args = parser.parse_args()\n"
        f'args.place_pose_head = r"{checkpoint}"\n',
    )
    return replace_once(
        source,
        '    meta["atomic_skills"] = _ATOMIC_EXECUTOR.telemetry()\n',
        '    if _ATOMIC_STATE.get("place_head") is not None:\n'
        '        meta["place_pose_head"] = _ATOMIC_STATE["place_head"].report()\n'
        '        meta["place_docking"] = _ATOMIC_STATE["place_docking"].report()\n'
        '    meta["atomic_skills"] = _ATOMIC_EXECUTOR.telemetry()\n',
    )


def skip_align_transform(source: str, enabled: bool) -> str:
    """After align_to_pose, insert if the head is already inside the ceiling."""
    if not enabled:
        return source
    return replace_once(
        source,
        "args = parser.parse_args()\n",
        "args = parser.parse_args()\nargs.skip_align = True\n",
    )


def no_align_transform(source: str, enabled: bool) -> str:
    """Skip the insert align law.  The aisle 90 deg turn stays on align_to_pose."""
    if not enabled:
        return source
    return replace_once(
        source,
        "args = parser.parse_args()\n",
        "args = parser.parse_args()\nargs.no_align = True\n",
    )


def skill_policy_transform(source: str, enabled: bool) -> str:
    """Pick the next skill at runtime from observations, not a fixed list.

    The instantiated specs stay as the vocabulary (assert_ready still sees
    them); only the iteration source changes, so the AST gate's shape --
    exactly one executor.run inside the skill loop -- is preserved.
    """
    if not enabled:
        return source
    source = replace_once(
        source,
        "from atomic_collector_adapter import build_fulltask_specs "
        "as _build_atomic_specs\n",
        "from atomic_collector_adapter import build_fulltask_specs "
        "as _build_atomic_specs\n"
        "from skill_policy import policy_spec_stream as _atomic_policy_stream\n"
        "from skill_policy import policy_telemetry as _atomic_policy_telemetry\n",
    )
    source = replace_once(
        source,
        "    for _atomic_spec in _ATOMIC_SPECS:\n",
        "    for _atomic_spec in _atomic_policy_stream("
        "globals(), _ATOMIC_EXECUTOR, _ATOMIC_SPECS):\n",
    )
    return replace_once(
        source,
        '    meta["atomic_skills"] = _ATOMIC_EXECUTOR.telemetry()\n',
        '    meta["atomic_skills"] = _ATOMIC_EXECUTOR.telemetry()\n'
        '    meta["skill_policy"] = _atomic_policy_telemetry()\n',
    )


def depth_dock_transform(source: str, checkpoint: Path | None) -> str:
    """Drive the pickup dock from the trained depth pose head.

    Nothing is patched at the call site: the adapter reads
    ``args.depth_pose_head`` when it installs, builds the head and the
    controller there, and the pickup ``dock_linear`` spec carries
    ``depth_guided`` so only that one skill changes source.  The destination
    dock has its own head -- the pickup one's target at the destination is the
    pallet already on the forks, which never moves relative to the camera.
    """
    if checkpoint is None:
        return source
    source = replace_once(
        source,
        "args = parser.parse_args()\n",
        "args = parser.parse_args()\n"
        f'args.depth_pose_head = r"{checkpoint}"\n',
    )
    # Anchored on the telemetry line, so this transform must run after the
    # provenance block that inserts it.
    return replace_once(
        source,
        '    meta["atomic_skills"] = _ATOMIC_EXECUTOR.telemetry()\n',
        '    if _ATOMIC_STATE.get("depth_head") is not None:\n'
        '        meta["depth_pose_head"] = _ATOMIC_STATE["depth_head"].report()\n'
        '        meta["depth_docking"] = _ATOMIC_STATE["depth_docking"].report()\n'
        '    meta["atomic_skills"] = _ATOMIC_EXECUTOR.telemetry()\n',
    )


def timeline_play_transform(source: str, enabled: bool) -> str:
    """Play the timeline, which the collector never does.

    The collector drives physics with ``world.step()`` and never starts the
    timeline, so any OmniGraph or RTX sensor that keys off playback stays
    inert.  The lidar path plays the timeline itself, immediately after
    attaching, to match the probe ordering; this covers the ROS-only case.
    """
    if not enabled:
        return source
    return replace_once(
        source,
        "world.reset()\n",
        "world.reset()\n"
        "import omni.timeline as _timeline_module  # noqa: E402\n"
        "_timeline_module.get_timeline_interface().play()\n"
        'log("时间线已 play(仅本次运行)")\n',
    )


def physical_cargo_transform(source: str, enabled: bool) -> str:
    """Carry the pallet by contact instead of by a kinematic attachment.

    RECONSTRUCTED.  The original was lost to an editing mistake on
    2026-08-16; this is re-derived from the collector's anchors, from the log
    lines the surviving runs emitted, and from the effects recorded in
    运动学辅助剥离_工作记录.md.  Behavioural contract, not byte-for-byte:

    * ``args.physical_cargo`` set, which the adapter reads to swap
      ``attach_cargo`` for a contact carry;
    * six ``if args.vla_v2:`` gates widened (friction materials, pallet and
      box asset collisions, pallet cube friction, cardbox primitive collider,
      lift-mesh collider) so the atomic run gets known fork-pocket geometry
      without setting ``--vla-v2`` (INSTALL rejects it);
    * the inner ``vla_v3`` tine branch opened, otherwise the connected convex
      hull seals the gap between the tines and walls the pallet at 0.47 m
      behind the tips;
    * the lift joint's lower limit relaxed from -0.150 to -0.175.  Path is
      ``{FORKLIFT}/lift_joint``, read off the scene (lift_limits.json /
      probe_lift_joint.py), not guessed under lift_joints/.
    """
    if not enabled:
        return source
    source = replace_once(
        source,
        "args = parser.parse_args()\n",
        "args = parser.parse_args()\nargs.physical_cargo = True\n",
    )

    # The friction materials, the manual colliders and the VLA collision layout
    # are all gated on --vla-v2, which the atomic runner must not set (INSTALL
    # rejects it).  Widen the gates instead.
    for old in (
        "if args.vla_v2:\n"
        "    VLA_FRICTION_MATERIAL = UsdShade.Material.Define(\n",
    ):
        source = replace_once(
            source, old,
            old.replace("if args.vla_v2:", "if args.vla_v2 or args.physical_cargo:"))

    source = replace_once(
        source,
        "    if args.vla_v2:\n"
        "        disable_referenced_asset_collisions(pallet)\n",
        "    if args.vla_v2 or args.physical_cargo:\n"
        "        disable_referenced_asset_collisions(pallet)\n",
    )
    source = replace_once(
        source,
        "    if args.vla_v2:\n"
        "        disable_referenced_asset_collisions(box)\n",
        "    if args.vla_v2 or args.physical_cargo:\n"
        "        disable_referenced_asset_collisions(box)\n",
    )
    # The cardbox's own primitive collider.  Without it the layout check counts
    # five of the six colliders it expects, and it is right to refuse: the box
    # would have no collision at all and could not rest on the pallet.
    source = replace_once(
        source,
        "    if args.vla_v2:\n"
        "        center = [(local_lo[i] + local_hi[i]) / 2.0 for i in range(3)]\n",
        "    if args.vla_v2 or args.physical_cargo:\n"
        "        center = [(local_lo[i] + local_hi[i]) / 2.0 for i in range(3)]\n",
    )
    source = replace_once(
        source,
        "            if args.vla_v2:\n"
        "                bind_vla_friction(cube.GetPrim())\n",
        "            if args.vla_v2 or args.physical_cargo:\n"
        "                bind_vla_friction(cube.GetPrim())\n",
    )

    # Relax the mast's lower travel limit.  Measured: at the stock -0.150 the
    # pallet still hangs 9.5 mm at release and the tines drag it back out.
    source = replace_once(
        source,
        "log(f\"DOF: {robot.dof_names}\")\n",
        "log(f\"DOF: {robot.dof_names}\")\n"
        # Read off the scene with probe_lift_joint.py, not guessed: the joint
        # sits directly under the articulation root, unlike the wheel joints
        # which are grouped under back_wheel_joints/.  Guessing that grouping
        # left the limit at -0.150, the mast could not reach the -0.170 release
        # height, and the pallet was let go 20 mm high -- 186 mm of delivery
        # error against the baseline's 53.
        "_lift_joint_prim = stage.GetPrimAtPath(f\"{FORKLIFT}/lift_joint\")\n"
        "if not (_lift_joint_prim and _lift_joint_prim.IsValid()):\n"
        "    raise RuntimeError(\n"
        "        f\"lift joint not found at {FORKLIFT}/lift_joint; \"\n"
        "        \"physical cargo needs its lower limit relaxed\")\n"
        "_lift_limit = UsdPhysics.PrismaticJoint(_lift_joint_prim)\n"
        "_lift_lower_old = _lift_limit.GetLowerLimitAttr().Get()\n"
        "_lift_limit.GetLowerLimitAttr().Set(-0.175)\n"
        "log(f\"升降关节限位 {_lift_lower_old:.4f} -> -0.1750 \"\n"
        "    \"(仅本次运行, 不写回场景文件)\")\n",
    )

    # The whole lift-collider block sits under its own args.vla_v2 gate, so
    # widening only the inner vla_v3 test leaves it dead: the run then keeps the
    # connected convex hull, which seals the gap between the tines and behaves
    # like a wall at the pallet face.  Both gates have to open.
    source = replace_once(
        source,
        "if args.vla_v2:\n"
        "    lift_mesh_path = f\"{LIFT_LINK}/SM_Forklift_OperatorCab_B01_01\"\n",
        "if args.vla_v2 or args.physical_cargo:\n"
        "    lift_mesh_path = f\"{LIFT_LINK}/SM_Forklift_OperatorCab_B01_01\"\n",
    )
    return replace_once(
        source,
        "    if args.vla_v3:\n"
        "        # Convex decomposition of the connected lift mesh creates a false",
        "    if args.vla_v3 or args.physical_cargo:\n"
        "        # Convex decomposition of the connected lift mesh creates a false",
    )


def lidar_recording_transform(source: str, enabled: bool) -> str:
    """Record the vehicle's own 2D lidar, in process, alongside ground truth.

    RECONSTRUCTED, same caveat as physical_cargo_transform.

    Ordering is the whole point and is not negotiable: attach the annotator,
    then play the timeline, then read once before recording starts.  Nine runs
    were spent discovering that any other order returns a frozen buffer -- see
    lidar_recorder.LidarRecorder for the measurements.  The first read is part
    of the contract, which is why its report is logged rather than discarded.

    The full-task path is ``calibrate(); run_task()``.  It never calls
    ``warmup_cameras()`` (that is ``--segment`` / ``--cam-sweep`` only), so a
    rebuild injected there is dead code and ``prime()`` then reads 0 beams
    against the baseline's 3200.  Rebuild and a 16-frame rendered warmup land
    on the full-task branch, after calibrate has already stepped the world.
    """
    if not enabled:
        return source

    # Resolved here rather than inside the episode: the floor is a summary of
    # the run tree, and walking it costs a minute that does not belong in a
    # started run.  Baked into the source so the run records the value it was
    # held to.
    floor_hz = scan_rate_gate.load().floor_hz

    # Attached where the camera annotators are, so the lidar's render product is
    # built in the same Replicator pass and before the timeline starts.
    # Anchoring on the DOF dump instead put it ahead of that setup entirely and
    # primed zero beams, against the baseline runs' 3200.
    source = replace_once(
        source,
        "_warmup_render_products = [rp for _, rp in _streams] + [rp_fol]\n",
        "_warmup_render_products = [rp for _, rp in _streams] + [rp_fol]\n"
        "import sys as _lidar_sys\n"
        f"_lidar_sys.path.insert(0, r\"{HERE}\")\n"
        "from lidar_recorder import LidarRecorder as _LidarRecorder\n"
        "_LIDAR_RECORDER = _LidarRecorder(logger=log)\n"
        "import omni.timeline as _lidar_timeline\n"
        "_lidar_timeline.get_timeline_interface().play()\n"
        "log(\"车载 2D 雷达记录已启用 (annotator 先挂载, 再 play, 与探针同序)\")\n",
    )

    # Render every physics step while recording, not just the steps that save a
    # frame.  The collector skips three renders in four to halve the wall clock
    # (its own note: ~23 min -> ~10 min), which is free for the cameras -- they
    # are read on the frames that are saved -- and is not free for this sensor.
    # The RTX lidar advances per rendered frame rather than per second of
    # simulated time, a fixed six renders to the sweep, so the render cadence is
    # the scan rate divided by six: 60 Hz of rendering delivers the 10 Hz the
    # annotator advertises, and 15 Hz delivers 2.5.  Measured both ways in the
    # same episode -- the pre-task probe renders every step and read 9.92 Hz,
    # then the task read 2.50 from its first window to its last.
    #
    # That quarter rate is the whole regression against the 24/25 batch, which
    # ran at 10.00 Hz: the localizer lands at 165.9 mm instead of 56.9 mm, the
    # nav hand-off at 134 mm instead of 50, and the dock needs four approaches
    # instead of one.  The wall clock is the price of the sensor.
    source = replace_once(
        source,
        "        will_render = (not recording) or "
        "((step_count + 1) % args.save_every == 0)\n",
        "        will_render = True  # lidar sweeps per render frame\n",
    )

    # One scan per recorded frame, keyed to the same frame index the pose is
    # written under, so an offline matcher can line the two up without guessing.
    # The bare frames_fp.write line appears twice -- save_frame and the VLA
    # transition writer -- so the anchor carries enough of save_frame's own
    # record to be unique, while stopping short of the joints block that a
    # later transform rewrites.  Capture sits after world.step() has returned
    # (save_frame is called from step() past that point) and after the extra
    # world.render() flush that save_frame already does for the cameras.
    source = replace_once(
        source,
        '                   "wheel_vel": round(float(jv[I_DRIVE]), 3)},\n'
        "    }\n"
        '    frames_fp.write(json.dumps(rec, ensure_ascii=False) + "\\n")\n',
        '                   "wheel_vel": round(float(jv[I_DRIVE]), 3)},\n'
        "    }\n"
        "    _LIDAR_RECORDER.capture(frame_idx)\n"
        '    frames_fp.write(json.dumps(rec, ensure_ascii=False) + "\\n")\n',
    )

    # Full-task branch only.  calibrate() steps with render=False, so a prime
    # immediately afterwards is an empty buffer; rebuild + 16 rendered frames
    # matches the probe that reads 3200 beams.
    #
    # Priming proves the sensor answers, not that it is turning.  It comes up
    # frozen, at a quarter of nominal, at nominal, or frame-locked to the
    # renderer above it, and which one it is decides the episode: of 84
    # recorded runs the 36 below the measured floor localized to 165.9 mm
    # against 56.9 mm for the 48 above it, and the whole docking regression --
    # a 194 mm hand-off instead of 49 mm, four approaches instead of one --
    # follows from that one number.  Nothing downstream can recover it: the
    # scan matcher's search is local, so a pose biased by the sensor's own lag
    # is where it stays.  So the rate is measured before the task starts, at a
    # cost of a second and a half, and the run refuses to begin without it.
    #
    # Then the truck is put back on its spawn mark.  Rebuilding the render
    # product resyncs the articulation and it creeps -- 2.485 m of it, the same
    # to the millimetre in two runs -- which both moves the start pose off the
    # one every earlier run began from and, because these steps bypass the
    # collector's step() and so tick no estimator, strands the filter at a pose
    # the truck has left.  Restoring the mark is the collector's own idiom for
    # this, lifted from the end of calibrate().
    source = replace_once(
        source,
        "            calibrate()\n"
        "            run_task()\n",
        "            calibrate()\n"
        "            _LIDAR_RECORDER.rebuild()\n"
        "            for _ in range(16):\n"
        "                world.step(render=True)\n"
        "            log(f\"雷达激活首读: {_LIDAR_RECORDER.prime()}\")\n"
        "            _LIDAR_RECORDER.require_live(\n"
        f"                lambda: world.step(render=True), {floor_hz!r}, DT)\n"
        "            robot.set_world_pose(SPAWN_POS, SPAWN_QUAT)\n"
        "            robot.set_joint_velocities(np.zeros(robot.num_dof))\n"
        "            for _ in range(30):\n"
        "                command(0, 0)\n"
        "                world.step(render=True)\n"
        "            log(f\"雷达校验完成, 已回到出生点 {get_pose()[:2]}\")\n"
        "            run_task()\n",
    )

    return replace_once(
        source,
        '    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:\n',
        '    meta["lidar_recording"] = _LIDAR_RECORDER.save(\n'
        '        os.path.join(OUT, "lidar_scans.npz"))\n'
        '    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:\n',
    )


def transformed_source(physical_cargo: bool = False,
                       ros2_sensors: bool = False,
                       record_lidar: bool = False,
                       nonprivileged_nav: bool = False,
                       depth_pose_head: Path | None = None,
                       place_pose_head: Path | None = None,
                       no_truth_gates: bool = False,
                       pallet_damage: str | None = None,
                       skip_align: bool = False,
                       no_align: bool = False,
                       skill_policy: bool = False) -> str:
    actual = sha256_file(SOURCE)
    if actual != EXPECTED_COLLECTOR_SHA256:
        raise RuntimeError(
            f"bound collector SHA256 drift: {actual}; expected "
            f"{EXPECTED_COLLECTOR_SHA256}"
        )
    if not MESH.is_file():
        raise RuntimeError(f"face-derived mesh occupancy is missing: {MESH}")
    source = SOURCE.read_text(encoding="utf-8")
    source = physical_cargo_transform(source, physical_cargo)
    source = ros2_sensor_transform(source, ros2_sensors)
    source = lidar_recording_transform(source, record_lidar)
    # When the lidar is recorded, play() is issued inside that transform right
    # after the annotator attaches, so the ordering matches the probe that
    # reads this sensor correctly (attach, then play).  Only the ROS-only case
    # needs the standalone play here.
    source = timeline_play_transform(source, ros2_sensors and not record_lidar)

    source = replace_once(
        source,
        'RGB_EXT = ".jpg" if args.segment else ".png"',
        'RGB_EXT = ".jpg"  # forced by run_atomic_fulltask.py',
    )
    source = replace_once(
        source,
        "if not args.segment:   # 量产片段砍掉 third 俯瞰流(省磁盘/渲染)\n",
        "if False:   # third stream disabled by run_atomic_fulltask.py\n",
    )
    source = replace_once(
        source,
        '            else ("episodes_vla_v2" if args.vla_v2 else "episodes")\n',
        '            else "episodes_atomic_full"\n',
    )
    source = replace_once(
        source,
        'f"ep_task{args.task_id:02d}_A{args.src_slot}toB{args.dst_slot}_%Y%m%d_%H%M%S")',
        'f"ep_atomic_A{args.src_slot}toB{args.dst_slot}_seed{args.seed}_%Y%m%d_%H%M%S")',
    )

    # Every physics step inside a task callback updates the active atomic skill
    # and performs an online footprint gate for nav_to_pose.
    source = replace_once(
        source,
        "        sim_time += DT\n"
        "        if recording and step_count % args.save_every == 0:\n",
        "        sim_time += DT\n"
        "        _ATOMIC_CHECKPOINT()\n"
        "        if recording and step_count % args.save_every == 0:\n",
    )

    # The binding must run after all legacy controller helpers exist and before
    # run_task is defined/invoked.
    task_start = source.find("\ndef run_task():\n")
    task_end = source.find("\ndef dump_meta(status):\n", task_start)
    if task_start < 0 or task_end < 0:
        raise RuntimeError("collector drift: run_task/dump_meta boundaries missing")
    if source.count("\ndef run_task():\n") != 1:
        raise RuntimeError("collector drift: run_task is not unique")
    source = (
        source[:task_start + 1]
        + INSTALL.format(kit=str(HERE), mesh=str(MESH.resolve()))
        + "\n"
        + ATOMIC_RUN_TASK
        + source[task_end + 1:]
    )

    # After the INSTALL block exists: the pose swap anchors on the executor it
    # creates.
    source = nonprivileged_nav_transform(source, nonprivileged_nav)

    source = replace_once(
        source,
        '        "joints": {"swivel": round(float(jp[I_SWIVEL]), 4),\n'
        '                   "wheel_vel": round(float(jv[I_DRIVE]), 3)},\n'
        '    }\n',
        '        "joints": {"swivel": round(float(jp[I_SWIVEL]), 4),\n'
        '                   "wheel_vel": round(float(jv[I_DRIVE]), 3)},\n'
        '        "atomic_skill": _ATOMIC_EXECUTOR.active_snapshot(),\n'
        '    }\n',
    )

    provenance = {
        "runner": str(Path(__file__).resolve()),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "collector": str(SOURCE.resolve()),
        "collector_sha256": actual,
        "mesh": str(MESH.resolve()),
        "mesh_sha256": sha256_file(MESH),
    }
    source = replace_once(
        source,
        '    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:\n',
        '    meta["atomic_skills"] = _ATOMIC_EXECUTOR.telemetry()\n'
        '    meta["atomic_integration"] = _atomic_integration_metadata(globals())\n'
        f'    meta["atomic_provenance"] = {provenance!r}\n'
        '    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:\n',
    )
    # Last: their report anchors are the telemetry line inserted just above.
    source = depth_dock_transform(source, depth_pose_head)
    source = place_dock_transform(source, place_pose_head)
    source = no_truth_gates_transform(source, no_truth_gates)
    source = pallet_damage_transform(source, pallet_damage)
    source = skip_align_transform(source, skip_align)
    source = no_align_transform(source, no_align)
    source = skill_policy_transform(source, skill_policy)
    audit_atomic_orchestrator(source)
    return source


def audit_atomic_orchestrator(source: str) -> None:
    """Fail if transformed run_task directly calls a low-level controller."""
    tree = ast.parse(source)
    functions = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "run_task"
    ]
    if len(functions) != 1:
        raise RuntimeError(f"atomic AST gate expected one run_task, got {len(functions)}")
    banned = {
        "step", "command", "follow_waypoints", "dock_straight",
        "turn_to_heading", "reverse_straight", "reverse_line", "snap_align",
        "set_lift", "attach_cargo", "detach_cargo", "verify_carry",
    }
    violations = []
    executor_runs = 0
    for node in ast.walk(functions[0]):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            call_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            call_name = node.func.attr
            if call_name == "run":
                executor_runs += 1
        else:
            call_name = "<dynamic>"
        if call_name in banned:
            violations.append((call_name, getattr(node, "lineno", None)))
    if violations:
        raise RuntimeError(f"atomic AST gate rejected run_task calls: {violations}")
    if executor_runs != 1:
        raise RuntimeError(
            f"atomic AST gate expected one executor.run call in the skill loop, "
            f"got {executor_runs}"
        )


def main() -> None:
    if str(COLLECTOR_DIR) not in sys.path:
        sys.path.insert(0, str(COLLECTOR_DIR))
    # Consumed here so the hash-bound collector's own argparse never sees them.
    physical_cargo = "--physical-cargo" in sys.argv
    ros2_sensors = "--ros2-sensors" in sys.argv
    record_lidar = "--record-lidar" in sys.argv
    nonprivileged_nav = "--nonprivileged-nav" in sys.argv
    depth_dock = "--depth-dock" in sys.argv
    place_dock = "--place-dock" in sys.argv
    no_truth_gates = "--no-truth-gates" in sys.argv
    skip_align = "--skip-align" in sys.argv
    no_align = "--no-align" in sys.argv
    skill_policy = "--skill-policy" in sys.argv
    pallet_damage = None
    if "--pallet-damage" in sys.argv:
        index = sys.argv.index("--pallet-damage")
        pallet_damage = sys.argv[index + 1]
        del sys.argv[index:index + 2]
    # The estimator consumes the lidar, so this implies recording it.
    record_lidar = record_lidar or nonprivileged_nav
    sys.argv = [
        arg for arg in sys.argv
        if arg not in ("--physical-cargo", "--ros2-sensors", "--record-lidar",
                       "--nonprivileged-nav", "--depth-dock", "--place-dock",
                       "--no-truth-gates", "--skip-align", "--no-align",
                       "--skill-policy")
    ]
    checkpoint = None
    if depth_dock:
        checkpoint = DEPTH_POSE_HEAD.resolve()
        if not checkpoint.is_file():
            raise RuntimeError(f"depth pose head checkpoint is missing: {checkpoint}")
    place_checkpoint = None
    if place_dock:
        place_checkpoint = PLACE_POSE_HEAD.resolve()
        if not place_checkpoint.is_file():
            raise RuntimeError(
                f"placement pose head checkpoint is missing: {place_checkpoint}")
    source = transformed_source(physical_cargo, ros2_sensors, record_lidar,
                                nonprivileged_nav, checkpoint, place_checkpoint,
                                no_truth_gates, pallet_damage, skip_align,
                                no_align, skill_policy)
    namespace = {
        "__name__": "__main__",
        "__file__": str(SOURCE),
        "__package__": None,
        "__cached__": None,
    }
    exec(compile(source, str(SOURCE), "exec"), namespace, namespace)


if __name__ == "__main__":
    main()

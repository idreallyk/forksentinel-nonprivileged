"""Labels for the placement head: fork tips relative to the destination bay.

The pickup head's target is the pallet in front of the camera.  At the
destination that pallet is the one already on the forks, which is rigidly
attached and therefore carries no information about where to stop -- measured
on runs/nonpriv_full2, its e_long moved 117 mm over 0.90 m of travel and was
not monotonic.  So the placement target is expressed against the destination
slot instead: same three quantities, same fork-tip probe, different origin.

Deliberately parallel to ``depth_geometry_probe.pose_errors`` so the two heads
stay comparable and the same control law applies to both.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np

TARGET_NAMES = ("e_lat_m", "e_yaw_rad", "e_long_m")


def wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def place_pose_errors(privileged: Mapping, reference: Mapping) -> tuple[float, float, float]:
    """(lateral, yaw, longitudinal) of the forks w.r.t. the destination slot.

    ``reference`` is the per-episode ``place_reference`` block: the destination
    centre and the yaw the pallet will have once placed.  Its local x axis is
    the axis separating the fork pockets and its local y axis is the insertion
    axis, exactly as for the pickup pallet, so both heads speak the same frame.
    """
    psi = float(reference["destination_yaw"])
    lateral_axis = np.asarray([math.cos(psi), math.sin(psi)])
    insertion_axis = np.asarray([-math.sin(psi), math.cos(psi)])
    origin = np.asarray(reference["destination_xy"], dtype=np.float64)

    tips = privileged["fork_tips"]
    centre = np.asarray(tips["center_xy"], dtype=np.float64)
    left = np.asarray(tips["left_xy"], dtype=np.float64)
    right = np.asarray(tips["right_xy"], dtype=np.float64)

    delta = centre - origin
    carriage = right - left
    return (
        float(delta @ lateral_axis),
        float(wrap(math.atan2(carriage[1], carriage[0]) - psi)),
        float(delta @ insertion_axis),
    )


def episode_targets(frames: Sequence[Mapping], reference: Mapping) -> np.ndarray:
    targets = np.empty((len(frames), 3), dtype=np.float32)
    for index, frame in enumerate(frames):
        targets[index] = place_pose_errors(frame["privileged_sim"], reference)
    return targets

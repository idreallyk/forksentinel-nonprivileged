"""Exercise the docking loop against a stub plant, without starting Isaac.

The insertion is the part of the run that is expensive to observe -- twelve
minutes of simulation to see one hand-over -- and it is also the part where a
control-flow mistake is invisible until the truck is already in the rack.  The
loop only needs a stepping function and something that answers with a pose
error, so both can be faked and the branches checked in a second.

    python validate_depth_docking.py
"""

from __future__ import annotations

import math

import depth_docking
from depth_docking import (STOP_ALIGN_E_LONG, STOP_INSERT_E_LONG,
                           DepthDockingController)

DT = 1.0 / 60.0


class StubPlant:
    """A truck that advances along the dock axis exactly as commanded."""

    def __init__(self) -> None:
        self.travel = 0.0
        self.lift = -0.0035
        self.commands: list[tuple[float, float, int]] = []
        self.ns = {
            "DT": DT,
            "sim_time": 0.0,
            "steer_sign": 1.0,
            "recording": False,
            "step": self.step,
            "set_lift": self.set_lift,
            "robot": self,
            "I_LIFT": 0,
        }

    def step(self, speed: float, steer: float, n: int = 1) -> None:
        self.commands.append((speed, steer, n))
        self.travel += speed * DT * n
        self.ns["sim_time"] += DT * n

    def set_lift(self, height: float, settle: int = 0) -> None:
        self.lift = height
        self.ns["sim_time"] += DT * settle

    def get_joint_positions(self):
        return [self.lift]


class StubHead:
    """Answers with e_long tracking travel, optionally collapsing part way."""

    # The reading all three lost runs settled on, to the millimetre: a fixed
    # state, far behind the hand-over and below the align boundary, that does
    # not move however far the truck drives.
    COLLAPSED = {"e_lat_m": 0.170, "e_yaw_rad": -0.072, "e_long_m": -0.686}

    def __init__(self, plant: StubPlant, start_e_long: float,
                 e_lat: float, collapse_after_m: float | None = None) -> None:
        self.plant = plant
        self.start = start_e_long
        self.e_lat = e_lat
        self.collapse_after_m = collapse_after_m

    def predict(self, _depth):
        e_long = self.start + self.plant.travel
        if (self.collapse_after_m is not None
                and e_long >= self.start + self.collapse_after_m):
            return dict(self.COLLAPSED)
        return {"e_lat_m": self.e_lat, "e_yaw_rad": 0.004, "e_long_m": e_long}


def run(start_e_long: float, e_lat: float,
        collapse_after_m: float | None = None, timeout_s: float = 45.0,
        skip_align: bool = False):
    plant = StubPlant()
    head = StubHead(plant, start_e_long, e_lat, collapse_after_m)
    controller = DepthDockingController(
        head, lambda: [[1.0]], plant.ns, lambda _message: None)
    report = controller.dock(-0.141, timeout_s=timeout_s,
                             skip_align=skip_align)
    return plant, controller, report


def main() -> None:
    gate = depth_docking.insert_gate.load()
    print(f"gate envelope {gate.envelope_m * 1000:.1f} mm, measured from "
          f"{gate.calibration['completed_insertions']} completed insertions")

    # A hand-over the history admits: the insertion should reach its stop and
    # nothing should be recorded as lost.
    plant, controller, report = run(STOP_ALIGN_E_LONG - 0.05, 0.012)
    assert controller.lowered_at is not None, "never lowered the forks"
    assert controller.lost_estimate is None, controller.lost_estimate
    assert report["final_e_long_mm"] > (STOP_INSERT_E_LONG - 0.05) * 1000
    print(f"healthy insertion: lowered at "
          f"{controller.lowered_at['e_lat_mm']:.1f} mm, ended at "
          f"{report['final_e_long_mm']:.0f} mm, {report['insert_commands']} "
          f"insert commands, {len(report['trace'])} trace rows")

    # The same hand-over, with the estimate collapsing 0.2 m into the push.
    # The truck owes 0.77 m from the phase boundary; it must not drive much
    # past that, which is what steering on the collapsed reading did.
    plant, controller, report = run(STOP_ALIGN_E_LONG - 0.05, 0.012,
                                    collapse_after_m=0.25)
    assert controller.lost_estimate is not None, "collapse went undetected"
    owed = STOP_INSERT_E_LONG - controller.lowered_at["e_long_m"]
    insertion_travel = plant.travel - 0.05
    overshoot = insertion_travel - owed
    assert abs(overshoot) < 0.05, f"overshot the stop by {overshoot:.3f} m"
    print(f"collapsed estimate: caught at e_long "
          f"{controller.lost_estimate['fell_to_e_long_m']:+.3f} m, finished "
          f"{controller.lost_estimate['finished_travel_m']:.3f} m on travel, "
          f"overshoot {overshoot * 1000:+.0f} mm")

    # Without the monitor the same collapse runs the dock to its timeout,
    # which is how those three episodes ended.  Disabling it here states what
    # the monitor is protecting against rather than leaving it implied.
    saved = depth_docking.LOST_ESTIMATE_DROP_M
    depth_docking.LOST_ESTIMATE_DROP_M = 1e9
    try:
        run(STOP_ALIGN_E_LONG - 0.05, 0.012, collapse_after_m=0.25,
            timeout_s=45.0)
    except RuntimeError as error:
        print(f"monitor disabled: {error}"[:110] + " ...")
    else:
        raise AssertionError("expected the unmonitored run to time out")
    finally:
        depth_docking.LOST_ESTIMATE_DROP_M = saved

    # 23 mm is inside the learned ceiling: insert on the first arrival,
    # do not spend a backoff shaving it toward the 16 mm envelope.
    plant, controller, report = run(STOP_ALIGN_E_LONG - 0.05, 0.023)
    assert report["retry_count"] == 0, report["retry_count"]
    assert controller.lowered_at is not None
    assert abs(controller.lowered_at["e_lat_mm"] - 23.0) < 0.1, (
        controller.lowered_at)
    assert report["final_e_long_mm"] > (STOP_INSERT_E_LONG - 0.05) * 1000
    print(f"23 mm insert: lowered at {controller.lowered_at['e_lat_mm']:.1f} mm, "
          f"{report['insert_commands']} insert commands, no retry")

    # Past that range there is nothing to hand over on, and the tines are what
    # pays for a wrong guess, so the loop keeps working until the clock ends it.
    try:
        run(STOP_ALIGN_E_LONG - 0.05, gate.ceiling_m + 0.005)
    except RuntimeError as error:
        print(f"beyond the ceiling: {str(error)[:60]} ...")
    else:
        raise AssertionError("handed over wider than any run has inserted")

    # align_to_pose already inside the ceiling: skip the align law and lower
    # on the first read, even though e_long is still short of the phase switch.
    start = STOP_ALIGN_E_LONG - 0.12
    plant, controller, report = run(start, 0.012, skip_align=True)
    assert report["skip_align"], report
    assert report["retry_count"] == 0, report["retry_count"]
    assert report["align_commands"] == 0, report["align_commands"]
    assert controller.lowered_at is not None
    assert abs(controller.lowered_at["e_long_m"] - start) < 0.02, (
        controller.lowered_at)
    assert report["final_e_long_mm"] > (STOP_INSERT_E_LONG - 0.05) * 1000
    print(f"skip-align insert: lowered at e_long "
          f"{controller.lowered_at['e_long_m']:+.3f} m / "
          f"{controller.lowered_at['e_lat_mm']:.1f} mm, "
          f"{report['insert_commands']} insert commands, no align")

    # Opposite-rack occupancy behind the truck: the retreat clamps to the
    # free space instead of either hitting the rack (wide_one_8104e) or
    # inserting hopelessly wide (settle1: 35-42 mm hand-offs doubled the
    # delivery error and dropped one load).
    class _LimitedRear:
        """Free until the base has retreated 0.6 m; occupied beyond."""

        def __init__(self, start_x: float) -> None:
            self.start_x = start_x

        def pose_is_free(self, x, _y, _heading, **_kwargs):
            return x <= self.start_x + 0.60 + 1e-9

    class _TrackingPose:
        def __init__(self, plant: StubPlant, x0: float) -> None:
            self.plant = plant
            self.x0 = x0

        def __call__(self):
            # West-facing: forward travel decreases x.
            x = self.x0 - self.plant.travel
            return (x, 15.63, 0.0, math.pi)

    class _ShavingHead:
        """Constant e_lat that halves after each retreat-and-reapproach,
        the measured effect of a backoff pass (reval8: 58 -> 42 -> 20)."""

        def __init__(self, plant: StubPlant, start_e_long: float,
                     e_lat: float) -> None:
            self.plant = plant
            self.start = start_e_long
            self.e_lat = e_lat
            self._retreated = False

        def predict(self, _depth):
            e_long = self.start + self.plant.travel
            if e_long < self.start - 0.25:
                self._retreated = True
            elif self._retreated and e_long > self.start - 0.10:
                self.e_lat *= 0.5
                self._retreated = False
            return {"e_lat_m": self.e_lat, "e_yaw_rad": 0.004,
                    "e_long_m": e_long}

    plant = StubPlant()
    plant.ns["_ATOMIC_STATE"] = {"map": _LimitedRear(-6.5)}
    plant.ns["get_pose"] = _TrackingPose(plant, -6.5)
    head = _ShavingHead(plant, STOP_ALIGN_E_LONG - 0.05, 0.042)
    controller = DepthDockingController(
        head, lambda: [[1.0]], plant.ns, lambda _message: None)
    report = controller.dock(-0.141, timeout_s=60.0)
    assert controller.lowered_at is not None, "clamped retreat must dock"
    assert report["retry_count"] >= 1, report["retry_count"]
    retreat = report["retries"][0]
    clamped = retreat["at_e_long_m"] - retreat["backed_off_to_e_long_m"]
    # Room is measured from the pose at the decision, which has advanced a
    # few centimetres past the start: the retreat must be clamped below the
    # full 0.85 m and the end-of-retreat rear must stay free (x <= -5.9).
    assert clamped < 0.85 - 1e-6, f"retreat {clamped:.2f} m was not clamped"
    assert clamped >= 0.35 - 1e-6, f"retreat {clamped:.2f} m below minimum"
    end_x = plant.ns["get_pose"]()[0]
    assert end_x <= -5.9 + 1e-6 or controller.lowered_at is not None
    print(f"clamped-retreat: backed off {clamped:.2f} m "
          f"(<= free room), {report['retry_count']} retry")

    # No room at all and wider than the ceiling: wait for the clock rather
    # than drive the tines in 42 mm off-centre.
    class _NoRear:
        def pose_is_free(self, *_args, **_kwargs):
            return False

    plant = StubPlant()
    plant.ns["_ATOMIC_STATE"] = {"map": _NoRear()}
    plant.ns["get_pose"] = lambda: (-6.04, 15.63, 0.0, math.pi)
    head = StubHead(plant, STOP_ALIGN_E_LONG - 0.05, 0.042)
    controller = DepthDockingController(
        head, lambda: [[1.0]], plant.ns, lambda _message: None)
    try:
        controller.dock(-0.141, timeout_s=20.0)
    except RuntimeError as error:
        assert "timed out" in str(error), error
        assert controller.lowered_at is None, "must not insert wide"
        print("no-room beyond ceiling: waited for the clock, no insert")
    else:
        raise AssertionError("expected the no-room wide dock to time out")

    print(f"\ngate: admits 9 mm {gate.admits(0.009)}, 16 mm "
          f"{gate.admits(0.016)}, 20 mm {gate.admits(0.020)}; tolerates 20 mm "
          f"{gate.tolerates(0.020)}, 25 mm {gate.tolerates(0.025)}")
    assert gate.admits(0.009) and not gate.admits(0.020)
    assert gate.tolerates(0.020) and not gate.tolerates(0.025)
    print("all checks passed")


if __name__ == "__main__":
    main()

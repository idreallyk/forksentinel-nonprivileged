"""Check the two guards that keep a slow lidar from steering the truck.

Both are startup-and-loop behaviour that only shows up as a wide dock hand-off
twelve minutes later, so they are exercised here against a fake annotator whose
turn rate is dialled by hand.

    python validate_lidar_freshness.py
"""

from __future__ import annotations

import math

import numpy as np

import nonprivileged_pose
import scan_rate_gate
from lidar_recorder import LidarRecorder

DT = 1.0 / 60.0
BEAMS = 64


class Clock:
    """Physics steps, so a fake sensor turns on the world's time and not on
    how often a consumer happens to read it."""

    def __init__(self) -> None:
        self.step = 0

    def tick(self) -> None:
        self.step += 1


class FakeAnnotator:
    """Hands back a new scan every ``period`` physics steps, else the same one."""

    def __init__(self, clock: Clock, period: int) -> None:
        self.clock = clock
        self.period = period

    def get_data(self):
        rng = np.random.default_rng(self.clock.step // self.period)
        return {"linearDepthData": rng.random(BEAMS).astype(np.float32) + 1.0,
                "azimuthRange": (-180.0, 179.8875), "depthRange": (0.05, 30.0),
                "numCols": BEAMS, "numRows": 1, "rotationRate": 10.0}


def recorder(period: int, clock: Clock, warmup: int = 4) -> LidarRecorder:
    rec = LidarRecorder(warmup_frames=warmup, eager=False)
    rec._annotator = FakeAnnotator(clock, period)
    rec._ensure_attached = lambda: None
    return rec


def main() -> None:
    # A sensor turning at the nominal rate: physics at 60 Hz, a new scan every
    # sixth step, is the 10 Hz the annotator advertises.
    clock = Clock()
    rec = recorder(6, clock)
    report = rec.measure_rate(clock.tick, frames=150, dt=DT)
    print(f"healthy sensor: {report}")
    assert 9.0 <= report["rate_hz"] <= 11.0, report

    # The quarter-rate stream the bad runs came up with.
    clock = Clock()
    slow = recorder(24, clock)
    report = slow.measure_rate(clock.tick, frames=150, dt=DT)
    print(f"quarter-rate sensor: {report}")
    assert report["rate_hz"] < 4.0, report

    # The floor is measured from the runs, not chosen here, so the check has to
    # agree with what those runs actually delivered: both states the corpus
    # shows have to land on the side of it they were seen on.
    floor = scan_rate_gate.load().floor_hz
    print(f"learned floor: {floor:.2f} Hz")
    assert 4.14 < floor < 9.99, floor

    # require_live must spend a rebuild on it and accept once it recovers.
    clock = Clock()
    healed = recorder(24, clock)
    def heal():
        healed._annotator = FakeAnnotator(clock, 6)
        healed._warmed = 0
    healed.rebuild = heal
    report = healed.require_live(clock.tick, floor, dt=DT)
    print(f"recovered after rebuild: attempt {report['attempt']}, "
          f"{report['rate_hz']} Hz")
    assert report["attempt"] == 2 and report["accepted"]

    # And refuse the episode when it does not.
    clock = Clock()
    stuck = recorder(24, clock)
    stuck.rebuild = lambda: setattr(stuck, '_warmed', 0)
    try:
        stuck.require_live(clock.tick, floor, dt=DT)
    except RuntimeError as error:
        print(f"refused to start: {str(error)[:78]} ...")
    else:
        raise AssertionError("started a run on a quarter-rate sensor")

    # The filter must not fold the same buffer in twice.  Standing still was
    # already guarded; this is the same thing happening while the truck drives.
    class StubFilter:
        def __init__(self):
            self.calls = 0

        def refine(self, estimate, ranges, azimuth, **kwargs):
            self.calls += 1
            return estimate

    def stub_pose(period: int, clock: Clock):
        p = nonprivileged_pose.NonPrivilegedPose.__new__(
            nonprivileged_pose.NonPrivilegedPose)
        p.ns = {"DT": DT}
        p.log = lambda _m: None
        p.lidar = recorder(period, clock, warmup=0)
        p.filter = StubFilter()
        p.azimuth = None
        p.estimate = (0.0, 0.0, 0.0)
        p.enabled = True
        p.updates = 0
        p.refine_every = 6
        p._since_refine = 0
        p.update_min_d = 0.10
        p.update_min_a = 0.05
        p._moved_d = 0.0
        p._moved_a = 0.0
        p.refines_skipped_stationary = 0
        p._last_scan = None
        p.scans_repeated = 0
        # 0.35 m/s of travel per step, straight ahead, with no steering.
        p._motion_increment = lambda: (0.35 * DT, 0.0, DT)
        return p

    # A fix costs both 0.10 m of travel and a scan the truck has not already
    # matched, so the achievable rate is whichever of the two is scarcer.
    steps = 600
    travelled = 0.35 * steps * DT
    by_motion = travelled / 0.10
    for period, label in ((6, "10 Hz"), (24, "2.5 Hz")):
        clock = Clock()
        p = stub_pose(period, clock)
        for _ in range(steps):
            clock.tick()
            p.checkpoint()
        by_sensor = steps / period + 1  # the scan it starts holding counts
        print(f"{label} sensor over {travelled:.1f} m: {p.filter.calls} matches "
              f"against {min(by_motion, by_sensor):.0f} available "
              f"({by_motion:.0f} by travel, {by_sensor:.0f} by sensor), "
              f"{p.scans_repeated} refused as already matched")
        assert p.filter.calls <= by_sensor, "matched more scans than were taken"
        assert p.filter.calls >= min(by_motion, by_sensor) - 2, (
            "a repeated scan cost the truck the motion that had earned a fix")
        if period == 24:
            assert p.scans_repeated > 0, "matched a scan it had already used"

    print("\nall checks passed")


if __name__ == "__main__":
    main()

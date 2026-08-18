"""Record the onboard 2D lidar alongside ground truth, in process.

A particle filter cannot be developed against the existing episodes: their
frames.jsonl carries pose, joints and cargo, but no scan.  This attaches the
FlatScan annotator to the vehicle's own RPLidar and appends one range vector
per recorded frame, so localization can be built and tuned offline against a
trajectory whose true pose is already known.

Reads over the render-product annotator rather than ROS, so nothing has to
cross the WSL boundary and the collector's in-process control is untouched.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

LIDAR_PRIM = "/World/forklift_b_ROS/body/sensors/front_2d_lidar/RPLidar_S2E"
# distance/azimuth come back empty on this build; linearDepthData is the
# LaserScan-shaped output a planar scan matcher wants.
ANNOTATOR = "IsaacComputeRTXLidarFlatScan"


class LidarRecorder:
    """Capture one range vector per call, plus the scan geometry once."""

    # Log a full sensor report at these capture counts.  Eight runs were spent
    # only learning after the fact that the scan was frozen; a time series
    # shows whether it is dead from the first recorded frame or degrades, and
    # whether the sensor pose or azimuth coverage moves with it.
    REPORT_AT = (1, 2, 10, 50, 200)

    def __init__(self, lidar_prim: str = LIDAR_PRIM,
                 warmup_frames: int = 16, eager: bool = True,
                 logger=None) -> None:
        self.logger = logger
        self._captures = 0
        # Attach before the timeline starts, matching the standalone probe that
        # reads this sensor correctly: it builds the render product and
        # attaches, *then* calls play().  Attaching after play (lazily, or via
        # a mid-run rebuild) left the annotator frozen in every attempt.
        self.lidar_prim = lidar_prim
        self.warmup_frames = int(warmup_frames)
        self._render_product = None
        self._annotator = None
        self._warmed = 0
        self.geometry: Optional[dict] = None
        self._ranges: list[np.ndarray] = []
        self._frame_indices: list[int] = []
        self._width: Optional[int] = None
        self.rate_report: Optional[dict] = None
        if eager:
            self._ensure_attached()

    def _ensure_attached(self) -> None:
        if self._annotator is not None:
            return
        import omni.replicator.core as rep

        self._render_product = rep.create.render_product(
            self.lidar_prim, resolution=(1, 1))
        self._annotator = rep.AnnotatorRegistry.get_annotator(ANNOTATOR)
        self._annotator.attach([self._render_product])

    def _record_geometry(self, data: Any, ranges: np.ndarray) -> None:
        azimuth = data.get("azimuthRange")
        depth = data.get("depthRange")
        self.geometry = {
            "annotator": ANNOTATOR,
            "lidar_prim": self.lidar_prim,
            "azimuth_range_rad": (
                [float(v) for v in azimuth] if azimuth is not None else None),
            "depth_range_m": (
                [float(v) for v in depth] if depth is not None else None),
            "horizontal_fov_deg": float(data.get("horizontalFov", 0.0)),
            "horizontal_resolution_deg": float(
                data.get("horizontalResolution", 0.0)),
            "num_cols": int(data.get("numCols", ranges.size)),
            "num_rows": int(data.get("numRows", 1)),
            "rotation_rate_hz": float(data.get("rotationRate", 0.0)),
        }
        self._width = int(ranges.size)

    def latest(self) -> Optional[np.ndarray]:
        """Current scan for a live consumer, or None before it is ready.

        Copies for the same reason capture() does: the annotator hands back a
        view of a buffer Isaac overwrites next frame.
        """
        self._ensure_attached()
        if self._warmed < self.warmup_frames:
            self._warmed += 1
            return None
        data: Any = self._annotator.get_data()
        if not data:
            return None
        ranges = np.array(
            data.get("linearDepthData", ()), dtype=np.float32, copy=True)
        if ranges.size == 0:
            return None
        if self.geometry is None:
            self._record_geometry(data, ranges)
        return ranges

    def prime(self) -> dict:
        """Read once before recording starts; the stream needs it.

        Attaching alone is not enough on this build: eight runs that never
        touched the annotator until recording had begun stored the same
        half-initialised buffer for their whole trajectory (a few hundred
        constant returns off the truck's own body, max range 0.6-1.3 m), while
        the identical sensor read 0.9-30 m in a probe.  The probe's one
        distinguishing act was reading the annotator before it mattered.  So
        the first read is part of the contract, not a diagnostic -- it returns
        the report so callers can log it, but the call itself is the point.
        """
        return self.first_capture_report()

    def rebuild(self) -> None:
        """Rebuild the render product and re-attach, then accept scans.

        The collector already documents this failure for its third camera --
        "初始第3路在录制阶段会停摆, 重建的则正常" -- and fixes it by warming up,
        creating a fresh render product and re-attaching the annotators to it.
        The lidar has exactly the same problem: attached once, it returned a
        frozen buffer for a whole 48 m run (a constant 136-367 short returns
        off the truck's own body, max range 0.6 m, identical every frame),
        while a standalone probe on the same sensor read 0.9-30 m properly.
        Call this from the camera warmup, after the world has been stepping.
        """
        import omni.replicator.core as rep

        if self._annotator is not None:
            self._annotator.detach()
        self._render_product = rep.create.render_product(
            self.lidar_prim, resolution=(1, 1))
        self._annotator = rep.AnnotatorRegistry.get_annotator(ANNOTATOR)
        self._annotator.attach([self._render_product])
        self._warmed = 0

    def first_capture_report(self) -> dict:
        """One-shot diagnostic, so a bad sensor is caught in seconds.

        Eight full runs were spent discovering after the fact that the scan was
        frozen.  Reading the sensor's own world transform alongside the range
        distribution separates the two live hypotheses: the sensor is blind
        because something occludes it (pose would match the working probe, the
        returns would form a ring at the truck's own radius), or because the
        collector's scene edits removed the geometry it traces against.
        """
        self._ensure_attached()
        data: Any = self._annotator.get_data() or {}
        ranges = np.asarray(data.get("linearDepthData", ()), dtype=np.float32)
        report: dict = {"beams": int(ranges.size)}
        if ranges.size:
            valid = ranges[ranges > 0.05]
            report.update({
                "valid": int(valid.size),
                "min_m": round(float(valid.min()), 3) if valid.size else None,
                "max_m": round(float(valid.max()), 3) if valid.size else None,
                "beyond_5m": int((ranges > 5.0).sum()),
            })
            # Where the returns sit in azimuth: a full ring means the sensor is
            # boxed in by its own chassis, a narrow sector means it is aimed
            # into something.
            hit = np.nonzero(ranges > 0.05)[0]
            if hit.size:
                spread = 360.0 * hit.size / float(ranges.size)
                report["hit_azimuth_coverage_deg"] = round(spread, 1)
        try:
            from pxr import UsdGeom
            import omni.usd

            stage = omni.usd.get_context().get_stage()
            prim = stage.GetPrimAtPath(self.lidar_prim)
            matrix = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
            translation = matrix.ExtractTranslation()
            report["lidar_world_xyz"] = [
                round(float(v), 4) for v in translation]
            report["lidar_prim_active"] = bool(prim.IsActive())
        except Exception as exc:  # noqa: BLE001
            report["pose_error"] = repr(exc)
        return report

    def measure_rate(self, step: Any, frames: int = 150,
                     dt: float = 1.0 / 60.0) -> dict:
        """Step the world and count how often the scan actually changes.

        "scan_varies_across_frames" only asks whether the buffer ever moves,
        and it says True for a sensor delivering a quarter of its returns:
        what a consumer needs to know is the rate.  Counted over stepped
        frames rather than trusted from the annotator's own rotationRate,
        which reports the nominal 10 Hz whatever the stream is doing.
        """
        previous = None
        changes = 0
        reads = 0
        for _ in range(int(frames)):
            step()
            ranges = self.latest()
            if ranges is None:
                continue
            reads += 1
            if previous is not None and not np.array_equal(ranges, previous):
                changes += 1
            previous = ranges
        # Timed over the frames that were actually read, not the frames
        # stepped: a rebuild puts the warmup back, and counting its silent
        # frames as elapsed time would report a healthy sensor as slow.
        elapsed = max(reads - 1, 0) * float(dt)
        return {
            "frames": int(frames),
            "reads": reads,
            "scan_changes": changes,
            "rate_hz": round(changes / elapsed, 2) if elapsed > 0 else 0.0,
            "nominal_rate_hz": float((self.geometry or {}).get(
                "rotation_rate_hz", 0.0)),
        }

    def require_live(self, step: Any, floor_hz: float,
                     dt: float = 1.0 / 60.0, attempts: int = 3) -> dict:
        """Refuse to start a run on a sensor that is not turning at its rate.

        The stream comes up frozen, at a quarter of nominal, at nominal, or
        frame-locked to the renderer above it, and which one is decided at
        startup.  Of 84 recorded runs the 36 below the floor localized to
        165.9 mm against 56.9 mm for the 48 above it, and every downstream
        symptom -- the wide dock hand-off, the extra approaches, the timeouts
        -- follows from that.  It costs seconds to measure here and twelve
        minutes to discover afterwards, so it is measured here, and a rebuild
        is spent on it before the episode rather than after.

        The floor comes from ``scan_rate_gate``, which reads it off those runs;
        it is passed in rather than looked up so that the value is fixed before
        the episode starts and recorded with it.

        Measured with the truck parked, which costs nothing: the buffer turns
        over on the sensor's own schedule, not the scene's -- across the runs
        the scan changes just as often while standing still (0.65) as while
        driving (0.67).
        """
        report = {}
        for attempt in range(1, int(attempts) + 1):
            report = self.measure_rate(step, dt=dt)
            report["attempt"] = attempt
            report["floor_hz"] = float(floor_hz)
            if report["rate_hz"] >= floor_hz:
                report["accepted"] = True
                self.rate_report = report
                if self.logger is not None:
                    self.logger(f"雷达刷新率校验通过: {report}")
                return report
            if self.logger is not None:
                self.logger(
                    f"雷达刷新率 {report['rate_hz']:.2f}Hz 低于下限 "
                    f"{floor_hz:.2f}Hz, 重建渲染产品后重测 (第 {attempt} 次)")
            self.rebuild()
        report["accepted"] = False
        self.rate_report = report
        raise RuntimeError(
            f"lidar delivering {report.get('rate_hz')} Hz against a floor of "
            f"{floor_hz:.2f} Hz after {attempts} attempts; the scan-matched "
            f"pose cannot be trusted, so the episode is not worth running")

    def capture(self, frame_index: int) -> bool:
        """Append the current scan.  Returns False if it was not ready."""
        self._ensure_attached()
        if self._warmed < self.warmup_frames:
            self._warmed += 1
            return False
        data: Any = self._annotator.get_data()
        if not data:
            return False
        # Copy, do not view.  np.asarray does not copy data that is already
        # float32, so the stored array would alias a buffer Isaac reuses every
        # frame: nine runs saved 1967 entries that were all the same object,
        # left holding whatever the buffer contained at teardown (a few hundred
        # short returns off the truck's own body).  The giveaway was one run
        # logging valid=2628, max=29.995 m at capture time while its saved file
        # held valid=359, max=0.63 m -- read correct, stored wrong.
        ranges = np.array(
            data.get("linearDepthData", ()), dtype=np.float32, copy=True)
        if ranges.size == 0:
            return False

        if self.geometry is None:
            self._record_geometry(data, ranges)

        # The annotator can resize between frames; a ragged stack would be
        # useless downstream, so pad or clip to the first width seen.
        if self._width is not None and ranges.size != self._width:
            fixed = np.full(self._width, np.nan, dtype=np.float32)
            usable = min(self._width, ranges.size)
            fixed[:usable] = ranges[:usable]
            ranges = fixed

        self._ranges.append(ranges)
        self._frame_indices.append(int(frame_index))
        self._captures += 1
        if self.logger is not None and self._captures in self.REPORT_AT:
            valid = ranges[ranges > 0.05]
            self.logger(
                f"雷达录制诊断 #{self._captures} (frame {frame_index}): "
                f"valid={valid.size} "
                f"min={float(valid.min()):.3f} max={float(valid.max()):.3f} "
                f">5m={int((ranges > 5.0).sum())}"
                if valid.size else
                f"雷达录制诊断 #{self._captures}: 无有效回波"
            )
        return True

    def save(self, path: str) -> dict:
        if not self._ranges:
            return {"scans": 0, "reason": "no scan captured"}
        stack = np.stack(self._ranges).astype(np.float32)
        np.savez_compressed(
            path,
            ranges=stack,
            frame_index=np.asarray(self._frame_indices, dtype=np.int32),
            **{
                key: np.asarray(value)
                for key, value in (self.geometry or {}).items()
                if isinstance(value, (list, tuple, int, float))
            },
        )
        # "finite" is a useless health check here: the no-return sentinel is
        # -1, which is finite.  Report what actually distinguishes a live scan
        # from a stale buffer -- how much of the warehouse is being seen, and
        # whether the scan changes at all between frames.
        valid = stack > 0.05
        long_range = stack > 1.0
        frame_signature = np.nanmean(np.where(valid, stack, np.nan), axis=1)
        varying = bool(
            np.nanstd(frame_signature) > 1e-3) if stack.shape[0] > 1 else False
        return {
            "scans": int(stack.shape[0]),
            "beams": int(stack.shape[1]),
            "no_return_pct": round(100.0 * float((stack == -1).mean()), 2),
            "valid_pct": round(100.0 * float(valid.mean()), 2),
            "beyond_1m_pct": round(100.0 * float(long_range.mean()), 2),
            "max_range_m": round(float(stack.max()), 3),
            "scan_varies_across_frames": varying,
            # What the stream repeats is the number that matters downstream:
            # a scan matched twice moves the estimate to where the truck was.
            "repeated_frames_pct": round(100.0 * float(np.mean([
                np.array_equal(stack[i], stack[i - 1])
                for i in range(1, stack.shape[0])])), 2)
            if stack.shape[0] > 1 else 0.0,
            "startup_rate": self.rate_report,
            "geometry": self.geometry,
        }

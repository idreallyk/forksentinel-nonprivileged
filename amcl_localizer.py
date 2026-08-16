"""AMCL as Nav2 implements it: odometry motion model + likelihood field.

No learning anywhere.  This follows nav2_amcl / Probabilistic Robotics ch.5-6:

* ``sample_motion_model_odometry`` -- decompose the odometry delta into
  rotate/translate/rotate and perturb each with the alpha1..alpha4 noise terms.
* ``likelihood_field_range_finder_model`` -- precompute a Euclidean distance
  transform of the occupancy grid, then score a beam endpoint by its distance
  to the nearest obstacle, mixed with a uniform random-hit term.
* low-variance resampling, triggered only after enough motion, as Nav2 does
  with ``update_min_d`` / ``update_min_a``.

Parameter names and defaults mirror nav2_amcl so they can be compared against a
real Nav2 run later.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import distance_transform_edt


def wrap(angle: np.ndarray | float):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class AmclParams:
    """nav2_amcl parameter names and defaults."""

    # Odometry noise, "omni"/"diff" alphas.
    alpha1: float = 0.2   # rotation noise from rotation
    alpha2: float = 0.2   # rotation noise from translation
    alpha3: float = 0.2   # translation noise from translation
    alpha4: float = 0.2   # translation noise from rotation

    # Likelihood field.
    laser_min_range: float = 0.15
    laser_max_range: float = 25.0
    max_beams: int = 60
    z_hit: float = 0.5
    z_rand: float = 0.5
    sigma_hit: float = 0.2
    laser_likelihood_max_dist: float = 2.0

    # Filter.
    min_particles: int = 500
    max_particles: int = 2000
    update_min_d: float = 0.25
    update_min_a: float = 0.2
    resample_interval: int = 1
    recovery_alpha_slow: float = 0.001
    recovery_alpha_fast: float = 0.1

    # Sensor mount in the base frame, from scan_map_alignment.json.
    lidar_forward: float = -0.9297
    lidar_lateral: float = 0.0
    lidar_yaw_offset: float = math.pi

    seed: int = 0


class LikelihoodField:
    """Distance-to-nearest-obstacle field, as nav2_amcl precomputes."""

    def __init__(self, occupancy: np.ndarray, origin: tuple[float, float],
                 resolution: float, max_dist: float) -> None:
        self.origin_x, self.origin_y = origin
        self.resolution = float(resolution)
        self.rows, self.cols = occupancy.shape
        # EDT measures distance to the nearest zero, so invert: free cells are
        # the background whose distance to an obstacle we want.
        distance = distance_transform_edt(~occupancy.astype(bool))
        self.distance = np.minimum(
            distance * self.resolution, float(max_dist)).astype(np.float32)
        self.max_dist = float(max_dist)

    def lookup(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Distance to the nearest obstacle; out-of-map reads as max_dist."""
        ix = np.floor((x - self.origin_x) / self.resolution).astype(np.int32)
        iy = np.floor((y - self.origin_y) / self.resolution).astype(np.int32)
        inside = (ix >= 0) & (ix < self.cols) & (iy >= 0) & (iy < self.rows)
        out = np.full(x.shape, self.max_dist, dtype=np.float32)
        out[inside] = self.distance[iy[inside], ix[inside]]
        return out


@dataclass
class Amcl:
    field_map: LikelihoodField
    params: AmclParams = field(default_factory=AmclParams)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.params.seed)
        self.particles = np.zeros((self.params.max_particles, 3))
        self.weights = np.zeros(self.params.max_particles)
        self._last_odom: tuple[float, float, float] | None = None
        self._since_resample = 0
        self._pending_d = 0.0
        self._pending_a = 0.0
        # Mean per-beam likelihood below which the track is treated as lost.
        # Healthy matches sit near 0.75; a lost one drops well under half that.
        self.recovery_score_threshold = 0.55
        self.last_match_score = 0.0
        self._w_slow = 0.0
        self._w_fast = 0.0

    def initialise(self, pose: tuple[float, float, float],
                   spread_xy: float = 0.20, spread_yaw: float = 0.05) -> None:
        """Seed around the given pose -- tracking, not global localisation.

        The robot is told its start pose, so the filter never has to solve the
        global problem.  That matters here: the racks repeat, so the along-aisle
        direction is periodically aliased and a global solve could lock onto the
        wrong bay.
        """
        count = self.params.max_particles
        self.particles = np.column_stack([
            pose[0] + self._rng.normal(0.0, spread_xy, count),
            pose[1] + self._rng.normal(0.0, spread_xy, count),
            wrap(pose[2] + self._rng.normal(0.0, spread_yaw, count)),
        ])
        self.weights = np.full(count, 1.0 / count)
        self._last_odom = None

    def _sample_motion_model_odometry(
            self, odom: tuple[float, float, float]) -> float:
        """Probabilistic Robotics table 5.6, the model nav2_amcl uses."""
        if self._last_odom is None:
            self._last_odom = odom
            return 0.0
        x0, y0, t0 = self._last_odom
        x1, y1, t1 = odom
        dx, dy = x1 - x0, y1 - y0
        translation = math.hypot(dx, dy)
        # Guard the first rotation when barely moving, or heading noise blows up.
        rot1 = wrap(math.atan2(dy, dx) - t0) if translation > 0.01 else 0.0
        rot2 = wrap(wrap(t1 - t0) - rot1)
        self._last_odom = odom

        p = self.params
        count = len(self.particles)
        sd_rot1 = p.alpha1 * abs(rot1) + p.alpha2 * translation
        sd_trans = p.alpha3 * translation + p.alpha4 * (abs(rot1) + abs(rot2))
        sd_rot2 = p.alpha1 * abs(rot2) + p.alpha2 * translation

        r1 = rot1 - self._rng.normal(0.0, max(sd_rot1, 1e-6), count)
        tr = translation - self._rng.normal(0.0, max(sd_trans, 1e-6), count)
        r2 = rot2 - self._rng.normal(0.0, max(sd_rot2, 1e-6), count)

        heading = self.particles[:, 2] + r1
        self.particles[:, 0] += tr * np.cos(heading)
        self.particles[:, 1] += tr * np.sin(heading)
        self.particles[:, 2] = wrap(self.particles[:, 2] + r1 + r2)
        return translation

    def _likelihood_field_model(self, ranges: np.ndarray,
                                azimuth: np.ndarray) -> np.ndarray:
        p = self.params
        usable = (ranges > p.laser_min_range) & (ranges < p.laser_max_range)
        indices = np.flatnonzero(usable)
        if indices.size == 0:
            return np.ones(len(self.particles))
        if indices.size > p.max_beams:
            step = indices.size / p.max_beams
            indices = indices[(np.arange(p.max_beams) * step).astype(np.int32)]

        beam_r = ranges[indices].astype(np.float64)
        beam_a = azimuth[indices].astype(np.float64)

        heading = self.particles[:, 2]
        sensor_yaw = heading + p.lidar_yaw_offset
        sensor_x = (self.particles[:, 0]
                    + p.lidar_forward * np.cos(heading)
                    - p.lidar_lateral * np.sin(heading))
        sensor_y = (self.particles[:, 1]
                    + p.lidar_forward * np.sin(heading)
                    + p.lidar_lateral * np.cos(heading))

        angle = sensor_yaw[:, None] + beam_a[None, :]
        end_x = sensor_x[:, None] + beam_r[None, :] * np.cos(angle)
        end_y = sensor_y[:, None] + beam_r[None, :] * np.sin(angle)

        distance = self.field_map.lookup(end_x.ravel(), end_y.ravel())
        distance = distance.reshape(end_x.shape)
        gaussian = np.exp(-(distance ** 2) / (2.0 * p.sigma_hit ** 2))
        per_beam = p.z_hit * gaussian + p.z_rand / p.laser_max_range
        # nav2_amcl sums cubed per-beam likelihoods rather than multiplying, so
        # one bad beam cannot zero out an otherwise good hypothesis.
        return np.sum(per_beam ** 3, axis=1)

    def _low_variance_resample(self) -> None:
        count = len(self.particles)
        positions = (self._rng.random() + np.arange(count)) / count
        cumulative = np.cumsum(self.weights)
        cumulative[-1] = 1.0
        picks = np.searchsorted(cumulative, positions)
        self.particles = self.particles[picks]
        self.weights = np.full(count, 1.0 / count)

    def update(self, odom: tuple[float, float, float], ranges: np.ndarray,
               azimuth: np.ndarray) -> tuple[float, float, float]:
        heading_before = None
        if self._last_odom is not None:
            heading_before = self._last_odom[2]
        moved = self._sample_motion_model_odometry(odom)
        if heading_before is not None:
            self._pending_a += abs(wrap(odom[2] - heading_before))
        self._pending_d += moved

        # nav2_amcl gates the measurement update on update_min_d/update_min_a.
        # Without it the filter reweights and resamples on every frame -- here
        # ~1 cm of motion apart -- and the cloud collapses within a few dozen
        # updates, after which odometry drift carries a degenerate particle set
        # away with no diversity left to recover.  Measured: 10.1 m mean error
        # and 93 deg mean heading error, worse than dead reckoning alone.
        ready = (self._pending_d >= self.params.update_min_d
                 or self._pending_a >= self.params.update_min_a)
        if moved > 0.0 and ready:
            self._pending_d = 0.0
            self._pending_a = 0.0
            likelihood = self._likelihood_field_model(ranges, azimuth)
            self.weights *= likelihood
            total = self.weights.sum()
            if total <= 0.0 or not np.isfinite(total):
                self.weights = np.full(len(self.weights), 1.0 / len(self.weights))
            else:
                self.weights /= total
                mean_weight = total / len(self.weights)
                self._w_slow += self.params.recovery_alpha_slow * (
                    mean_weight - self._w_slow)
                self._w_fast += self.params.recovery_alpha_fast * (
                    mean_weight - self._w_fast)
            self._since_resample += 1
            if self._since_resample >= self.params.resample_interval:
                self._low_variance_resample()
                self._since_resample = 0
        return self.estimate()

    def refine(self, pose: tuple[float, float, float], ranges: np.ndarray,
               azimuth: np.ndarray, spans=((0.30, 0.04), (0.08, 0.01)),
               yaw_spans=(0.12, 0.03)) -> tuple[float, float, float]:
        """Correlative scan match against the map, slam_toolbox style.

        AMCL leans on odometry being locally trustworthy.  This vehicle's drive
        wheel slips -- the encoder reports motion the base never made (M1: up to
        0.169 m of phantom travel in a single frame) -- so inflating the motion
        noise only spreads the cloud without adding information.  Matching the
        scan to the map directly sidesteps the encoder entirely.

        Coarse-to-fine exhaustive search, the same structure slam_toolbox uses
        before its Ceres refinement.
        """
        best, best_score = self._search(pose, ranges, azimuth, spans, yaw_spans)

        # Recovery.  A single transient loss during the long transport leg was
        # enough to put the tracker 1.79 m out, and because the coarse window is
        # only +/-0.30 m it could never climb back -- every later pose carried
        # the offset, which is why the far end of the trajectory showed a steady
        # 0.34 m bias rather than noise.  The far side is not intrinsically
        # harder to match (its score at truth is actually higher), so a low
        # score means the track is lost, not that the place is difficult.
        beams = int(((ranges > self.params.laser_min_range)
                     & (ranges < self.params.laser_max_range)).sum())
        expected = min(beams, self.params.max_beams)
        if expected and best_score / expected < self.recovery_score_threshold:
            wide, wide_score = self._search(
                pose, ranges, azimuth,
                spans=((1.20, 0.15), (0.30, 0.04), (0.08, 0.01)),
                yaw_spans=(0.35, 0.12, 0.03))
            if wide_score > best_score:
                best, best_score = wide, wide_score
        self.last_match_score = best_score / expected if expected else 0.0
        return best

    def _search(self, pose, ranges, azimuth, spans, yaw_spans):
        best = pose
        best_score = self._score_pose(best, ranges, azimuth)
        for (span, step), yaw_span in zip(spans, yaw_spans):
            offsets = np.arange(-span, span + 1e-9, step)
            yaw_offsets = np.arange(-yaw_span, yaw_span + 1e-9, yaw_span / 4.0)
            for dyaw in yaw_offsets:
                for dx in offsets:
                    for dy in offsets:
                        candidate = (best[0] + dx, best[1] + dy,
                                     wrap(best[2] + dyaw))
                        score = self._score_pose(candidate, ranges, azimuth)
                        if score > best_score:
                            best_score, best = score, candidate
        return best, best_score

    def _score_pose(self, pose: tuple[float, float, float],
                    ranges: np.ndarray, azimuth: np.ndarray) -> float:
        p = self.params
        usable = (ranges > p.laser_min_range) & (ranges < p.laser_max_range)
        indices = np.flatnonzero(usable)
        if indices.size == 0:
            return 0.0
        if indices.size > p.max_beams:
            step = indices.size / p.max_beams
            indices = indices[(np.arange(p.max_beams) * step).astype(np.int32)]
        distance_beam = ranges[indices].astype(np.float64)
        x, y, heading = pose
        sensor_yaw = heading + p.lidar_yaw_offset
        sensor_x = (x + p.lidar_forward * math.cos(heading)
                    - p.lidar_lateral * math.sin(heading))
        sensor_y = (y + p.lidar_forward * math.sin(heading)
                    + p.lidar_lateral * math.cos(heading))
        angle = sensor_yaw + azimuth[indices]
        end_x = sensor_x + distance_beam * np.cos(angle)
        end_y = sensor_y + distance_beam * np.sin(angle)
        field = self.field_map.lookup(end_x, end_y)
        return float(np.sum(np.exp(-(field ** 2) / (2.0 * p.sigma_hit ** 2))))

    def estimate(self) -> tuple[float, float, float]:
        weights = self.weights
        x = float(np.average(self.particles[:, 0], weights=weights))
        y = float(np.average(self.particles[:, 1], weights=weights))
        # Circular mean, so headings near +/-pi do not average to zero.
        sin = float(np.average(np.sin(self.particles[:, 2]), weights=weights))
        cos = float(np.average(np.cos(self.particles[:, 2]), weights=weights))
        return x, y, math.atan2(sin, cos)

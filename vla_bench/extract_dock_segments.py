r"""Extract dock_linear segments from recorded runs into a neutral VLA dataset package.

Reads every successful atomic full-task episode under ``runs/``, slices the two
``dock_linear`` phases (pickup insert 004, place insert 013) using the per-frame
``atomic_skill.active_skill_id`` labels, applies quality filters, and writes a
self-contained package that the RLDS (OpenVLA-OFT) and LeRobot (openpi/pi05)
converters consume on the training machine.

Key data decisions (shared by both models -- this is the fairness contract):

* Frames pair ``obs[i] -> action[i+1]``.  The collector records ``action`` as
  the command that *produced* the frame, so the behavior-cloning label for an
  observation is the action of the *next* frame.  The final frame of a segment
  is dropped (it has no successor).
* State is the non-privileged proprio triple ``[lift_height, swivel, wheel_vel]``.
* Actions stay in raw units ``[v m/s, steer rad, lift_target m]``; each training
  pipeline applies its own q01/q99 normalization computed from the same train split.
* Split is by episode *seed* (near-duplicate seed-8104 one-offs land on one side
  of the split together), never by frame.
* Rear-box occupancy is checked per frame (gold-standard geometry: front=0,
  rear=0.90, half_width=0.65, clearance=0).  Two tiers: the strict 0.90 m box
  count is recorded as metadata (it flags a handful of borderline frames at the
  apex of clamped retry backoffs, where the dt1-era stack deliberately backs to
  the exact costmap limit and the conservative half-cell guard trips), while
  segments are *excluded* only on a hard violation of a 5 cm shrunk box
  (rear=0.85), which catches real intrusions (e.g. wide_one_8104e backed 10 cm
  into the opposite pallet) without discarding the clamped-recovery demos.

Usage (normal anaconda python, from the repo root)::

    python vla_bench\extract_dock_segments.py --pack

Outputs ``vla_bench/data/forklift_dock_v1/`` (manifest.json, stats.json,
segments/*.jsonl) and, with ``--pack``, ``vla_bench/data/forklift_dock_v1.tar.gz``
with all referenced ego images downscaled to 256x256 JPEG q90.
"""

from __future__ import annotations

import argparse
import collections
import io
import json
import math
import os
import sys
import tarfile
import time

import numpy as np

PICKUP_INSTRUCTION = "Drive forward and insert the fork tines into the pallet pockets."
PLACE_INSTRUCTION = "Drive forward and place the pallet into the rack slot."

PACKAGE_NAME = "forklift_dock_v1"
PACKED_RES = (256, 256)          # (width, height) stored in the package
JPEG_QUALITY = 90
EXCLUDE_NAME_TOKENS = ("damage", "anomaly")
# Held out entirely: the unseen-slot episode must stay pristine for evaluation.
DEFAULT_EXCLUDE_RUNS = ("unseen_A7B7_s2026",)

REAR_BOX = {"front": 0.0, "rear": 0.90, "half_width": 0.65, "clearance": 0.0}
# Hard-violation box: 5 cm rear tolerance for the costmap's conservative
# half-cell guard; the dt1-era reverse clamp legitimately parks the rear at the
# exact map limit, which the strict box flags by a few millimetres.
REAR_BOX_HARD = {"front": 0.0, "rear": 0.85, "half_width": 0.65, "clearance": 0.0}


def wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class OccupancyMap:
    """Minimal raw-occupancy pose check, mirroring costmap.CostMap.pose_is_free.

    Re-implemented locally so the extractor has no scipy dependency (the full
    CostMap builds an inflation layer we do not need here).
    """

    def __init__(self, mesh_path: str) -> None:
        payload = np.load(mesh_path, allow_pickle=False)
        self.occupancy = np.asarray(payload["occupancy"], dtype=bool)
        origin = np.asarray(payload["origin"], dtype=float).reshape(-1)
        self.origin = (float(origin[0]), float(origin[1]))
        self.resolution = float(np.asarray(payload["resolution"]).reshape(()))

    def world_to_cell(self, x: float, y: float) -> tuple[int, int]:
        return (int((y - self.origin[1]) / self.resolution),
                int((x - self.origin[0]) / self.resolution))

    def pose_is_free(self, x: float, y: float, heading: float, *,
                     front: float, rear: float, half_width: float,
                     clearance: float) -> bool:
        cell_guard = self.resolution * math.sqrt(2.0) * 0.5
        forward_limit = front + clearance + cell_guard
        rear_limit = rear + clearance + cell_guard
        lateral_limit = half_width + clearance + cell_guard
        cos_h, sin_h = math.cos(heading), math.sin(heading)
        corners = []
        for longitudinal in (-rear_limit, forward_limit):
            for lateral in (-lateral_limit, lateral_limit):
                corners.append((x + longitudinal * cos_h - lateral * sin_h,
                                y + longitudinal * sin_h + lateral * cos_h))
        min_x = min(p[0] for p in corners)
        max_x = max(p[0] for p in corners)
        min_y = min(p[1] for p in corners)
        max_y = max(p[1] for p in corners)
        r0, c0 = self.world_to_cell(min_x, min_y)
        r1, c1 = self.world_to_cell(max_x, max_y)
        rows, cols = self.occupancy.shape
        if r0 < 0 or c0 < 0 or r1 >= rows or c1 >= cols:
            return False
        occ_r, occ_c = np.nonzero(self.occupancy[r0:r1 + 1, c0:c1 + 1])
        if occ_r.size == 0:
            return True
        world_x = self.origin[0] + (occ_c.astype(float) + c0 + 0.5) * self.resolution
        world_y = self.origin[1] + (occ_r.astype(float) + r0 + 0.5) * self.resolution
        dx, dy = world_x - x, world_y - y
        longitudinal = dx * cos_h + dy * sin_h
        lateral = -dx * sin_h + dy * cos_h
        collision = ((longitudinal >= -rear_limit)
                     & (longitudinal <= forward_limit)
                     & (np.abs(lateral) <= lateral_limit))
        return not bool(np.any(collision))


def load_meta(run_dir: str):
    path = os.path.join(run_dir, "meta.json")
    if not os.path.exists(path):
        return None
    try:
        with io.open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def dock_trace_entries(meta: dict) -> dict:
    """Map skill_id -> trace entry for the two dock_linear skills."""
    out = {}
    trace = (meta.get("atomic_skills") or {}).get("trace") or []
    for entry in trace:
        if entry.get("name") == "dock_linear":
            out[str(entry.get("skill_id"))] = entry
    return out


def entry_geometry(frame: dict, spec_params: dict) -> dict:
    """Approach-frame entry pose of a segment's first frame.

    lateral is the world +y offset from the dock line (same convention as the
    collector's seeded jy perturbation); remaining is distance to the stop
    plane along the approach direction; heading_err is relative to the
    approach direction.
    """
    x, y, yaw = (float(v) for v in frame["base_xy_yaw"])
    heading = wrap(yaw + math.pi)
    direction = float(spec_params["direction"])
    line = float(spec_params["line"])
    stop = float(spec_params["stop"])
    if abs(wrap(direction - math.pi)) < 1e-6:      # westbound pickup at rack A
        remaining = x - stop
    else:                                          # eastbound place at rack B
        remaining = stop - x
    return {
        "remaining_m": round(remaining, 4),
        "lateral_m": round(y - line, 4),
        "heading_err_rad": round(wrap(heading - direction), 5),
    }


def extract_run(run: str, runs_dir: str, occupancy: OccupancyMap):
    """Return (segments, skip_reason). segments = list of dicts."""
    run_dir = os.path.join(runs_dir, run)
    meta = load_meta(run_dir)
    if meta is None:
        return [], "no meta"
    if meta.get("status") != "success":
        return [], "not success"
    if "pallet_damage" in meta:
        return [], "pallet damage episode"
    if not os.path.exists(os.path.join(run_dir, "frames.jsonl")):
        return [], "no frames.jsonl"
    if not os.path.isdir(os.path.join(run_dir, "ego", "rgb")):
        return [], "no ego rgb"
    docks = dock_trace_entries(meta)
    if not docks:
        return [], "no dock_linear trace"

    by_skill = collections.defaultdict(list)
    with io.open(os.path.join(run_dir, "frames.jsonl"), encoding="utf-8") as f:
        for line in f:
            if "dock_linear" not in line:
                continue
            rec = json.loads(line)
            skill_id = (rec.get("atomic_skill") or {}).get("active_skill_id")
            if skill_id in ("004:dock_linear", "013:dock_linear"):
                by_skill[skill_id].append(rec)

    segments = []
    for skill_id, frames in sorted(by_skill.items()):
        entry = docks.get(skill_id)
        if entry is None or entry.get("status") != "success":
            continue
        frames.sort(key=lambda r: r["idx"])
        if len(frames) < 12:   # < 0.8 s of motion: degenerate slice
            continue
        seg_type = "pickup" if skill_id.startswith("004") else "place"
        params = (entry.get("spec") or {}).get("params") or {}

        violations_strict = 0
        violations_hard = 0
        for rec in frames:
            x, y, yaw = (float(v) for v in rec["base_xy_yaw"])
            heading = wrap(yaw + math.pi)
            if not occupancy.pose_is_free(x, y, heading, **REAR_BOX):
                violations_strict += 1
                if not occupancy.pose_is_free(x, y, heading, **REAR_BOX_HARD):
                    violations_hard += 1

        missing_image = False
        for rec in frames:
            img = os.path.join(run_dir, "ego", "rgb", f"{rec['idx']:06d}.jpg")
            if not os.path.exists(img):
                missing_image = True
                break
        if missing_image:
            continue

        # obs[i] pairs with action[i+1]; the last frame is dropped.
        packed_frames = []
        for cur, nxt in zip(frames[:-1], frames[1:]):
            joints = cur.get("joints") or {}
            packed_frames.append({
                "image": f"images/{run}/{cur['idx']:06d}.jpg",
                "source_image": os.path.join(run_dir, "ego", "rgb", f"{cur['idx']:06d}.jpg"),
                "state": [float(cur["lift_height"]),
                          float(joints.get("swivel", 0.0)),
                          float(joints.get("wheel_vel", 0.0))],
                "action": [float(a) for a in nxt["action"]],
            })

        segments.append({
            "segment_id": f"{run}__{seg_type}",
            "run": run,
            "seed": meta.get("seed"),
            "type": seg_type,
            "skill_id": skill_id,
            "instruction": PICKUP_INSTRUCTION if seg_type == "pickup" else PLACE_INSTRUCTION,
            "num_frames": len(packed_frames),
            "duration_s": round(float(entry.get("duration_s") or 0.0), 2),
            "entry": entry_geometry(frames[0], params) if params else None,
            "dock_spec": {k: params.get(k) for k in ("line", "axis", "direction", "stop", "speed")},
            "rear_borderline_frames": violations_strict,
            "rear_hard_violation_frames": violations_hard,
            "frames": packed_frames,
        })
    return segments, None


def percentile_stats(values):
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": round(float(arr.mean()), 5),
        "std": round(float(arr.std()), 5),
        "min": round(float(arr.min()), 5),
        "p05": round(float(np.percentile(arr, 5)), 5),
        "p50": round(float(np.percentile(arr, 50)), 5),
        "p95": round(float(np.percentile(arr, 95)), 5),
        "max": round(float(arr.max()), 5),
    }


def build_stats(segments):
    stats = {"segments": {}, "actions": {}, "entry": {}}
    for seg_type in ("pickup", "place"):
        segs = [s for s in segments if s["type"] == seg_type]
        stats["segments"][seg_type] = {
            "count": len(segs),
            "frames": int(sum(s["num_frames"] for s in segs)),
            "duration_s": percentile_stats([s["duration_s"] for s in segs]),
        }
        entries = [s["entry"] for s in segs if s.get("entry")]
        stats["entry"][seg_type] = {
            "remaining_m": percentile_stats([e["remaining_m"] for e in entries]),
            "lateral_m": percentile_stats([e["lateral_m"] for e in entries]),
            "heading_err_rad": percentile_stats([e["heading_err_rad"] for e in entries]),
        }
        actions = np.asarray(
            [f["action"] for s in segs for f in s["frames"]], dtype=np.float64)
        if actions.size:
            stats["actions"][seg_type] = {
                dim: {
                    "min": round(float(actions[:, i].min()), 4),
                    "q01": round(float(np.percentile(actions[:, i], 1)), 4),
                    "q99": round(float(np.percentile(actions[:, i], 99)), 4),
                    "max": round(float(actions[:, i].max()), 4),
                }
                for i, dim in enumerate(("v", "steer", "lift"))
            }
    return stats


def split_by_seed(segments, val_frac: float, rng_seed: int = 0):
    seeds = sorted({s["seed"] for s in segments})
    rng = np.random.RandomState(rng_seed)
    rng.shuffle(seeds)
    n_val = max(1, int(round(len(seeds) * val_frac)))
    val_seeds = set(seeds[:n_val])
    train, val = [], []
    for seg in segments:
        (val if seg["seed"] in val_seeds else train).append(seg["segment_id"])
    return sorted(train), sorted(val), sorted(int(s) for s in val_seeds if s is not None)


def pack(out_dir: str, segments, tar_path: str) -> None:
    from PIL import Image

    t0 = time.time()
    seen = {}
    with tarfile.open(tar_path, "w:gz", compresslevel=4) as tar:
        for name in ("manifest.json", "stats.json"):
            tar.add(os.path.join(out_dir, name), arcname=f"{PACKAGE_NAME}/{name}")
        seg_dir = os.path.join(out_dir, "segments")
        for fn in sorted(os.listdir(seg_dir)):
            tar.add(os.path.join(seg_dir, fn), arcname=f"{PACKAGE_NAME}/segments/{fn}")
        n_img = 0
        for seg in segments:
            for frame in seg["frames"]:
                arc = f"{PACKAGE_NAME}/{frame['image']}"
                if arc in seen:
                    continue
                seen[arc] = True
                with Image.open(frame["source_image"]) as im:
                    im = im.convert("RGB").resize(PACKED_RES, Image.LANCZOS)
                    buf = io.BytesIO()
                    im.save(buf, format="JPEG", quality=JPEG_QUALITY)
                data = buf.getvalue()
                info = tarfile.TarInfo(arc)
                info.size = len(data)
                info.mtime = int(t0)
                tar.addfile(info, io.BytesIO(data))
                n_img += 1
                if n_img % 5000 == 0:
                    print(f"  packed {n_img} images ({time.time() - t0:.0f}s)")
    size_mb = os.path.getsize(tar_path) / 1e6
    print(f"pack complete: {tar_path} ({size_mb:.0f} MB, {n_img} images, "
          f"{time.time() - t0:.0f}s)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--out", default=os.path.join("vla_bench", "data", PACKAGE_NAME))
    parser.add_argument("--mesh", default="mesh_occupancy.npz")
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--exclude", nargs="*", default=list(DEFAULT_EXCLUDE_RUNS))
    parser.add_argument("--pack", action="store_true",
                        help="also write <out>.tar.gz with 256x256 images")
    args = parser.parse_args()

    occupancy = OccupancyMap(args.mesh)
    runs = sorted(d for d in os.listdir(args.runs_dir)
                  if os.path.isdir(os.path.join(args.runs_dir, d)))

    all_segments = []
    skips = collections.Counter()
    dropped_violation = []
    for run in runs:
        lowered = run.lower()
        if run in args.exclude or any(t in lowered for t in EXCLUDE_NAME_TOKENS):
            skips["excluded by name"] += 1
            continue
        segments, reason = extract_run(run, args.runs_dir, occupancy)
        if reason:
            skips[reason] += 1
            continue
        for seg in segments:
            if seg["rear_hard_violation_frames"] > 0:
                dropped_violation.append(
                    (seg["segment_id"], seg["rear_hard_violation_frames"]))
                continue
            all_segments.append(seg)

    if not all_segments:
        print("no segments extracted; aborting", file=sys.stderr)
        sys.exit(1)

    train_ids, val_ids, val_seeds = split_by_seed(all_segments, args.val_frac)
    stats = build_stats(all_segments)

    os.makedirs(os.path.join(args.out, "segments"), exist_ok=True)
    for seg in all_segments:
        path = os.path.join(args.out, "segments", f"{seg['segment_id']}.jsonl")
        with io.open(path, "w", encoding="utf-8") as f:
            for frame in seg["frames"]:
                f.write(json.dumps({k: frame[k] for k in ("image", "state", "action")}) + "\n")

    manifest = {
        "package": PACKAGE_NAME,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "fps": 15,
        "image": {"key": "image", "resolution_wh": list(PACKED_RES),
                  "source_resolution_wh": [848, 480],
                  "resize": "squash LANCZOS, JPEG q90",
                  "camera": "ego (fork-mounted first-person RGB)"},
        "state": {"dim": 3, "names": ["lift_height_m", "swivel_rad", "wheel_vel_rad_s"]},
        "action": {"dim": 3, "names": ["v_m_s", "steer_rad", "lift_target_m"],
                   "semantics": "absolute commands fed to collector step(v, steer, lift)",
                   "label_alignment": "obs[i] -> action[i+1] (shift applied here)"},
        "instructions": {"pickup": PICKUP_INSTRUCTION, "place": PLACE_INSTRUCTION},
        "splits": {"train": train_ids, "val": val_ids, "val_seeds": val_seeds},
        "segments": {
            seg["segment_id"]: {k: seg[k] for k in
                                ("run", "seed", "type", "skill_id", "instruction",
                                 "num_frames", "duration_s", "entry", "dock_spec",
                                 "rear_borderline_frames",
                                 "rear_hard_violation_frames")}
            for seg in all_segments
        },
    }
    with io.open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    with io.open(os.path.join(args.out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)

    n_pickup = sum(1 for s in all_segments if s["type"] == "pickup")
    n_place = len(all_segments) - n_pickup
    n_frames = sum(s["num_frames"] for s in all_segments)
    print(f"runs scanned: {len(runs)}; skipped: {dict(skips)}")
    print(f"segments kept: {len(all_segments)} (pickup {n_pickup}, place {n_place}), "
          f"frames {n_frames}")
    n_borderline = sum(1 for s in all_segments if s["rear_borderline_frames"] > 0)
    print(f"dropped for HARD rear-box violations (rear=0.85): {len(dropped_violation)} "
          f"{dropped_violation[:8]}{'...' if len(dropped_violation) > 8 else ''}")
    print(f"kept with borderline strict-box frames (rear=0.90): {n_borderline}")
    print(f"split: train {len(train_ids)} / val {len(val_ids)} segments "
          f"(val seeds {val_seeds})")
    print(f"wrote {args.out}")

    if args.pack:
        pack(args.out, all_segments, args.out + ".tar.gz")


if __name__ == "__main__":
    main()

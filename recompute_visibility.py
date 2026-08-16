"""Recompute per-frame anomaly visibility from the recorded camera intrinsics.

The injector's live flag used a hand-guessed 87 deg horizontal cone and no
vertical test at all. Rendered frames disagreed with it: pedestrians and rack
damage were flagged "in FOV" while being absent from the ego image. The meta
carries the real projection matrix, so visibility can be recomputed exactly.

For the ego camera the projection diagonal gives

    HFOV = 2*atan(1/P00) = 73.6 deg      VFOV = 2*atan(1/P11) = 45.8 deg

and the vertical term is what actually excludes a 1.9 m person at 2-3 m from a
camera mounted low on the fork carriage.

The camera rides the lift link, so its world pose is reconstructed per frame
from the recorded base pose and fork height, calibrated against the one view
transform the collector stores (`cameraViewTransform_last`, the final frame).

Limitation stated up front: this is a frustum test, not an occlusion test. A
target inside the frustum but hidden behind the pallet still counts as visible.
It is an upper bound on what the ego camera could see.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def camera_from_view(view_flat) -> tuple[np.ndarray, np.ndarray]:
    """USD row-vector view matrix -> (rotation world->cam, camera world pos)."""
    view = np.asarray(view_flat, dtype=float).reshape(4, 4)
    rotation = view[:3, :3]
    translation = view[3, :3]
    position = -translation @ rotation.T
    return rotation, position


def fov_from_projection(projection_flat) -> tuple[float, float]:
    projection = np.asarray(projection_flat, dtype=float).reshape(4, 4)
    p00, p11 = float(projection[0, 0]), float(projection[1, 1])
    return (
        2.0 * math.atan(1.0 / p00),
        2.0 * math.atan(1.0 / p11),
    )


def process(episode: Path) -> dict | None:
    meta = json.loads((episode / "meta.json").read_text(encoding="utf-8"))
    anomaly = meta.get("anomaly") or {}
    if not anomaly or anomaly.get("type") in (None, "none"):
        return None
    world_xy = anomaly.get("world_xy")
    if not world_xy:
        return None

    ego = (meta.get("cameras") or {}).get("ego") or {}
    projection = ego.get("cameraProjection")
    view_last = ego.get("cameraViewTransform_last")
    if not projection or not view_last:
        return None
    hfov, vfov = fov_from_projection(projection)
    rotation_last, position_last = camera_from_view(view_last)

    with (episode / "frames.jsonl").open("r", encoding="utf-8") as stream:
        frames = [json.loads(line) for line in stream if line.strip()]
    if not frames:
        return None

    # Calibrate the camera mount against the final frame: the collector stores
    # only that one view transform, and the camera rides the lift, so the mount
    # offset is expressed in the base frame at the recorded fork height.
    last = frames[-1]
    bx, by, byaw = last["privileged_sim"]["forklift_pose"]
    fork_last = float(last["observation"]["state"]["fork_height"])
    cos_y, sin_y = math.cos(-byaw), math.sin(-byaw)
    delta = position_last - np.array([bx, by, 0.0])
    mount_local = np.array([
        cos_y * delta[0] - sin_y * delta[1],
        sin_y * delta[0] + cos_y * delta[1],
        delta[2] - fork_last,
    ])

    # anomaly height above the floor, by type: what a camera would actually aim at
    heights = {
        "pedestrian": 1.0,        # torso of a ~1.8 m figure
        "rack_damaged": 1.2,      # mid-upright
        "uneven_terrain": 0.05,
        "pallet_skewed": 0.15,
        "cargo_shifted": 0.35,
    }
    target = np.array([
        float(world_xy[0]), float(world_xy[1]),
        heights.get(anomaly["type"], 0.5),
    ])

    visible = []
    for index, frame in enumerate(frames):
        bx, by, byaw = frame["privileged_sim"]["forklift_pose"]
        fork = float(frame["observation"]["state"]["fork_height"])
        cos_y, sin_y = math.cos(byaw), math.sin(byaw)
        cam = np.array([
            bx + cos_y * mount_local[0] - sin_y * mount_local[1],
            by + sin_y * mount_local[0] + cos_y * mount_local[1],
            mount_local[2] + fork,
        ])
        # camera orientation tracks the base yaw; the last-frame rotation gives
        # the fixed mount tilt, so re-apply it about the current heading
        yaw_delta = byaw - float(last["privileged_sim"]["forklift_pose"][2])
        c, s = math.cos(yaw_delta), math.sin(yaw_delta)
        yaw_rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        rotation = rotation_last @ yaw_rotation.T

        local = (target - cam) @ rotation
        # USD cameras look down -Z
        depth = -local[2]
        if depth <= 0.05:
            visible.append(False)
            continue
        u = abs(math.atan2(local[0], depth))
        v = abs(math.atan2(local[1], depth))
        visible.append(bool(u <= hfov / 2 and v <= vfov / 2 and depth <= 15.0))

    first = next((i for i, ok in enumerate(visible) if ok), None)
    return {
        "directory": episode.name,
        "type": anomaly["type"],
        "hfov_deg": round(math.degrees(hfov), 2),
        "vfov_deg": round(math.degrees(vfov), 2),
        "frames": len(frames),
        "ego_visible_frames": int(sum(visible)),
        "ego_visible_fraction": round(sum(visible) / len(visible), 4),
        "ego_first_visible_frame": first,
        "target_height_m": float(target[2]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path,
        default=Path(r"C:/Users/70650/Desktop/Forklift_DATACOLLECTION/episodes_anomaly_v1"),
    )
    parser.add_argument("--prefix", default="ep_anomaly_v1_")
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parent / "ego_visibility.json")
    args = parser.parse_args()

    rows = []
    for meta_path in sorted(args.root.glob(f"{args.prefix}*/meta.json")):
        try:
            row = process(meta_path.parent)
        except Exception as exc:
            row = {"directory": meta_path.parent.name,
                   "error": f"{type(exc).__name__}: {exc}"}
        if row:
            rows.append(row)
    if not rows:
        print("nothing to process")
        return 1

    ok = [r for r in rows if "error" not in r]
    print(f"episodes with an anomaly: {len(rows)}  processed: {len(ok)}")
    if ok:
        print(f"ego FOV from recorded intrinsics: "
              f"H {ok[0]['hfov_deg']} deg  V {ok[0]['vfov_deg']} deg\n")
    import collections
    by_type = collections.defaultdict(list)
    for r in ok:
        by_type[r["type"]].append(r)
    print(f"{'type':18s} {'n':>3s} {'ego visible frac':>17s} {'episodes w/ any':>16s}")
    for kind in sorted(by_type):
        subset = by_type[kind]
        frac = np.mean([r["ego_visible_fraction"] for r in subset])
        any_visible = sum(1 for r in subset if r["ego_visible_frames"] > 0)
        print(f"{kind:18s} {len(subset):3d} {frac:17.3f} "
              f"{any_visible:12d}/{len(subset)}")
    args.out.write_text(
        json.dumps({"schema": "forksentinel_ego_visibility_v1", "rows": rows},
                   indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {args.out}")
    print("NOTE: frustum test only, no occlusion -- an upper bound on ego visibility.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

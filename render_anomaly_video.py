"""Render one anomaly episode as a dual-view MP4 with ground-truth overlay.

Left is the ego camera the deployed policy sees; right is the follow camera the
collector records for audit. Putting them side by side is the point: for
pedestrians and rack damage the anomaly is absent from the left pane and
obvious in the right one, which is the argument for giving the environmental
verifier a third-person view.

Everything in the overlay is read back from the recorded episode -- the anomaly
record in meta.json and the per-frame privileged state -- so nothing is
recomputed for display except the corrected ego-frustum test.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from recompute_visibility import camera_from_view, fov_from_projection  # noqa: E402

WHITE = (255, 255, 255)
GREY = (185, 185, 185)
AMBER = (80, 200, 255)
GREEN = (120, 255, 120)
RED = (100, 100, 255)

TYPE_ZH = {
    "none": "no anomaly (control)",
    "pallet_skewed": "pallet skewed in slot",
    "cargo_shifted": "cargo shifted on pallet",
    "rack_damaged": "rack upright bent into aisle",
    "pedestrian": "pedestrian in the drive corridor",
    "uneven_terrain": "obstruction on the floor",
}


def put(image, text, xy, colour=WHITE, scale=0.5, thickness=1):
    cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale,
                colour, thickness, cv2.LINE_AA)


def ego_visibility_series(episode: Path, meta: dict, frames: list) -> list[bool]:
    """Per-frame frustum test using the recorded projection matrix."""
    anomaly = meta.get("anomaly") or {}
    if not anomaly.get("world_xy"):
        return [False] * len(frames)
    ego = (meta.get("cameras") or {}).get("ego") or {}
    if not ego.get("cameraProjection") or not ego.get("cameraViewTransform_last"):
        return [False] * len(frames)
    hfov, vfov = fov_from_projection(ego["cameraProjection"])
    rotation_last, position_last = camera_from_view(ego["cameraViewTransform_last"])

    last = frames[-1]
    bx, by, byaw = last["privileged_sim"]["forklift_pose"]
    fork_last = float(last["observation"]["state"]["fork_height"])
    c, s = math.cos(-byaw), math.sin(-byaw)
    delta = position_last - np.array([bx, by, 0.0])
    mount = np.array([c * delta[0] - s * delta[1],
                      s * delta[0] + c * delta[1],
                      delta[2] - fork_last])
    heights = {"pedestrian": 1.0, "rack_damaged": 1.2, "uneven_terrain": 0.05,
               "pallet_skewed": 0.15, "cargo_shifted": 0.35}
    target = np.array([float(anomaly["world_xy"][0]), float(anomaly["world_xy"][1]),
                       heights.get(anomaly["type"], 0.5)])

    out = []
    for frame in frames:
        bx, by, byaw = frame["privileged_sim"]["forklift_pose"]
        fork = float(frame["observation"]["state"]["fork_height"])
        cy, sy = math.cos(byaw), math.sin(byaw)
        cam = np.array([bx + cy * mount[0] - sy * mount[1],
                        by + sy * mount[0] + cy * mount[1],
                        mount[2] + fork])
        yaw_delta = byaw - float(last["privileged_sim"]["forklift_pose"][2])
        cd, sd = math.cos(yaw_delta), math.sin(yaw_delta)
        yaw_rotation = np.array([[cd, -sd, 0.0], [sd, cd, 0.0], [0.0, 0.0, 1.0]])
        local = (target - cam) @ (rotation_last @ yaw_rotation.T)
        depth = -local[2]
        out.append(bool(
            depth > 0.05
            and abs(math.atan2(local[0], depth)) <= hfov / 2
            and abs(math.atan2(local[1], depth)) <= vfov / 2
            and depth <= 15.0
        ))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=15)
    args = parser.parse_args()

    episode = args.episode_dir
    meta = json.loads((episode / "meta.json").read_text(encoding="utf-8"))
    with (episode / "frames.jsonl").open("r", encoding="utf-8") as stream:
        frames = [json.loads(line) for line in stream if line.strip()]
    anomaly = meta.get("anomaly") or {}
    kind = anomaly.get("type", "none")
    visible = ego_visibility_series(episode, meta, frames)
    first_visible = next((i for i, v in enumerate(visible) if v), None)

    first = cv2.imread(str(episode / "ego" / "rgb" / "000000.jpg"))
    if first is None:
        raise SystemExit("no ego frames")
    h, w = first.shape[:2]
    panel = 150
    canvas_w, canvas_h = w * 2, h + panel
    writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"),
                             args.fps, (canvas_w, canvas_h))
    if not writer.isOpened():
        raise SystemExit("VideoWriter failed to open")

    status = str(meta.get("status", ""))
    ok = status == "success"
    params = json.dumps(anomaly.get("params", {}), ensure_ascii=False)
    if len(params) > 96:
        params = params[:93] + "..."

    for index, frame in enumerate(frames):
        ego = cv2.imread(str(episode / "ego" / "rgb" / f"{index:06d}.jpg"))
        follow = cv2.imread(str(episode / "follow" / "rgb" / f"{index:06d}.jpg"))
        if ego is None:
            break
        if follow is None:
            follow = np.zeros_like(ego)
        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
        canvas[:h, :w] = ego
        canvas[:h, w:] = follow

        in_view = visible[index] if index < len(visible) else False
        put(canvas, "EGO  (what the deployed policy sees)", (12, 26),
            GREEN if in_view else RED)
        put(canvas, "anomaly in frustum: " + ("YES" if in_view else "NO"),
            (12, 48), GREEN if in_view else RED, 0.46)
        put(canvas, "FOLLOW  (audit only, never a policy input)", (w + 12, 26), GREY)

        telemetry = frame.get("anomaly") or {}
        state = frame["observation"]["state"]
        action = frame["action"]
        y = h + 24
        put(canvas, f"ANOMALY  {kind}   {TYPE_ZH.get(kind, '')}", (12, y),
            AMBER if kind != "none" else GREY, 0.58)
        put(canvas, f"params  {params}", (12, y + 22), GREY, 0.44)
        put(canvas,
            f"t {index / args.fps:5.2f}s   frame {index:3d}/{len(frames)}   "
            f"phase {frame['phase']}", (12, y + 46), WHITE, 0.48)
        put(canvas,
            f"action  v {action[0]:+.3f}  steer {math.degrees(action[1]):+6.2f}deg"
            f"  fork {action[2]:+.2f}    fork height {state['fork_height']:+.4f}",
            (12, y + 68), WHITE, 0.48)
        if telemetry.get("distance_m") is not None:
            put(canvas,
                f"anomaly range {telemetry['distance_m']:5.2f} m   "
                f"bearing {math.degrees(telemetry['bearing_rad']):+6.1f}deg"
                + (f"   first in ego frustum: frame {first_visible}"
                   if first_visible is not None else
                   "   never enters the ego frustum"),
                (12, y + 90), AMBER, 0.46)
        put(canvas, f"EXPERT: {'COMPLETED' if ok else status[:56]}",
            (canvas_w - 520, y + 24), GREEN if ok else RED, 0.56, 2)
        put(canvas, "labels are authored in the simulator, not annotated",
            (canvas_w - 520, y + 68), GREY, 0.44)
        writer.write(canvas)
    writer.release()
    print(f"wrote {args.out}  ({len(frames)} frames, "
          f"{args.out.stat().st_size / 1e6:.1f} MB, {canvas_w}x{canvas_h})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

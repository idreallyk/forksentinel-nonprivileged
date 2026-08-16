"""Render an annotated trajectory video from a finished atomic run.

A bare chase-camera clip shows that the truck moved; it does not show which
atomic skill was running, nor which of them were driving on an estimate rather
than on the simulator's pose.  That distinction is the whole point of the
non-privileged runs, so it belongs on the picture.

Overlay is ASCII only: OpenCV's Hershey fonts have no CJK glyphs and would
draw boxes.

    python render_trajectory_video.py runs/nonpriv_full2
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

# Skills whose control loop reads the scan-matched estimate, mirroring
# nonprivileged_pose.NAV_SKILLS.
NAV_SKILLS = frozenset({"nav_to_pose", "align_to_pose", "turn_to_heading",
                        "reverse_line_to", "reverse_distance"})

WHITE = (245, 245, 245)
DIM = (165, 165, 165)
LIDAR = (90, 200, 255)     # BGR: amber, for the scan-matched pose
DEPTH = (120, 235, 130)    # BGR: green, for the pickup head
PLACE = (235, 180, 110)    # BGR: blue, for the placement head
TRUTH = (170, 170, 170)    # grey, for the still-privileged skills


def imread_unicode(path: Path):
    """cv2.imread cannot open non-ASCII paths on Windows; this tree has them."""
    buffer = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def load_frames(run: Path) -> list[dict]:
    with (run / "frames.jsonl").open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def source_for(skill_id: str, skill_name: str,
               depth_guided: bool, place_guided: bool) -> tuple[str, tuple]:
    """Which sensor is closing the loop for this skill.

    The two docks run different networks against different reference frames, so
    they are labelled apart: conflating them is exactly the mistake that put a
    pallet in the aisle.
    """
    if skill_name in NAV_SKILLS:
        return "SLAM  (2D lidar + occupancy map)", LIDAR
    if skill_name == "dock_linear":
        if skill_id.startswith("004") and depth_guided:
            return "PICKUP HEAD  (ego depth -> tines vs pallet)", DEPTH
        if skill_id.startswith("013") and place_guided:
            return "PLACE HEAD  (ego depth -> tines vs destination bay)", PLACE
    return "open loop / joint feedback", TRUTH


def depth_preview(path: Path, width: int):
    """Colour-map the metric depth PNG the head actually consumes."""
    buffer = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    raw = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None
    metres = raw.astype(np.float32) / 1000.0
    # 8 m covers the whole docking approach; beyond that is warehouse backdrop.
    scaled = np.clip(metres / 8.0, 0.0, 1.0)
    scaled[metres <= 0.0] = 1.0  # no return reads as far, not as touching
    image = cv2.applyColorMap((255 * (1.0 - scaled)).astype(np.uint8),
                              cv2.COLORMAP_TURBO)
    height = max(1, int(image.shape[0] * width / image.shape[1]))
    return cv2.resize(image, (width, height))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--stream", default="follow")
    parser.add_argument("--inset", default="ego")
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    run = Path(args.run).resolve()
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    frames = load_frames(run)

    nonprivileged_nav = meta.get("nonprivileged_pose", {}).get("enabled", False)
    depth_guided = "depth_docking" in meta
    place_guided = "place_docking" in meta

    main_dir = run / args.stream / "rgb"
    inset_dir = run / args.inset / "rgb"
    images = {int(p.stem): p for p in main_dir.glob("*.jpg")}
    images.update({int(p.stem): p for p in main_dir.glob("*.png")})
    insets = {int(p.stem): p for p in (run / args.inset / "depth").glob("*.png")}
    if not images:
        raise SystemExit(f"no frames under {main_dir}")

    probe = imread_unicode(images[min(images)])
    height, width = probe.shape[:2]
    banner = 96
    canvas_h = height + banner

    out_path = Path(args.out) if args.out else run / "video_trajectory.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             args.fps, (width, canvas_h))
    if not writer.isOpened():
        raise SystemExit(f"cannot open writer for {out_path}")

    written = 0
    for frame in frames:
        idx = int(frame["idx"])
        path = images.get(idx)
        if path is None:
            continue
        image = imread_unicode(path)
        if image is None:
            continue
        if image.shape[:2] != (height, width):
            image = cv2.resize(image, (width, height))

        canvas = np.zeros((canvas_h, width, 3), dtype=np.uint8)
        canvas[:height] = image
        canvas[height:] = (24, 24, 24)

        # Ego view, small, bottom right of the picture: it is the depth head's
        # input, so seeing it makes the docking segment legible.
        inset_path = insets.get(idx)
        if inset_path is not None:
            inset = depth_preview(inset_path, width // 4)
            if inset is not None:
                ih, iw = inset.shape[:2]
                y0, x0 = height - ih - 12, width - iw - 12
                canvas[y0:y0 + ih, x0:x0 + iw] = inset
                cv2.rectangle(canvas, (x0 - 1, y0 - 1), (x0 + iw, y0 + ih),
                              (90, 90, 90), 1)
                cv2.putText(canvas, "ego depth camera", (x0, y0 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, DIM, 1, cv2.LINE_AA)

        atomic = frame.get("atomic_skill") or {}
        skill_id = atomic.get("active_skill_id") or "-"
        skill_name = atomic.get("active_skill") or "-"
        label, colour = source_for(skill_id, skill_name, depth_guided,
                                   place_guided)

        cv2.putText(canvas, skill_id, (16, height + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, WHITE, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"pose source: {label}", (16, height + 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, colour, 1, cv2.LINE_AA)

        x, y, yaw = frame["base_xy_yaw"]
        detail = (f"t={frame['sim_time']:7.2f}s   "
                  f"pose=({x:+.2f}, {y:+.2f})  hdg={math.degrees(yaw + math.pi):+.1f}deg   "
                  f"lift={frame['lift_height']:+.3f}m")
        cv2.putText(canvas, detail, (16, height + 82),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, DIM, 1, cv2.LINE_AA)

        mode = []
        if nonprivileged_nav:
            mode.append("SLAM nav")
        if depth_guided:
            mode.append("pickup head")
        if place_guided:
            mode.append("place head")
        if mode:
            text = "NON-PRIVILEGED: " + " + ".join(mode)
            size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            cv2.putText(canvas, text, (width - size[0] - 16, height + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 235, 130), 1,
                        cv2.LINE_AA)

        writer.write(canvas)
        written += 1

    writer.release()
    size_mb = out_path.stat().st_size / 1e6
    print(f"[video] {written} frames @ {args.fps} fps -> {out_path} "
          f"({size_mb:.1f} MB, {width}x{canvas_h})")


if __name__ == "__main__":
    main()

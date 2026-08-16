"""Encode an episode's saved frames into MP4 without re-running the sim.

``--no-video`` only skips encoding, not frame capture, so a finished run
already has every image on disk.  The collector's own make_video.py needs
imageio-ffmpeg, which this interpreter does not have; OpenCV is present, so
use that instead.

    python encode_episode_video.py <episode_dir> [stream ...]
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import cv2
import numpy as np


def imread_unicode(path):
    """cv2.imread cannot open non-ASCII paths on Windows (this tree lives
    under 'Forklift——20260810').  Read the bytes in Python and decode."""
    with open(path, "rb") as handle:
        buffer = np.frombuffer(handle.read(), dtype=np.uint8)
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)

parser = argparse.ArgumentParser()
parser.add_argument("episode")
parser.add_argument("streams", nargs="*", default=None)
args = parser.parse_args()

episode = args.episode
streams = args.streams or ["follow"]

fps = 15
try:
    with open(os.path.join(episode, "meta.json"), encoding="utf-8") as handle:
        fps = json.load(handle).get("fps", 15)
except Exception:  # noqa: BLE001
    pass

for stream in streams:
    frames = sorted(
        glob.glob(os.path.join(episode, stream, "rgb", "*.png"))
        + glob.glob(os.path.join(episode, stream, "rgb", "*.jpg"))
    )
    if not frames:
        print(f"[video] {stream}: no frames, skipped")
        continue

    first = imread_unicode(frames[0])
    if first is None:
        print(f"[video] {stream}: cannot read {frames[0]}, skipped")
        continue
    height, width = first.shape[:2]

    out_path = os.path.join(episode, f"video_{stream}.mp4")
    writer = cv2.VideoWriter(
        out_path, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"cannot open writer for {out_path}")

    written = 0
    for path in frames:
        image = imread_unicode(path)
        if image is None:
            continue
        if image.shape[:2] != (height, width):
            image = cv2.resize(image, (width, height))
        writer.write(image)
        written += 1
    writer.release()

    size_mb = os.path.getsize(out_path) / 1e6
    print(
        f"[video] {stream}: {written} frames @ {fps} fps -> "
        f"{out_path} ({size_mb:.1f} MB, {width}x{height})"
    )

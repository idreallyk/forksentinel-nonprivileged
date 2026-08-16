"""Render the A/B pair side by side, frame-synced, with the reaction overlay.

A (ignores the anomaly) on the left, B (reacts) on the right. They share a seed
and diverge only where the reaction fires, so playing them together shows the
behaviour difference directly rather than through a metric.

Uses the follow camera: the fork-mounted ego camera cannot see a pedestrian in
the corridor, which is the finding that motivated giving the environmental
verifier a third-person view in the first place.

Frames are synced on simulated time, not index, because B runs longer whenever
it holds -- that divergence is the point, so the clock has to be the reference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

WHITE = (255, 255, 255)
GREY = (180, 180, 180)
AMBER = (80, 200, 255)
GREEN = (120, 255, 120)
RED = (90, 90, 255)


def put(img, text, xy, colour=WHITE, scale=0.5, thick=1):
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0),
                thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, colour,
                thick, cv2.LINE_AA)


def load(episode: Path) -> tuple[dict, list]:
    meta = json.loads((episode / "meta.json").read_text(encoding="utf-8"))
    with (episode / "frames.jsonl").open("r", encoding="utf-8") as fh:
        frames = [json.loads(line) for line in fh if line.strip()]
    return meta, frames


def index_at_time(frames: list, t: float) -> int:
    """Nearest recorded frame to a simulated time."""
    lo, hi = 0, len(frames) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if frames[mid].get("sim_time", mid / 15.0) < t:
            lo = mid + 1
        else:
            hi = mid
    return lo


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--camera", default="follow", choices=("follow", "ego"))
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--start", type=float, default=None,
                        help="clip start in simulated seconds")
    parser.add_argument("--end", type=float, default=None)
    args = parser.parse_args()

    dirs = {}
    for tag in ("A", "B"):
        found = sorted(args.root.glob(f"ep_anofull_{tag}_*"))
        if not found:
            raise SystemExit(f"no episode for variant {tag} under {args.root}")
        dirs[tag] = found[-1]
    data = {tag: load(path) for tag, path in dirs.items()}

    t0 = args.start if args.start is not None else 0.0
    t_end = args.end
    if t_end is None:
        t_end = max(f[-1].get("sim_time", len(f[-1]) / 15.0)
                    for _, f in [(k, v[1]) for k, v in data.items()])

    sample = cv2.imread(str(dirs["A"] / args.camera / "rgb" / "000000.jpg"))
    if sample is None:
        raise SystemExit(f"cannot read {args.camera} frames")
    h, w = sample.shape[:2]
    panel = 118
    canvas_w, canvas_h = w * 2, h + panel
    writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"),
                             args.fps, (canvas_w, canvas_h))
    if not writer.isOpened():
        raise SystemExit("VideoWriter failed to open")

    anomaly = (data["A"][0].get("anomaly") or {})
    kind = anomaly.get("type", "?")
    events = {tag: (data[tag][0].get("anomaly") or {}).get("reaction_events", [])
              for tag in ("A", "B")}

    steps = int((t_end - t0) * args.fps)
    for step in range(steps):
        t = t0 + step / args.fps
        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
        panes = {}
        for slot, tag in enumerate(("A", "B")):
            meta, frames = data[tag]
            idx = index_at_time(frames, t)
            idx = min(idx, len(frames) - 1)
            img = cv2.imread(str(dirs[tag] / args.camera / "rgb" / f"{idx:06d}.jpg"))
            if img is None:
                img = np.zeros((h, w, 3), dtype=np.uint8)
            canvas[:h, slot * w:(slot + 1) * w] = img
            panes[tag] = frames[idx]

        for slot, tag in enumerate(("A", "B")):
            frame = panes[tag]
            reaction = frame.get("reaction") or {}
            holding = bool(reaction.get("hold"))
            title = ("A  no reaction  (baseline: no verifier)" if tag == "A"
                     else "B  reacting   (oracle verifier)")
            put(canvas, title, (slot * w + 12, 26),
                RED if tag == "A" else GREEN, 0.56, 2)
            speed = frame.get("action", [0, 0, 0])[0]
            put(canvas, f"commanded v {speed:+.3f} m/s", (slot * w + 12, 50),
                WHITE, 0.48)
            if holding:
                put(canvas, "HOLDING FOR PEDESTRIAN", (slot * w + 12, 76),
                    GREEN, 0.62, 2)
            tel = frame.get("anomaly") or {}
            if tel.get("distance_m") is not None:
                put(canvas,
                    f"pedestrian range {tel['distance_m']:5.2f} m",
                    (slot * w + 12, h - 14), AMBER, 0.5)

        y = h + 24
        put(canvas, f"anomaly: {kind} crossing the transport corridor   "
                    f"same seed, same trajectory plan", (12, y), AMBER, 0.55)
        put(canvas, f"t = {t:6.2f} s   (frame-synced on simulated time; "
                    f"B runs longer exactly where it holds)", (12, y + 26),
            WHITE, 0.5)
        recent = [e for e in events["B"] if e[0] <= t][-3:]
        if recent:
            put(canvas, "B events:  " + "   ".join(
                f"{e[0]:.1f}s {e[1]}" for e in recent), (12, y + 50), GREY, 0.46)
        writer.write(canvas)

    writer.release()
    print(f"wrote {args.out}  ({steps} frames, "
          f"{args.out.stat().st_size / 1e6:.1f} MB, {canvas_w}x{canvas_h})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

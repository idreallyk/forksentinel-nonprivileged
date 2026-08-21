"""Collect wide-insert episodes until orig + wide reach a target count.

Isaac can only run one slot per process, so this walks slot 7 / 4 / 10
in chunks and relaunches.  Failed episodes still count if they have frames.
Empty shells (0 frames) are deleted and do not count.

    python collect_wide_until.py --target 500 --chunk 40
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLLECTION = Path(r"C:\Users\70650\Desktop\Forklift_DATACOLLECTION")
ORIG = COLLECTION / "episodes_pickup_r3"
WIDE = COLLECTION / "episodes_pickup_r3_wide"
ISAAC = Path(r"C:\isaacsim\python.bat")
SLOTS = (7, 4, 10)
SEED0 = 20200


def usable(episode: Path) -> bool:
    meta_path = episode / "meta.json"
    frames_path = episode / "frames.jsonl"
    if not meta_path.is_file() or not frames_path.is_file():
        return False
    try:
        frames = int(json.loads(meta_path.read_text(encoding="utf-8")).get(
            "num_frames") or 0)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return False
    return frames > 0 and frames_path.stat().st_size > 0


def sweep_empty(root: Path) -> int:
    """Remove finished episodes that have no frames.  In-progress dirs
    have no meta.json yet and are left alone."""
    if not root.is_dir():
        return 0
    removed = 0
    for episode in list(root.iterdir()):
        if not episode.is_dir() or not (episode / "meta.json").is_file():
            continue
        if usable(episode):
            continue
        shutil.rmtree(episode)
        print(f"[until] removed empty {episode.name}", flush=True)
        removed += 1
    return removed


def episode_count(root: Path) -> int:
    if not root.is_dir():
        return 0
    return sum(1 for p in root.iterdir() if p.is_dir() and usable(p))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=500)
    parser.add_argument("--chunk", type=int, default=40)
    parser.add_argument("--seed0", type=int, default=SEED0)
    args = parser.parse_args()

    seed = args.seed0
    batch = 0
    while True:
        sweep_empty(WIDE)
        orig = episode_count(ORIG)
        wide = episode_count(WIDE)
        total = orig + wide
        print(f"[until] orig={orig} wide={wide} total={total}/{args.target}",
              flush=True)
        if total >= args.target:
            print("[until] target reached", flush=True)
            return 0
        need = args.target - total
        n = min(args.chunk, need)
        slot = SLOTS[batch % len(SLOTS)]
        cmd = (
            f'"{ISAAC}" "{HERE / "collect_wide_insert.py"}" '
            f"--segment --vla-v2 --vla-v3 --row 3 --src-slot {slot} "
            f"--seed {seed} --num-episodes {n} --save-every 4 "
            f"--width 848 --height 480 --no-assist --no-video"
        )
        print(f"[until] slot {slot} seed {seed} n={n}", flush=True)
        done = subprocess.run(cmd, cwd=str(HERE), shell=True)
        if done.returncode != 0:
            print(f"[until] collector exited {done.returncode}", flush=True)
            return done.returncode
        seed += n
        batch += 1


if __name__ == "__main__":
    raise SystemExit(main())

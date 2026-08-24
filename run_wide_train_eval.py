"""After usable orig+wide hits 500: train the pickup head, then 25-seed eval.

Waits for collect_wide_until to finish, fine-tunes the row-3 pickup head on
the mixed set, exports an Isaac checkpoint, and runs the same 25 seeds as
batch1 with --no-align.

    python run_wide_train_eval.py --target 500
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLLECTION = Path(r"C:\Users\70650\Desktop\Forklift_DATACOLLECTION")
ORIG = COLLECTION / "episodes_pickup_r3"
WIDE = COLLECTION / "episodes_pickup_r3_wide"
STATE = HERE / "runs" / "wide_goal_state.json"
ISAAC = Path(r"C:\isaacsim\python.bat")
INIT = HERE / "pickup_r3_head" / "pickup_head_best.pt"
if not INIT.is_file():
    INIT = HERE / "pose_head_r3_isaac.pt"
OUT_DIR = HERE / "pickup_r3_wide_head"
CACHE = HERE / "pickup_r3_wide_cache"
EXPORTED = HERE / "pose_head_r3_wide_isaac.pt"
TAG = "wide_noalign"

from collect_wide_until import episode_count  # noqa: E402


def write_state(stage: str, **extra) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    payload = {"stage": stage, "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
               **extra}
    STATE.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"[goal] {stage} {extra}", flush=True)


def collector_running() -> bool:
    script = (
        "Get-CimInstance Win32_Process | "
        "Where-Object { $_.CommandLine -and "
        "($_.CommandLine -like '*collect_wide_until.py*' "
        "-or $_.CommandLine -like '*collect_wide_insert.py*') } | "
        "Measure-Object | Select-Object -ExpandProperty Count"
    )
    done = subprocess.run(
        ["powershell", "-NoProfile", "-Command", script],
        capture_output=True, text=True)
    try:
        return int((done.stdout or "0").strip() or "0") > 0
    except ValueError:
        return False


def collection_finished(target: int, total: int) -> bool:
    log = HERE / "runs" / "wide_until500.log"
    text = log.read_text(encoding="utf-8", errors="ignore") if log.is_file() else ""
    return (
        total >= target
        and "[until] target reached" in text
        and not collector_running()
    )


def run(cmd: list[str] | str, env: dict | None = None) -> None:
    print(f"[goal] run {cmd if isinstance(cmd, str) else ' '.join(cmd)}",
          flush=True)
    merged = os.environ.copy()
    if env:
        merged.update(env)
    done = subprocess.run(cmd, cwd=str(HERE), env=merged, shell=isinstance(cmd, str))
    if done.returncode != 0:
        raise SystemExit(f"command failed ({done.returncode}): {cmd}")


def wait_for_data(target: int) -> tuple[int, int]:
    while True:
        orig = episode_count(ORIG)
        wide = episode_count(WIDE)
        total = orig + wide
        write_state("collecting", orig=orig, wide=wide, total=total,
                    target=target, collector=collector_running())
        if collection_finished(target, total):
            return orig, wide
        time.sleep(60)


def main() -> int:
    target = 500
    if "--target" in sys.argv:
        target = int(sys.argv[sys.argv.index("--target") + 1])

    orig, wide = wait_for_data(target)
    time.sleep(90)

    write_state("training", orig=orig, wide=wide)
    train = [
        sys.executable, str(HERE / "train_place_head.py"),
        "--label", "pickup",
        "--out-dir", str(OUT_DIR),
        "--cache-dir", str(CACHE),
        "--episodes", str(ORIG), str(WIDE),
    ]
    if INIT.is_file():
        train.extend(["--init-from", str(INIT)])
    run(train)

    best = OUT_DIR / "pickup_head_best.pt"
    if not best.is_file():
        raise SystemExit(f"trained checkpoint missing: {best}")
    write_state("exporting")
    run([sys.executable, str(HERE / "export_pose_head_for_isaac.py"),
         "--source", str(best), "--target", str(EXPORTED)])

    write_state("evaluating", tag=TAG, head=str(EXPORTED))
    run(
        f'powershell -File "{HERE / "run_batch_nonprivileged.ps1"}" '
        f'-Count 25 -Tag {TAG} -ExtraArgs "--no-align"',
        env={"FORKSENTINEL_DEPTH_POSE_HEAD": str(EXPORTED)},
    )

    write_state("summarizing")
    run([sys.executable, str(HERE / "summarize_batch.py"), "--tag", TAG])
    write_state("done", tag=TAG, head=str(EXPORTED))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

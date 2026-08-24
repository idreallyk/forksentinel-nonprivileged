r"""Extract successful VLA-v3 align_insert_lift episodes into the VLA package.

Reads ``episodes_pickup_r3`` + ``episodes_pickup_r3_wide`` (Forklift_DATACOLLECTION),
keeps only ``status == success`` (382 episodes), and writes the same package
layout OpenVLA-OFT / openpi already consume (manifest + segments/*.jsonl +
256x256 ego JPEGs).

Unlike extract_dock_segments.py this is the collector expert skill
``align_insert_lift``, not atomic ``004:dock_linear``.  Frames are already
``observation_t -> action_t`` (no extra shift).  Action is
``[v, steer, fork_vertical_velocity]``.

    python vla_bench\extract_align_insert.py --pack
"""

from __future__ import annotations

import argparse
import collections
import io
import json
import os
import tarfile
import time
from pathlib import Path

import numpy as np

PACKAGE_NAME = "forklift_insert_v1"
PACKED_RES = (256, 256)
JPEG_QUALITY = 90
DEFAULT_ROOTS = (
    r"C:\Users\70650\Desktop\Forklift_DATACOLLECTION\episodes_pickup_r3",
    r"C:\Users\70650\Desktop\Forklift_DATACOLLECTION\episodes_pickup_r3_wide",
)
FALLBACK_INSTRUCTION = (
    "Align with the pallet, insert the forks, and lift the loaded pallet "
    "clear of the floor."
)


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


def load_meta(episode: Path):
    path = episode / "meta.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def extract_episode(episode: Path, source_set: str):
    meta = load_meta(episode)
    if meta is None:
        return None, "no meta"
    if meta.get("status") != "success":
        return None, "not success"
    if meta.get("skill_scope") not in (None, "align_insert_lift"):
        return None, f"skill_scope={meta.get('skill_scope')}"
    frames_path = episode / "frames.jsonl"
    if not frames_path.is_file():
        return None, "no frames"
    rgb = episode / "ego" / "rgb"
    if not rgb.is_dir():
        return None, "no ego rgb"

    raw = []
    with frames_path.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            idx = int(rec["idx"])
            img = rgb / f"{idx:06d}.jpg"
            if not img.is_file():
                return None, "missing image"
            obs = (rec.get("observation") or {}).get("state") or {}
            action = rec.get("action")
            if not action or len(action) != 3:
                return None, "bad action"
            raw.append((rec, obs, img))
    if len(raw) < 12:
        return None, "too short"

    instruction = raw[0][0].get("task_instruction") or FALLBACK_INSTRUCTION
    task = meta.get("task") or {}
    if not instruction:
        instruction = (task.get("instruction_en") or FALLBACK_INSTRUCTION)

    packed = []
    phases = collections.Counter()
    for rec, obs, img in raw:
        phase = rec.get("phase") or "?"
        phases[phase] += 1
        packed.append({
            "image": f"images/{episode.name}/{int(rec['idx']):06d}.jpg",
            "source_image": str(img),
            "state": [
                float(obs.get("fork_height") or 0.0),
                float(obs.get("steering_angle") or 0.0),
                float(obs.get("actual_forward_velocity") or 0.0),
            ],
            "action": [float(a) for a in rec["action"]],
            "phase": phase,
        })

    pert = meta.get("initial_perturbation") or {}
    src = (task.get("source_slot") or {})
    return {
        "segment_id": episode.name,
        "run": episode.name,
        "source_set": source_set,
        "seed": meta.get("seed"),
        "type": "pickup",
        "skill_id": "align_insert_lift",
        "instruction": instruction,
        "num_frames": len(packed),
        "duration_s": round(len(packed) / float(meta.get("fps") or 15), 2),
        "difficulty": pert.get("difficulty"),
        "entry": {
            "lateral_m": pert.get("measured_lateral_offset_m"),
            "heading_err_deg": pert.get("measured_yaw_offset_deg"),
            "approach_m": pert.get("measured_approach_distance_m"),
        },
        "slot": src.get("slot"),
        "phases": dict(phases),
        "frames": packed,
    }, None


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


def _resize_one(job: tuple[str, str]) -> int:
    dest, src = job
    if os.path.isfile(dest) and os.path.getsize(dest) > 0:
        return 0
    from PIL import Image
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with Image.open(src) as im:
        im.convert("RGB").resize(PACKED_RES, Image.LANCZOS).save(
            dest, format="JPEG", quality=JPEG_QUALITY)
    return 1


def write_resized_images(out_dir: str, segments) -> int:
    from multiprocessing import Pool

    jobs = []
    for seg in segments:
        os.makedirs(os.path.join(out_dir, "images", seg["run"]), exist_ok=True)
        for frame in seg["frames"]:
            jobs.append((os.path.join(out_dir, frame["image"]), frame["source_image"]))
    t0 = time.time()
    done = 0
    wrote = 0
    workers = max(1, min(8, os.cpu_count() or 4))
    print(f"resizing {len(jobs)} images with {workers} workers", flush=True)
    with Pool(workers) as pool:
        for n in pool.imap_unordered(_resize_one, jobs, chunksize=32):
            wrote += n
            done += 1
            if done % 5000 == 0:
                print(f"  resized {done}/{len(jobs)} (+{wrote} new, "
                      f"{time.time() - t0:.0f}s)", flush=True)
    print(f"resized {done} images ({wrote} new, {time.time() - t0:.0f}s)", flush=True)
    return done


def pack(out_dir: str, tar_path: str) -> None:
    t0 = time.time()
    with tarfile.open(tar_path, "w:gz", compresslevel=4) as tar:
        for name in ("manifest.json", "stats.json"):
            tar.add(os.path.join(out_dir, name), arcname=f"{PACKAGE_NAME}/{name}")
        seg_dir = os.path.join(out_dir, "segments")
        for fn in sorted(os.listdir(seg_dir)):
            tar.add(os.path.join(seg_dir, fn),
                    arcname=f"{PACKAGE_NAME}/segments/{fn}")
        img_root = os.path.join(out_dir, "images")
        n_img = 0
        for dirpath, _, files in os.walk(img_root):
            for fn in files:
                if not fn.lower().endswith(".jpg"):
                    continue
                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, out_dir).replace("\\", "/")
                tar.add(full, arcname=f"{PACKAGE_NAME}/{rel}")
                n_img += 1
                if n_img % 5000 == 0:
                    print(f"  packed {n_img} images ({time.time() - t0:.0f}s)",
                          flush=True)
    size_mb = os.path.getsize(tar_path) / 1e6
    print(f"pack complete: {tar_path} ({size_mb:.0f} MB, {n_img} images, "
          f"{time.time() - t0:.0f}s)", flush=True)


def build_stats(segments):
    stats = {"segments": {}, "actions": {}, "entry": {}, "phases": {}}
    stats["segments"]["pickup"] = {
        "count": len(segments),
        "frames": int(sum(s["num_frames"] for s in segments)),
        "duration_s": percentile_stats([s["duration_s"] for s in segments]),
        "by_set": dict(collections.Counter(s["source_set"] for s in segments)),
        "by_difficulty": dict(collections.Counter(
            s.get("difficulty") or "?" for s in segments)),
    }
    entries = [s["entry"] for s in segments if s.get("entry")]
    stats["entry"]["pickup"] = {
        "lateral_m": percentile_stats([
            abs(float(e["lateral_m"])) for e in entries if e.get("lateral_m") is not None]),
        "heading_err_deg": percentile_stats([
            abs(float(e["heading_err_deg"])) for e in entries
            if e.get("heading_err_deg") is not None]),
        "approach_m": percentile_stats([
            float(e["approach_m"]) for e in entries if e.get("approach_m") is not None]),
    }
    actions = np.asarray(
        [f["action"] for s in segments for f in s["frames"]], dtype=np.float64)
    stats["actions"]["pickup"] = {
        dim: {
            "min": round(float(actions[:, i].min()), 4),
            "q01": round(float(np.percentile(actions[:, i], 1)), 4),
            "q99": round(float(np.percentile(actions[:, i], 99)), 4),
            "max": round(float(actions[:, i].max()), 4),
        }
        for i, dim in enumerate(("v", "steer", "fork_dz"))
    }
    phase_tot = collections.Counter()
    for s in segments:
        phase_tot.update(s.get("phases") or {})
    stats["phases"] = dict(phase_tot)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", nargs="*", default=list(DEFAULT_ROOTS))
    parser.add_argument("--out", default=os.path.join("vla_bench", "data", PACKAGE_NAME))
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()

    all_segments = []
    skips = collections.Counter()
    for root in args.roots:
        root_p = Path(root)
        if not root_p.is_dir():
            print(f"missing root {root}", flush=True)
            continue
        source_set = "wide" if "wide" in root_p.name else "orig"
        for episode in sorted(p for p in root_p.iterdir() if p.is_dir()):
            seg, reason = extract_episode(episode, source_set)
            if reason:
                skips[reason] += 1
                continue
            all_segments.append(seg)

    if not all_segments:
        raise SystemExit("no successful align_insert_lift episodes")

    train_ids, val_ids, val_seeds = split_by_seed(all_segments, args.val_frac)
    stats = build_stats(all_segments)

    os.makedirs(os.path.join(args.out, "segments"), exist_ok=True)
    for seg in all_segments:
        path = os.path.join(args.out, "segments", f"{seg['segment_id']}.jsonl")
        with io.open(path, "w", encoding="utf-8") as f:
            for frame in seg["frames"]:
                f.write(json.dumps({
                    k: frame[k] for k in ("image", "state", "action")
                }) + "\n")

    manifest = {
        "package": PACKAGE_NAME,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": "fork_pi0_vla_v3 align_insert_lift successes only",
        "fps": 15,
        "image": {"key": "image", "resolution_wh": list(PACKED_RES),
                  "source_resolution_wh": [848, 480],
                  "resize": "squash LANCZOS, JPEG q90",
                  "camera": "ego (fork-mounted first-person RGB)"},
        "state": {"dim": 3, "names": [
            "fork_height_m", "steering_angle_rad", "actual_forward_velocity_mps"]},
        "action": {"dim": 3, "names": [
            "v_m_s", "steer_rad", "fork_vertical_velocity_mps"],
                   "semantics": "collector expert commands",
                   "label_alignment": "observation_t -> action_t (already aligned)"},
        "instructions": {"pickup": FALLBACK_INSTRUCTION},
        "splits": {"train": train_ids, "val": val_ids, "val_seeds": val_seeds},
        "segments": {
            seg["segment_id"]: {k: seg[k] for k in
                                ("run", "source_set", "seed", "type", "skill_id",
                                 "instruction", "num_frames", "duration_s",
                                 "difficulty", "entry", "slot", "phases")}
            for seg in all_segments
        },
    }
    with io.open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    with io.open(os.path.join(args.out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)

    n_frames = sum(s["num_frames"] for s in all_segments)
    print(f"kept {len(all_segments)} successes, skipped {dict(skips)}, "
          f"frames {n_frames}", flush=True)
    print(f"split train {len(train_ids)} / val {len(val_ids)} "
          f"(val seeds {len(val_seeds)})", flush=True)
    print(f"wrote {args.out}", flush=True)

    write_resized_images(args.out, all_segments)
    if args.pack:
        pack(args.out, args.out + ".tar.gz")


if __name__ == "__main__":
    main()

"""Train a dock pose head on segment episodes, for either dock.

Same architecture, same input contract, same loss for both, so the two heads
stay comparable and a difference in accuracy attributes to the problem rather
than to the recipe.  Only the target frame changes:

  place   fork tips relative to the destination bay (needs place_reference)
  pickup  fork tips relative to the pallet in front of the camera

    python train_place_head.py --label place  --out-dir place_head
    python train_place_head.py --label pickup --out-dir pickup_r3_head \\
        --cache-dir pickup_r3_cache
    python train_place_head.py --label pickup --out-dir pickup_r3_wide_head \\
        --cache-dir pickup_r3_wide_cache \\
        --episodes C:/Users/70650/Desktop/Forklift_DATACOLLECTION/episodes_pickup_r3 \\
                   C:/Users/70650/Desktop/Forklift_DATACOLLECTION/episodes_pickup_r3_wide

Splits are by episode, never by frame: frames within an episode are 15 Hz
samples of one trajectory, so a frame-level split would leak the answer.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
KIT_DIR = Path(os.environ.get(
    "FORKSENTINEL_ABLATION_KIT",
    str(HERE.parent / "ForkSentinel_P0_ablation_kit"),
))
if str(KIT_DIR) not in sys.path:
    sys.path.insert(0, str(KIT_DIR))

from depth_geometry_probe import GeometryProbe, to_model_channels  # noqa: E402

from depth_geometry_probe import pose_errors  # noqa: E402

from place_geometry import TARGET_NAMES, place_pose_errors  # noqa: E402

_COLLECTION = Path(r"C:\Users\70650\Desktop\Forklift_DATACOLLECTION")
DEFAULT_EPISODES = {
    "place": _COLLECTION / "episodes_place_v1",
    "pickup": _COLLECTION / "episodes_pickup_r3",
}
SCHEMAS = {
    "place": "forksentinel_place_pose_head_v1",
    # The row-3 pickup head keeps the original pickup contract, so it drops
    # into the existing controller unchanged; what differs is the rack row it
    # was trained on -- which is the whole point of retraining it.
    "pickup": "forksentinel_depth_pose_head_v1",
}
REFERENCE_FRAMES = {
    "place": "destination slot (place_reference_v1)",
    "pickup": "pallet in front of the camera",
}


# --------------------------------------------------------------------------
# cache
# --------------------------------------------------------------------------


def episode_payload(episode: Path, height: int, width: int, label: str):
    """Resize exactly as the original pickup cache did: BOX on millimetres."""
    reference = None
    if label == "place":
        meta = json.loads((episode / "meta.json").read_text(encoding="utf-8"))
        reference = meta["place_reference"]
        if reference.get("schema") != "forksentinel_place_reference_v1":
            raise ValueError(f"unexpected place_reference in {episode}")
    with (episode / "frames.jsonl").open(encoding="utf-8") as stream:
        frames = [json.loads(line) for line in stream if line.strip()]

    depths = np.empty((len(frames), height, width), dtype=np.uint16)
    targets = np.empty((len(frames), 3), dtype=np.float32)
    for index, frame in enumerate(frames):
        raw = np.asarray(
            Image.open(episode / "ego" / "depth" / f"{index:06d}.png"))
        if raw.dtype != np.uint16:
            raise ValueError(f"expected uint16 depth in {episode}")
        small = np.asarray(
            Image.fromarray(raw.astype(np.float32), mode="F").resize(
                (width, height), Image.Resampling.BOX),
            dtype=np.float32)
        depths[index] = np.clip(np.rint(small), 0, 65535).astype(np.uint16)
        targets[index] = (
            place_pose_errors(frame["privileged_sim"], reference)
            if label == "place" else pose_errors(frame["privileged_sim"]))
    return depths, targets


def list_episodes(episode_roots: list[Path]) -> list[Path]:
    episodes: list[Path] = []
    seen: set[str] = set()
    for root in episode_roots:
        if not root.is_dir():
            raise SystemExit(f"episode root missing: {root}")
        for episode in sorted(p for p in root.iterdir() if p.is_dir()):
            if episode.name in seen:
                raise SystemExit(f"duplicate episode id {episode.name}")
            seen.add(episode.name)
            episodes.append(episode)
    return episodes


def build_cache(cache_dir: Path, height: int, width: int, test_every: int,
                episode_roots: list[Path], label: str):
    cache_dir.mkdir(parents=True, exist_ok=True)
    index_path = cache_dir / "index.json"
    if index_path.is_file():
        return json.loads(index_path.read_text(encoding="utf-8"))

    episodes = list_episodes(episode_roots)
    if not episodes:
        raise SystemExit(f"no {label} episodes under {episode_roots}")

    # Held out by episode, striped so every destination slot appears on both
    # sides of the split rather than one slot landing entirely in test.
    split = {}
    for position, episode in enumerate(episodes):
        split[episode.name] = "test" if position % test_every == 0 else "train"

    buckets: dict[str, dict[str, list]] = {
        "train": {"depth": [], "target": [], "episodes": []},
        "test": {"depth": [], "target": [], "episodes": []},
    }
    for episode in episodes:
        depths, targets = episode_payload(episode, height, width, label)
        bucket = buckets[split[episode.name]]
        bucket["episodes"].append(
            {"episode_id": episode.name, "count": int(len(targets))})
        bucket["depth"].append(depths)
        bucket["target"].append(targets)
        print(f"  cached {episode.name} ({len(targets)} frames)", flush=True)

    index = {"schema": SCHEMAS[label], "label": label,
             "size_hw": [height, width], "splits": {}}
    for name, bucket in buckets.items():
        depth = np.concatenate(bucket["depth"])
        target = np.concatenate(bucket["target"])
        np.save(cache_dir / f"{name}_depth_u16.npy", depth)
        np.save(cache_dir / f"{name}_targets.npy", target)
        index["splits"][name] = {
            "frames": int(len(target)),
            "episodes": bucket["episodes"],
        }
    index_path.write_text(json.dumps(index, indent=1), encoding="utf-8")
    return index


def load_split(cache_dir: Path, name: str):
    return (np.load(cache_dir / f"{name}_depth_u16.npy", mmap_mode="r"),
            np.load(cache_dir / f"{name}_targets.npy"))


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------


def batch_to_model(depths, log_p1, log_p99) -> torch.Tensor:
    metres = np.asarray(depths).astype(np.float32) / 1000.0
    return torch.from_numpy(to_model_channels(metres, log_p1, log_p99))


def evaluate(model, depths, scale, device, log_p1, log_p99, batch=256):
    model.eval()
    output = []
    with torch.no_grad():
        for start in range(0, len(depths), batch):
            chunk = batch_to_model(
                depths[start:start + batch], log_p1, log_p99).to(device)
            output.append((model(chunk).cpu() * scale).numpy())
    model.train()
    return np.concatenate(output)


def metrics_of(prediction, target) -> dict:
    error = prediction - target
    return {
        "e_lat_rmse_mm": float(np.sqrt((error[:, 0] ** 2).mean()) * 1000),
        "e_lat_p95_mm": float(np.percentile(np.abs(error[:, 0]), 95) * 1000),
        "e_yaw_rmse_deg": float(math.degrees(np.sqrt((error[:, 1] ** 2).mean()))),
        "e_yaw_p95_deg": float(
            math.degrees(np.percentile(np.abs(error[:, 1]), 95))),
        "e_long_rmse_mm": float(np.sqrt((error[:, 2] ** 2).mean()) * 1000),
        "e_long_p95_mm": float(
            np.percentile(np.abs(error[:, 2]), 95) * 1000),
        "frames": int(len(target)),
    }


def depth_percentiles(depths, sample=4000, seed=0) -> tuple[float, float]:
    """log1p percentiles over this dataset's depth distribution."""
    rng = np.random.default_rng(seed)
    index = np.sort(rng.choice(len(depths), min(sample, len(depths)),
                               replace=False))
    metres = np.asarray(depths[index]).astype(np.float32) / 1000.0
    valid = np.log1p(metres[metres > 0])
    return float(np.percentile(valid, 1)), float(np.percentile(valid, 99))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--label", choices=("place", "pickup"), default="place")
    parser.add_argument("--episodes", type=Path, nargs="*", default=None,
                        help="one or more episode roots; mixed in one cache")
    parser.add_argument("--cache-dir", type=Path, default=HERE / "place_cache")
    parser.add_argument("--init-from", type=Path, default=None,
                        help="checkpoint to fine-tune from (the pickup head)")
    parser.add_argument("--height", type=int, default=160)
    parser.add_argument("--width", type=int, default=288)
    parser.add_argument("--test-every", type=int, default=6)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cache-only", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    episode_roots = [Path(p) for p in (args.episodes or
                                       [DEFAULT_EPISODES[args.label]])]

    index = build_cache(args.cache_dir, args.height, args.width,
                        args.test_every, episode_roots, args.label)
    print(json.dumps({name: split["frames"]
                      for name, split in index["splits"].items()}), flush=True)
    if args.cache_only:
        return 0

    train_depth, train_target = load_split(args.cache_dir, "train")
    test_depth, test_target = load_split(args.cache_dir, "test")

    log_p1, log_p99 = depth_percentiles(train_depth, seed=args.seed)
    print(f"{args.label} log percentiles: p1={log_p1:.6f} p99={log_p99:.6f}",
          flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    model = GeometryProbe("spatial_softmax", in_channels=2, outputs=3).to(device)

    initialised_from = None
    if args.init_from is not None:
        blob = torch.load(str(args.init_from), map_location="cpu",
                          weights_only=False)
        model.load_state_dict(blob["model_state"])
        model.to(device)
        initialised_from = {
            "path": str(args.init_from),
            "schema": blob.get("schema"),
            "metrics": {k: float(v) for k, v in blob.get("metrics", {}).items()},
        }
        print(f"initialised from {args.init_from}", flush=True)
    # Fine-tuning wants a gentler schedule than training from scratch; stated
    # here rather than left to the caller so the two runs stay comparable.
    learning_rate = args.learning_rate or (
        3e-4 if args.init_from is not None else 1e-3)

    scale = torch.from_numpy(
        np.abs(train_target).max(axis=0)).clamp_min(1e-6)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate,
                                  weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=learning_rate, total_steps=args.steps, pct_start=0.05)

    rng = np.random.default_rng(args.seed)
    history = []
    best = math.inf
    started = time.perf_counter()
    model.train()
    for step in range(1, args.steps + 1):
        pick = np.sort(rng.integers(0, len(train_depth), args.batch_size))
        batch_x = batch_to_model(train_depth[pick], log_p1, log_p99).to(device)
        batch_y = (torch.from_numpy(train_target[pick]) / scale).to(device)
        loss = F.smooth_l1_loss(model(batch_x), batch_y, beta=0.02)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()

        if step % args.eval_every == 0 or step == args.steps:
            prediction = evaluate(model, test_depth, scale, device,
                                  log_p1, log_p99)
            metrics = metrics_of(prediction, test_target)
            metrics["step"] = step
            history.append(metrics)
            print(f"  [eval {step}] e_lat {metrics['e_lat_rmse_mm']:.2f} mm | "
                  f"e_yaw {metrics['e_yaw_rmse_deg']:.3f} deg | "
                  f"e_long {metrics['e_long_rmse_mm']:.2f} mm "
                  f"({time.perf_counter() - started:.0f}s)", flush=True)
            # Same selection score as the pickup head: cross-track dominates
            # and 20 mm/deg puts yaw on a comparable footing.
            score = metrics["e_lat_rmse_mm"] + 20.0 * metrics["e_yaw_rmse_deg"]
            if score < best:
                best = score
                torch.save({
                    "schema": SCHEMAS[args.label],
                    "model_state": model.state_dict(),
                    "target_names": list(TARGET_NAMES),
                    "target_scale": scale.numpy(),
                    "architecture": {"head": "spatial_softmax",
                                     "in_channels": 2, "outputs": 3},
                    "input": {
                        "modality": "ego_metric_depth_only",
                        "height": args.height,
                        "width": args.width,
                        "log_p1": log_p1,
                        "log_p99": log_p99,
                        "resize": "PIL BOX (area) on metres, then log1p p1/p99",
                    },
                    "metrics": metrics,
                    "step": step,
                    "seed": args.seed,
                    "parameters": sum(p.numel() for p in model.parameters()),
                    "initialised_from": initialised_from,
                    "reference_frame": REFERENCE_FRAMES[args.label],
                    "label": args.label,
                    "episodes_dir": [str(p) for p in episode_roots],
                }, str(args.out_dir / f"{args.label}_head_best.pt"))

    (args.out_dir / "history.json").write_text(
        json.dumps({"history": history,
                    "best": min(history, key=lambda row: row["e_lat_rmse_mm"]),
                    "initialised_from": initialised_from,
                    "learning_rate": learning_rate,
                    "log_p1": log_p1, "log_p99": log_p99}, indent=1),
        encoding="utf-8")
    print(json.dumps(min(history, key=lambda row: row["e_lat_rmse_mm"]),
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

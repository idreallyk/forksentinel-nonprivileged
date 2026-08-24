"""Behaviour-clone the skill selector from successful runs.

Every completed 18-skill episode contributes one (observation -> skill)
sequence: the observation is each skill's recorded start state (pose from
the trace, load sensor), exactly what the runtime policy sees.  Splitting is
by episode, never by step, so validation measures whole held-out runs.

    python train_skill_selector.py [--epochs 300] [--out skill_selector_dt.pt]
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
from torch import nn

from skill_selector import (
    N_ACTIONS, ROLES, START_ACTION, SkillSelectorDT, encode_observation,
    save_checkpoint,
)

HERE = Path(__file__).resolve().parent

_EXPECTED_NAMES = (
    "nav_to_pose", "align_to_pose", "set_fork_height", "dock_linear",
    "acquire_cargo", "reverse_distance", "turn_to_heading",
    "reverse_line_to", "verify_cargo", "turn_to_heading", "nav_to_pose",
    "align_to_pose", "dock_linear", "release_cargo", "reverse_distance",
    "set_fork_height", "settle", "verify_delivery",
)


def load_episodes() -> list[dict]:
    episodes = []
    for meta_path in sorted((HERE / "runs").glob("*/meta.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if meta.get("status") != "success":
            continue
        trace = (meta.get("atomic_skills") or {}).get("trace") or []
        if tuple(row["name"] for row in trace) != _EXPECTED_NAMES:
            continue
        task = meta.get("task") or {}
        src = (task.get("source_slot") or {}).get("world_xy")
        dst = (task.get("target_slot") or {}).get("world_xy")
        if not src or not dst:
            continue
        steps = []
        for row in trace:
            start = row["start_pose"]
            steps.append({
                "x": float(start["x"]),
                "y": float(start["y"]),
                "heading": float(start["heading"]),
                "cargo": bool(row["cargo_attached_before"]),
            })
        episodes.append({
            "run": meta_path.parent.name,
            "src": [float(src[0]), float(src[1])],
            "dst": [float(dst[0]), float(dst[1])],
            "steps": steps,
        })
    return episodes


def tensorise(episodes: list[dict], noise_xy: float = 0.0,
              noise_yaw: float = 0.0,
              generator: random.Random | None = None):
    rng = generator or random.Random(0)
    observations, previous, targets = [], [], []
    for episode in episodes:
        obs_seq, prev_seq, target_seq = [], [], []
        for index, step in enumerate(episode["steps"]):
            x = step["x"] + rng.gauss(0.0, noise_xy)
            y = step["y"] + rng.gauss(0.0, noise_xy)
            heading = step["heading"] + rng.gauss(0.0, noise_yaw)
            obs_seq.append(encode_observation(
                x, y, heading, step["cargo"], episode["src"], episode["dst"]))
            prev_seq.append(START_ACTION if index == 0 else index - 1)
            target_seq.append(index)
        observations.append(obs_seq)
        previous.append(prev_seq)
        targets.append(target_seq)
    return (torch.tensor(observations, dtype=torch.float32),
            torch.tensor(previous, dtype=torch.long),
            torch.tensor(targets, dtype=torch.long))


def accuracy(model: SkillSelectorDT, observations, previous, targets) -> float:
    with torch.no_grad():
        logits = model(observations, previous)
        predicted = logits.argmax(dim=-1)
        return float((predicted == targets).float().mean().item())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--noise-xy", type=float, default=0.05)
    parser.add_argument("--noise-yaw-deg", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="skill_selector_dt.pt")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    episodes = load_episodes()
    if len(episodes) < 10:
        raise SystemExit(f"only {len(episodes)} usable episodes; need more")
    rng.shuffle(episodes)
    n_val = max(2, int(len(episodes) * args.val_fraction))
    val_episodes = episodes[:n_val]
    train_episodes = episodes[n_val:]
    print(f"episodes: {len(train_episodes)} train / {len(val_episodes)} val "
          f"({len(train_episodes) * len(ROLES)} / "
          f"{len(val_episodes) * len(ROLES)} decisions)")

    model = SkillSelectorDT()
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    noise_yaw = math.radians(args.noise_yaw_deg)

    val_obs, val_prev, val_target = tensorise(val_episodes)
    best_val = 0.0
    for epoch in range(args.epochs):
        model.train()
        obs, prev, target = tensorise(
            train_episodes, noise_xy=args.noise_xy, noise_yaw=noise_yaw,
            generator=random.Random(args.seed * 1000 + epoch))
        logits = model(obs, prev)
        loss = loss_fn(logits.reshape(-1, N_ACTIONS), target.reshape(-1))
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        if (epoch + 1) % 25 == 0 or epoch == args.epochs - 1:
            model.eval()
            train_acc = accuracy(model, obs, prev, target)
            val_acc = accuracy(model, val_obs, val_prev, val_target)
            best_val = max(best_val, val_acc)
            print(f"epoch {epoch + 1:4d}  loss {loss.item():.4f}  "
                  f"train {train_acc:.4f}  val {val_acc:.4f}")

    model.eval()
    report = {
        "train_episodes": len(train_episodes),
        "val_episodes": len(val_episodes),
        "train_accuracy": accuracy(model, obs, prev, target),
        "val_accuracy": accuracy(model, val_obs, val_prev, val_target),
        "val_runs": [episode["run"] for episode in val_episodes],
    }
    save_checkpoint(args.out, model,
                    config={"d_model": 64, "n_layers": 2, "n_heads": 4},
                    report=report)
    print(f"saved {args.out}: val accuracy {report['val_accuracy']:.4f} "
          f"over {report['val_episodes']} held-out runs")
    if report["val_accuracy"] < 1.0:
        raise SystemExit("held-out accuracy below 100%; do not deploy")


if __name__ == "__main__":
    main()

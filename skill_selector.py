"""Decision-Transformer-style skill selector.

A small causal transformer over the episode history.  Each step's token is
the sum of an observation embedding and an embedding of the previous action;
the head classifies the next skill out of the fixed 18-role vocabulary.
Return-to-go is omitted on purpose: training data is successful episodes
only, so the return is a constant and carries no information.

The observation is slot-relative so the same weights can generalise to other
slot pairs once such data exists: position enters only as offsets from the
source and destination slots, never as absolute warehouse coordinates.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import torch
from torch import nn

SCHEMA = "forksentinel_skill_selector_dt_v1"

ROLES = (
    "nav_pickup", "align_pickup", "fork_pickup", "dock_pickup",
    "acquire", "reverse_pickup", "turn_north", "reverse_transit",
    "verify_cargo", "turn_east", "nav_place", "align_place",
    "dock_place", "release", "reverse_place", "fork_restore",
    "settle", "verify_delivery",
)
N_ACTIONS = len(ROLES)
START_ACTION = N_ACTIONS          # "no previous skill" token
OBS_DIM = 7
POSITION_SCALE_M = 10.0
MAX_LEN = 32


def encode_observation(x: float, y: float, heading: float, cargo: bool,
                       src_xy, dst_xy) -> list[float]:
    return [
        (x - float(src_xy[0])) / POSITION_SCALE_M,
        (y - float(src_xy[1])) / POSITION_SCALE_M,
        (x - float(dst_xy[0])) / POSITION_SCALE_M,
        (y - float(dst_xy[1])) / POSITION_SCALE_M,
        math.cos(heading),
        math.sin(heading),
        1.0 if cargo else 0.0,
    ]


class SkillSelectorDT(nn.Module):
    def __init__(self, d_model: int = 64, n_layers: int = 2,
                 n_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.obs_embed = nn.Linear(OBS_DIM, d_model)
        self.action_embed = nn.Embedding(N_ACTIONS + 1, d_model)
        self.position_embed = nn.Embedding(MAX_LEN, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, N_ACTIONS)

    def forward(self, observations: torch.Tensor,
                previous_actions: torch.Tensor) -> torch.Tensor:
        """[B, T, OBS_DIM] + [B, T] int -> [B, T, N_ACTIONS] logits."""
        _batch, length, _dim = observations.shape
        positions = torch.arange(length, device=observations.device)
        tokens = (self.obs_embed(observations)
                  + self.action_embed(previous_actions)
                  + self.position_embed(positions)[None, :, :])
        mask = nn.Transformer.generate_square_subsequent_mask(
            length, device=observations.device)
        encoded = self.encoder(tokens, mask=mask, is_causal=True)
        return self.head(encoded)


def save_checkpoint(path: str | Path, model: SkillSelectorDT,
                    config: dict, report: dict) -> None:
    torch.save({
        "schema": SCHEMA,
        "roles": list(ROLES),
        "obs_dim": OBS_DIM,
        "position_scale_m": POSITION_SCALE_M,
        "config": dict(config),
        "report": dict(report),
        "state_dict": model.state_dict(),
    }, str(path))


def load_checkpoint(path: str | Path) -> tuple[SkillSelectorDT, dict]:
    payload = torch.load(str(path), map_location="cpu", weights_only=False)
    if payload.get("schema") != SCHEMA:
        raise RuntimeError(
            f"skill selector schema mismatch: {payload.get('schema')}")
    if tuple(payload.get("roles", ())) != ROLES:
        raise RuntimeError("skill selector role vocabulary drifted")
    config = payload.get("config") or {}
    model = SkillSelectorDT(
        d_model=int(config.get("d_model", 64)),
        n_layers=int(config.get("n_layers", 2)),
        n_heads=int(config.get("n_heads", 4)),
        dropout=0.0,
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload


class SequentialSelector:
    """Stateful wrapper: feed one observation at a time, get one role back."""

    def __init__(self, checkpoint: str | Path) -> None:
        self.model, self.payload = load_checkpoint(checkpoint)
        self.observations: list[list[float]] = []
        self.previous: list[int] = []

    def reset(self) -> None:
        self.observations.clear()
        self.previous.clear()

    @torch.no_grad()
    def step(self, observation: list[float],
             last_action: Optional[int]) -> tuple[int, list[float]]:
        if len(self.observations) >= MAX_LEN:
            raise RuntimeError("selector history exceeded MAX_LEN")
        self.observations.append(list(observation))
        self.previous.append(START_ACTION if last_action is None
                             else int(last_action))
        obs = torch.tensor([self.observations], dtype=torch.float32)
        prev = torch.tensor([self.previous], dtype=torch.long)
        logits = self.model(obs, prev)[0, -1]
        return int(logits.argmax().item()), logits.tolist()

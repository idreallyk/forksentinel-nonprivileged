"""Run the trained depth pose head on live ego depth during docking.

Docking is the one step the lidar cannot serve.  Approaching a rack the truck
faces across the aisle, so the cross-track error that decides whether the tines
enter the pockets lies along the aisle -- the axis scan matching cannot resolve
(0.10 m of along-aisle offset costs under 1% of match score, and 2.0 m partly
re-aligns on the rack bay pitch).  The depth head resolves exactly that, to
2.17 mm RMSE, because it looks straight at the pallet.

The inference contract is taken from the checkpoint rather than restated here,
so a retrained head cannot silently disagree with this file.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

# The network definition lives with the trainer that produced the weights, so
# the architecture cannot drift away from the checkpoint.
KIT_DIR = Path(os.environ.get(
    "FORKSENTINEL_ABLATION_KIT",
    str(Path(__file__).resolve().parent.parent / "ForkSentinel_P0_ablation_kit"),
))
if str(KIT_DIR) not in sys.path:
    sys.path.insert(0, str(KIT_DIR))


class DepthPoseHead:
    """depth -> (e_lat, e_yaw, e_long), in the frame the trainer used."""

    # The pickup and placement heads differ only in which frame their targets
    # are expressed in; the input contract and architecture are identical, so
    # one loader serves both rather than two that can drift apart.
    SCHEMAS = ("forksentinel_depth_pose_head_v1",
               "forksentinel_place_pose_head_v1")

    def __init__(self, checkpoint: str | Path, device: str = "cpu",
                 expected_schema: str | None = None) -> None:
        import torch

        from depth_geometry_probe import GeometryProbe

        self.torch = torch
        blob = torch.load(str(checkpoint), map_location=device,
                          weights_only=False)
        schema = blob.get("schema")
        allowed = (expected_schema,) if expected_schema else self.SCHEMAS
        if schema not in allowed:
            raise RuntimeError(
                f"unexpected pose head schema: {schema!r}, want one of {allowed}")
        self.schema = schema

        spec = blob["input"]
        if spec.get("modality") != "ego_metric_depth_only":
            raise RuntimeError(f"unexpected modality: {spec.get('modality')!r}")
        self.height = int(spec["height"])
        self.width = int(spec["width"])
        self.log_p1 = float(spec["log_p1"])
        self.log_p99 = float(spec["log_p99"])
        self.target_names = list(blob["target_names"])

        self.model = GeometryProbe(head="spatial_softmax", in_channels=2,
                                   outputs=len(self.target_names))
        self.model.load_state_dict(blob["model_state"])
        self.model.eval()
        # Stored as numpy in this checkpoint, so convert rather than assume.
        self.device = torch.device(device)
        self.scale = torch.as_tensor(
            np.asarray(blob["target_scale"], dtype=np.float32)).to(self.device)
        self.model.to(self.device)
        self.metrics = blob.get("metrics", {})
        self.calls = 0

    def _to_channels(self, depth_m: np.ndarray) -> np.ndarray:
        """Same transform the trainer applied, including the area resize."""
        from PIL import Image

        from depth_geometry_probe import to_model_channels

        if depth_m.shape != (self.height, self.width):
            # BOX is area-averaging, which is what the cache used; bilinear on
            # metric depth would invent surfaces across depth discontinuities.
            resized = Image.fromarray(
                depth_m.astype(np.float32), mode="F"
            ).resize((self.width, self.height), Image.BOX)
            depth_m = np.asarray(resized, dtype=np.float32)
        return to_model_channels(depth_m[None, ...], self.log_p1, self.log_p99)

    def predict(self, depth_m: np.ndarray) -> Optional[dict[str, float]]:
        """Predict from one metric-depth frame; None if the frame is unusable."""
        depth_m = np.asarray(depth_m, dtype=np.float32)
        if depth_m.size == 0 or not np.isfinite(depth_m).any():
            return None
        if (depth_m > 0).mean() < 0.05:
            # Almost nothing in view: the pallet is not there to be measured.
            return None

        channels = self._to_channels(depth_m)
        with self.torch.no_grad():
            tensor = self.torch.from_numpy(channels).to(self.device)
            raw = self.model(tensor) * self.scale
        values = raw.squeeze(0).cpu().numpy().astype(float)
        self.calls += 1
        return {name: float(value)
                for name, value in zip(self.target_names, values)}

    def report(self) -> dict[str, Any]:
        return {
            "checkpoint_metrics": {
                key: round(float(value), 4)
                for key, value in self.metrics.items()
            },
            "calls": self.calls,
            "resolution_hw": [self.height, self.width],
            "targets": self.target_names,
        }

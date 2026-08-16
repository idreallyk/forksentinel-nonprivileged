"""Check the exported head under Isaac Sim's own Python before a full run.

A 12-minute simulation is a slow way to discover a version mismatch.  This
loads the head exactly as the docking controller will and re-scores the frozen
test split, so a disagreement with the training environment shows up in
seconds and is attributable to the environment rather than to the closed loop.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "ForkSentinel_P0_ablation_kit" / "cache"


def main() -> None:
    from depth_pose_head import DepthPoseHead

    head = DepthPoseHead(HERE / "pose_head_isaac.pt")
    depth_u16 = np.load(CACHE / "id_test_depth_u16.npy", mmap_mode="r")
    targets = np.load(CACHE / "id_test_targets.npy")

    # A stride keeps this to seconds; the split is ordered by episode, so an
    # even stride still covers every configuration.
    stride = 37
    index = np.arange(0, depth_u16.shape[0], stride)
    predictions = np.empty((index.size, 3), dtype=np.float64)
    for row, frame in enumerate(index):
        estimate = head.predict(
            np.asarray(depth_u16[frame], dtype=np.float32) / 1000.0)
        predictions[row] = [estimate["e_lat_m"], estimate["e_yaw_rad"],
                            estimate["e_long_m"]]

    truth = targets[index]
    error = predictions - truth
    report = {
        "frames_scored": int(index.size),
        "e_lat_rmse_mm": round(float(np.sqrt((error[:, 0] ** 2).mean())) * 1e3, 4),
        "e_lat_p95_mm": round(
            float(np.percentile(np.abs(error[:, 0]), 95)) * 1e3, 4),
        "e_yaw_rmse_deg": round(
            math.degrees(float(np.sqrt((error[:, 1] ** 2).mean()))), 5),
        "e_long_rmse_mm": round(float(np.sqrt((error[:, 2] ** 2).mean())) * 1e3, 4),
        "checkpoint_metrics": head.report()["checkpoint_metrics"],
        "export": {k: v for k, v in
                   head.torch.load(str(HERE / "pose_head_isaac.pt"),
                                   map_location="cpu",
                                   weights_only=False)["export"].items()
                   if k != "reason"},
    }
    print(json.dumps(report, indent=2))

    # The checkpoint's own e_lat RMSE is 2.170 mm over the full split.  A strided
    # re-score should land within a few tenths of a millimetre; anything further
    # means the environment changed the numbers, not the sampling.
    if report["e_lat_rmse_mm"] > 3.0:
        raise SystemExit(
            f"e_lat RMSE {report['e_lat_rmse_mm']} mm under Isaac's Python is "
            "not consistent with the checkpoint's 2.170 mm")


if __name__ == "__main__":
    main()

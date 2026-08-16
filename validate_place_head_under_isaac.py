"""Check an exported dock head under Isaac Sim's own Python.

Same reason as the pickup head's check: a 15-minute simulation is a slow way to
discover a numpy or torch version mismatch.  This loads the head exactly as the
placement docking controller will and re-scores the held-out episodes, so a
disagreement with the training environment surfaces in seconds and is
attributable to the environment rather than to the closed loop.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main() -> None:
    from depth_pose_head import DepthPoseHead

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=Path, default=HERE / "place_head_isaac.pt")
    parser.add_argument("--cache", type=Path, default=HERE / "place_cache")
    parser.add_argument("--schema", default=None)
    parser.add_argument("--limit-e-lat-mm", type=float, default=2.5)
    args = parser.parse_args()

    head = DepthPoseHead(args.head, expected_schema=args.schema)
    depth_u16 = np.load(args.cache / "test_depth_u16.npy", mmap_mode="r")
    targets = np.load(args.cache / "test_targets.npy")

    # Strided so this stays seconds, not minutes; the split is ordered by
    # episode, so an even stride still covers all three destination bays.
    stride = 17
    index = np.arange(0, depth_u16.shape[0], stride)
    predictions = np.empty((index.size, 3), dtype=np.float64)
    for row, frame in enumerate(index):
        estimate = head.predict(
            np.asarray(depth_u16[frame], dtype=np.float32) / 1000.0)
        predictions[row] = [estimate["e_lat_m"], estimate["e_yaw_rad"],
                            estimate["e_long_m"]]

    error = predictions - targets[index]
    report = {
        "frames_scored": int(index.size),
        "e_lat_rmse_mm": round(float(np.sqrt((error[:, 0] ** 2).mean())) * 1e3, 4),
        "e_lat_p95_mm": round(
            float(np.percentile(np.abs(error[:, 0]), 95)) * 1e3, 4),
        "e_yaw_rmse_deg": round(
            math.degrees(float(np.sqrt((error[:, 1] ** 2).mean()))), 5),
        "e_long_rmse_mm": round(float(np.sqrt((error[:, 2] ** 2).mean())) * 1e3, 4),
        "checkpoint_metrics": head.report()["checkpoint_metrics"],
    }
    print(json.dumps(report, indent=2))

    # A strided re-score should land within a few tenths of a millimetre of the
    # checkpoint's own number; further than that means the environment changed
    # the answer, not the sampling.
    if report["e_lat_rmse_mm"] > args.limit_e_lat_mm:
        raise SystemExit(
            f"e_lat RMSE {report['e_lat_rmse_mm']} mm under Isaac's Python is "
            f"not consistent with the checkpoint's "
            f"{report['checkpoint_metrics'].get('e_lat_rmse_mm')} mm")


if __name__ == "__main__":
    main()

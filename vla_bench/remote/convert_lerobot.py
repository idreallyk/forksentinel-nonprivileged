"""Convert the forklift_dock package to a LeRobot dataset for openpi/pi0.5.

Run inside the openpi environment::

    export HF_LEROBOT_HOME=/root/autodl-tmp/lerobot
    uv run python vla_bench/remote/convert_lerobot.py \
        --package /root/autodl-tmp/forklift_insert_v1

Only the *train* split is converted: openpi has no validation consumer, and the
comparison protocol trains both models on exactly the same train frames (the
val split is used on the OFT side for monitoring only, never for gradients).
"""

import argparse
import io
import json
import os
import shutil

import numpy as np
from PIL import Image

try:
    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset
except ImportError:  # newer lerobot layouts
    from lerobot.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset

REPO_NAME = "local/forklift_dock"


def main(package: str, *, repo_id: str = REPO_NAME, splits: str = "train") -> None:
    with io.open(os.path.join(package, "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)

    output_path = HF_LEROBOT_HOME / repo_id
    if output_path.exists():
        print(f"removing existing dataset at {output_path}")
        shutil.rmtree(output_path)

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        robot_type="forklift",
        fps=manifest["fps"],
        features={
            "image": {
                "dtype": "image",
                "shape": (256, 256, 3),
                "names": ["height", "width", "channel"],
            },
            "state": {
                "dtype": "float32",
                "shape": (3,),
                "names": ["state"],
            },
            "actions": {
                "dtype": "float32",
                "shape": (3,),
                "names": ["actions"],
            },
        },
        image_writer_threads=8,
        image_writer_processes=4,
    )

    segment_ids = []
    for split in splits.split(","):
        segment_ids.extend(manifest["splits"][split.strip()])

    for count, segment_id in enumerate(segment_ids, 1):
        meta = manifest["segments"][segment_id]
        instruction = meta["instruction"]
        with io.open(os.path.join(package, "segments", f"{segment_id}.jsonl"),
                     encoding="utf-8") as f:
            for line in f:
                frame = json.loads(line)
                with Image.open(os.path.join(package, frame["image"])) as im:
                    image = np.asarray(im.convert("RGB"), dtype=np.uint8)
                dataset.add_frame({
                    "image": image,
                    "state": np.asarray(frame["state"], dtype=np.float32),
                    "actions": np.asarray(frame["action"], dtype=np.float32),
                    "task": instruction,
                })
        dataset.save_episode()
        if count % 25 == 0:
            print(f"  converted {count}/{len(segment_ids)} segments")

    print(f"done: {len(segment_ids)} segments -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True)
    parser.add_argument("--repo-id", default=REPO_NAME)
    parser.add_argument("--splits", default="train")
    args = parser.parse_args()
    main(args.package, repo_id=args.repo_id, splits=args.splits)

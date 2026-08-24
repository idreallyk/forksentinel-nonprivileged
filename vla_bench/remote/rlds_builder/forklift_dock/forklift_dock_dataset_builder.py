"""TFDS builder for the forklift_dock RLDS dataset (OpenVLA-OFT input format).

Build on the training machine (OFT conda env, which already has tensorflow +
tensorflow_datasets)::

    export FORKLIFT_DOCK_DATA=/root/autodl-tmp/forklift_insert_v1
    cd vla_bench/remote/rlds_builder/forklift_dock
    tfds build --data_dir ~/tensorflow_datasets

The package directory is the output of vla_bench/extract_align_insert.py
(manifest.json + segments/*.jsonl + images/ at 256x256).  Episodes =
align_insert_lift successes; splits follow the manifest's seed-level
train/val split, so both models train on exactly the same frames.
"""

import io
import json
import os

import numpy as np
import tensorflow_datasets as tfds
from PIL import Image


def _package_root() -> str:
    root = os.environ.get("FORKLIFT_DOCK_DATA")
    if not root or not os.path.isdir(root):
        raise RuntimeError(
            "set FORKLIFT_DOCK_DATA to the extracted forklift_insert_v1 package dir")
    return root


class ForkliftDock(tfds.core.GeneratorBasedBuilder):
    """Forklift align_insert_lift episodes (ego RGB + 3-dim proprio/action)."""

    VERSION = tfds.core.Version("1.1.0")
    RELEASE_NOTES = {
        "1.0.0": "dock_linear slices from atomic runs.",
        "1.1.0": "382 successful VLA-v3 align_insert_lift episodes.",
    }

    def _info(self) -> tfds.core.DatasetInfo:
        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict({
                "steps": tfds.features.Dataset({
                    "observation": tfds.features.FeaturesDict({
                        "image": tfds.features.Image(
                            shape=(256, 256, 3), dtype=np.uint8,
                            encoding_format="jpeg",
                            doc="Ego (fork-mounted) RGB, squashed 848x480 -> 256x256."),
                        "state": tfds.features.Tensor(
                            shape=(3,), dtype=np.float32,
                            doc="[fork_height_m, steering_angle_rad, actual_forward_velocity_mps]"),
                    }),
                    "action": tfds.features.Tensor(
                        shape=(3,), dtype=np.float32,
                        doc="[v_m_s, steer_rad, fork_vertical_velocity_mps]"),
                    "discount": tfds.features.Scalar(dtype=np.float32),
                    "reward": tfds.features.Scalar(dtype=np.float32),
                    "is_first": tfds.features.Scalar(dtype=np.bool_),
                    "is_last": tfds.features.Scalar(dtype=np.bool_),
                    "is_terminal": tfds.features.Scalar(dtype=np.bool_),
                    "language_instruction": tfds.features.Text(),
                }),
                "episode_metadata": tfds.features.FeaturesDict({
                    "file_path": tfds.features.Text(),
                    "segment_id": tfds.features.Text(),
                    "segment_type": tfds.features.Text(),
                }),
            }))

    def _split_generators(self, dl_manager):
        root = _package_root()
        with io.open(os.path.join(root, "manifest.json"), encoding="utf-8") as f:
            manifest = json.load(f)
        return {
            "train": self._generate_examples(root, manifest, manifest["splits"]["train"]),
            "val": self._generate_examples(root, manifest, manifest["splits"]["val"]),
        }

    def _generate_examples(self, root, manifest, segment_ids):
        for segment_id in segment_ids:
            meta = manifest["segments"][segment_id]
            instruction = meta["instruction"]
            path = os.path.join(root, "segments", f"{segment_id}.jsonl")
            with io.open(path, encoding="utf-8") as f:
                frames = [json.loads(line) for line in f]
            steps = []
            n = len(frames)
            for i, frame in enumerate(frames):
                with Image.open(os.path.join(root, frame["image"])) as im:
                    image = np.asarray(im.convert("RGB"), dtype=np.uint8)
                steps.append({
                    "observation": {
                        "image": image,
                        "state": np.asarray(frame["state"], dtype=np.float32),
                    },
                    "action": np.asarray(frame["action"], dtype=np.float32),
                    "discount": np.float32(1.0),
                    "reward": np.float32(1.0 if i == n - 1 else 0.0),
                    "is_first": i == 0,
                    "is_last": i == n - 1,
                    "is_terminal": i == n - 1,
                    "language_instruction": instruction,
                })
            yield segment_id, {
                "steps": steps,
                "episode_metadata": {
                    "file_path": path,
                    "segment_id": segment_id,
                    "segment_type": meta["type"],
                },
            }

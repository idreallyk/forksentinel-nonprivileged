"""Input/output transforms for the ForkSentinel forklift dock task.

Drop into ``<openpi>/src/openpi/policies/forklift_policy.py`` (done by
apply_openpi_patches.py).  Mirrors libero_policy.py: single ego camera mapped to
``base_0_rgb``, wrist slots zero-padded and masked out, 3-dim state/actions
padded to the model dimension by the standard model transforms.
"""

import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


def make_forklift_example() -> dict:
    """Random input example, used by norm-stats / sanity tooling."""
    return {
        "observation/image": np.random.randint(256, size=(256, 256, 3), dtype=np.uint8),
        "observation/state": np.random.rand(3),
        "prompt": "Drive forward and insert the fork tines into the pallet pockets.",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class ForkliftInputs(transforms.DataTransformFn):
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        base_image = _parse_image(data["observation/image"])
        zeros = np.zeros_like(base_image)
        # Padding-image masks: pi0/pi0.5 mask them out; pi0-FAST keeps them.
        pad_mask = np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_

        inputs = {
            "state": data["observation/state"],
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": zeros,
                "right_wrist_0_rgb": zeros,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": pad_mask,
                "right_wrist_0_rgb": pad_mask,
            },
        }
        if "actions" in data:
            inputs["actions"] = data["actions"]
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


@dataclasses.dataclass(frozen=True)
class ForkliftOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        # Model actions are padded to 32 dims; the forklift uses the first 3.
        return {"actions": np.asarray(data["actions"][..., :3])}

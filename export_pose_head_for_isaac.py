"""Re-serialise the frozen pose head so Isaac Sim's Python can load it.

The checkpoint was pickled under numpy 2.3, which stores arrays through
``numpy._core``.  Isaac Sim ships numpy 1.x, where that module does not exist,
so ``torch.load`` dies in the unpickler before any of our code runs.

Rather than shim the module path -- which would make the run depend on two
numpy versions agreeing about pickle internals -- this writes an equivalent
blob containing only torch tensors and plain Python.  The weights are copied
verbatim and hashed on both sides, so the exported file is provably the same
network and not a re-fit.

The original checkpoint is not modified, and the export lands here rather than
in the delivery package.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DEFAULT_SOURCE = (HERE.parent / "ForkSentinel_P0_ablation_kit" / "pose_head"
                  / "pose_head_best.pt")
DEFAULT_TARGET = HERE / "pose_head_isaac.pt"


def plain(value):
    """numpy -> torch/python, recursively; everything else passes through."""
    if isinstance(value, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(value))
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        converted = [plain(item) for item in value]
        return type(value)(converted) if isinstance(value, tuple) else converted
    return value


def weight_digest(state: dict) -> str:
    """Hash the tensor values themselves, so the check survives re-pickling."""
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.to(torch.float64).numpy().tobytes())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    args = parser.parse_args()
    SOURCE, TARGET = args.source.resolve(), args.target.resolve()

    blob = torch.load(str(SOURCE), map_location="cpu", weights_only=False)
    source_weights = weight_digest(blob["model_state"])

    exported = plain(blob)
    exported["export"] = {
        "source": str(SOURCE),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "source_weight_sha256": source_weights,
        "reason": "numpy 2.x pickle is unreadable under Isaac Sim's numpy 1.x",
    }
    torch.save(exported, str(TARGET))

    check = torch.load(str(TARGET), map_location="cpu", weights_only=False)
    if weight_digest(check["model_state"]) != source_weights:
        raise RuntimeError("exported weights do not match the source")
    leftover = [key for key, value in check.items()
                if isinstance(value, (np.ndarray, np.generic))]
    if leftover:
        raise RuntimeError(f"numpy objects survived the export: {leftover}")

    print(json.dumps({
        "target": str(TARGET),
        "target_sha256": hashlib.sha256(TARGET.read_bytes()).hexdigest(),
        "weight_sha256": source_weights,
        "keys": sorted(check),
        "metrics": {k: round(float(v), 5)
                    for k, v in check.get("metrics", {}).items()},
    }, indent=2))


if __name__ == "__main__":
    main()

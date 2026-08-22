"""Register the forklift_dock dataset inside an openvla-oft clone.

Four anchored edits (fails loudly with the manual instructions if an anchor is
missing, e.g. because the repo moved):

1. prismatic/vla/constants.py         -- FORKLIFT constants (chunk 8, action 3,
                                         proprio 3, BOUNDS_Q99) + argv detection
2. .../rlds/oxe/configs.py            -- forklift_dock dataset entry
3. .../rlds/oxe/transforms.py         -- identity standardization transform
4. .../rlds/oxe/materialize.py        -- JOINT_POS action-encoding masks (3-dim,
                                         all absolute, normalize all dims)

Usage::

    python apply_oft_patches.py --oft-root ~/openvla-oft
"""

import argparse
import io
import os
import sys

FORKLIFT_CONSTANTS_BLOCK = '''FORKLIFT_CONSTANTS = {
    "NUM_ACTIONS_CHUNK": 8,
    "ACTION_DIM": 3,
    "PROPRIO_DIM": 3,
    "ACTION_PROPRIO_NORMALIZATION_TYPE": NormalizationType.BOUNDS_Q99,
}

'''

CONFIG_ENTRY = '''    ### ForkSentinel forklift docking (custom)
    "forklift_dock": {
        "image_obs_keys": {"primary": "image", "secondary": None, "wrist": None},
        "depth_obs_keys": {"primary": None, "secondary": None, "wrist": None},
        "state_obs_keys": ["state"],
        "state_encoding": StateEncoding.JOINT,
        "action_encoding": ActionEncoding.JOINT_POS,
    },
'''

TRANSFORM_FN = '''def forklift_dock_dataset_transform(trajectory: Dict[str, Any]) -> Dict[str, Any]:
    # Forklift dock: action is already [v, steer, lift] absolute commands and
    # observation["state"] is already [lift_height, swivel, wheel_vel].
    return trajectory


'''

MATERIALIZE_BRANCH = '''    elif dataset_kwargs["action_encoding"] is ActionEncoding.JOINT_POS:
        # Forklift docking: [v, steer, lift] -- all absolute commands; normalize all dims
        dataset_kwargs["absolute_action_mask"] = [True] * 3
        dataset_kwargs["action_normalization_mask"] = [True] * 3
'''


def edit(path: str, transforms: list) -> None:
    with io.open(path, encoding="utf-8") as f:
        source = f.read()
    for anchor, replacement, description in transforms:
        count = source.count(anchor)
        if count != 1:
            print(f"FAILED: expected 1 occurrence of anchor in {path} "
                  f"(got {count}) for step: {description}")
            print("--- anchor ---")
            print(anchor)
            print("--- intended replacement ---")
            print(replacement)
            sys.exit(1)
        source = source.replace(anchor, replacement, 1)
    with io.open(path, "w", encoding="utf-8") as f:
        f.write(source)
    print(f"patched {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oft-root", required=True)
    args = parser.parse_args()
    root = os.path.expanduser(args.oft_root)

    constants = os.path.join(root, "prismatic", "vla", "constants.py")
    configs = os.path.join(root, "prismatic", "vla", "datasets", "rlds", "oxe", "configs.py")
    transforms = os.path.join(root, "prismatic", "vla", "datasets", "rlds", "oxe", "transforms.py")
    materialize = os.path.join(root, "prismatic", "vla", "datasets", "rlds", "oxe", "materialize.py")
    for path in (constants, configs, transforms, materialize):
        if not os.path.exists(path):
            sys.exit(f"missing file: {path} (is --oft-root an openvla-oft clone?)")

    with io.open(constants, encoding="utf-8") as f:
        if "FORKLIFT_CONSTANTS" in f.read():
            sys.exit("constants.py already patched; aborting to stay idempotent")

    edit(constants, [
        ("def detect_robot_platform():",
         FORKLIFT_CONSTANTS_BLOCK + "def detect_robot_platform():",
         "insert FORKLIFT_CONSTANTS before detect_robot_platform"),
        ('    if "libero" in cmd_args:',
         '    if "forklift" in cmd_args:\n        return "FORKLIFT"\n    elif "libero" in cmd_args:',
         "detect 'forklift' keyword in argv"),
        ('elif ROBOT_PLATFORM == "BRIDGE":',
         'elif ROBOT_PLATFORM == "FORKLIFT":\n    constants = FORKLIFT_CONSTANTS\nelif ROBOT_PLATFORM == "BRIDGE":',
         "select FORKLIFT constants"),
    ])
    edit(configs, [
        ("    ### LIBERO datasets (modified versions)",
         CONFIG_ENTRY + "    ### LIBERO datasets (modified versions)",
         "register forklift_dock dataset config"),
    ])
    edit(transforms, [
        ("def aloha_dataset_transform",
         TRANSFORM_FN + "def aloha_dataset_transform",
         "add forklift_dock standardization transform"),
        ('    "libero_4_task_suites_no_noops": libero_dataset_transform,',
         '    "libero_4_task_suites_no_noops": libero_dataset_transform,\n'
         '    ### ForkSentinel forklift docking (custom)\n'
         '    "forklift_dock": forklift_dock_dataset_transform,',
         "register forklift_dock transform"),
    ])
    edit(materialize, [
        ("ActionEncoding.JOINT_POS_BIMANUAL]",
         "ActionEncoding.JOINT_POS_BIMANUAL, ActionEncoding.JOINT_POS]",
         "allow JOINT_POS action encoding"),
        ('    elif dataset_kwargs["action_encoding"] is ActionEncoding.JOINT_POS_BIMANUAL:',
         MATERIALIZE_BRANCH
         + '    elif dataset_kwargs["action_encoding"] is ActionEncoding.JOINT_POS_BIMANUAL:',
         "add 3-dim JOINT_POS action masks"),
    ])
    print("all openvla-oft patches applied")


if __name__ == "__main__":
    main()

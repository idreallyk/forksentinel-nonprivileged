"""Install the forklift task into an openpi clone.

Copies the two drop-in modules and applies a 2-line anchored patch to
``src/openpi/training/config.py`` so ``pi05_forklift_lora`` /
``pi05_forklift_full`` appear in the config registry.

Usage::

    python apply_openpi_patches.py --openpi-root ~/openpi
"""

import argparse
import io
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def replace_once(path: str, anchor: str, replacement: str, description: str) -> None:
    with io.open(path, encoding="utf-8") as f:
        source = f.read()
    count = source.count(anchor)
    if count != 1:
        print(f"FAILED: expected 1 occurrence of anchor in {path} (got {count}) "
              f"for step: {description}")
        print("--- anchor ---")
        print(anchor)
        print("--- intended replacement ---")
        print(replacement)
        sys.exit(1)
    with io.open(path, "w", encoding="utf-8") as f:
        f.write(source.replace(anchor, replacement, 1))
    print(f"patched {path}: {description}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openpi-root", required=True)
    args = parser.parse_args()
    root = os.path.expanduser(args.openpi_root)

    config_py = os.path.join(root, "src", "openpi", "training", "config.py")
    policies_dir = os.path.join(root, "src", "openpi", "policies")
    misc_dir = os.path.join(root, "src", "openpi", "training", "misc")
    for path in (config_py, policies_dir, misc_dir):
        if not os.path.exists(path):
            sys.exit(f"missing: {path} (is --openpi-root an openpi clone?)")

    shutil.copy2(os.path.join(HERE, "openpi_files", "forklift_policy.py"),
                 os.path.join(policies_dir, "forklift_policy.py"))
    shutil.copy2(os.path.join(HERE, "openpi_files", "forklift_config.py"),
                 os.path.join(misc_dir, "forklift_config.py"))
    print("copied forklift_policy.py and forklift_config.py")

    with io.open(config_py, encoding="utf-8") as f:
        if "forklift_config" in f.read():
            sys.exit("config.py already patched; aborting to stay idempotent")

    replace_once(
        config_py,
        "import openpi.training.misc.polaris_config as polaris_config",
        "import openpi.training.misc.forklift_config as forklift_config\n"
        "import openpi.training.misc.polaris_config as polaris_config",
        "import forklift_config")
    replace_once(
        config_py,
        "    *polaris_config.get_polaris_configs(),",
        "    *polaris_config.get_polaris_configs(),\n"
        "    *forklift_config.get_forklift_configs(),",
        "register forklift configs")
    print("all openpi patches applied")


if __name__ == "__main__":
    main()

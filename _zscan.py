"""Assemble the transformed collector and check the render cadence patch."""
import re

import run_atomic_fulltask as runner

src = runner.transformed_source(
    physical_cargo=True,
    ros2_sensors=False,
    record_lidar=True,
    nonprivileged_nav=True,
    depth_pose_head=runner.DEPTH_POSE_HEAD,
    place_pose_head=runner.PLACE_POSE_HEAD,
    no_truth_gates=True,
)
compile(src, '<transformed>', 'exec')
print('compiles ok')

m = re.search(r'def step\(v=0\.0.*?\n(?:.*\n){14}', src)
print(m.group(0))

for probe in ('will_render = True', 'args.save_every == 0)',
              '_NONPRIV.start()', 'require_live'):
    print(f'{probe:<26} {src.count(probe)}')

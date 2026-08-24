"""Delivered scan rate over the course of a run, in 10 s windows."""
import json
import sys
from pathlib import Path

import numpy as np

names = sys.argv[1:] or ['reval16_8104', 'batch1_seed8104']
for name in names:
    run = Path('runs') / name
    stored = np.load(run / 'lidar_scans.npz')
    ranges, index = stored['ranges'], stored['frame_index']
    times, skills = {}, {}
    with (run / 'frames.jsonl').open(encoding='utf-8') as fp:
        for line in fp:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            times[int(r['idx'])] = float(r['sim_time'])
            skills[int(r['idx'])] = (
                (r.get('atomic_skill') or {}).get('active_skill_id') or '')

    stamped = [k for k, i in enumerate(index) if int(i) in times]
    changed = {k: (not np.array_equal(ranges[a], ranges[b]))
               for k, (a, b) in enumerate(zip(stamped, stamped[1:]))}
    print(f'===== {name}')
    print(f"{'window':>14}{'new scans/s':>13}  skill")
    window, bucket, first_t = 10.0, [], None
    for k, pos in enumerate(stamped[:-1]):
        t = times[int(index[pos])]
        if first_t is None:
            first_t = t
        bucket.append(changed[k])
        if t - first_t >= window:
            print(f'{first_t:>7.0f}-{t:<6.0f}{sum(bucket) / (t - first_t):>13.2f}'
                  f'  {skills[int(index[pos])]}')
            bucket, first_t = [], t

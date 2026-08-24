"""Skill trace and docking summary for a finished run."""
import json
import sys
from pathlib import Path

name = sys.argv[1] if len(sys.argv) > 1 else 'reval17_9033'
m = json.loads((Path('runs') / name / 'meta.json').read_text(encoding='utf-8'))
print(f"{name}: {m.get('status')}   frames={m.get('num_frames')}")

for key in ('depth_docking', 'place_docking', 'nonprivileged_pose',
            'lidar_recording'):
    section = m.get(key) or {}
    flat = {k: v for k, v in section.items()
            if not isinstance(v, (list, dict))}
    print(f'\n{key}: {json.dumps(flat, ensure_ascii=False)[:460]}')
    for sub in ('lowered_at', 'startup_rate'):
        if isinstance(section.get(sub), dict):
            print(f'  {sub}: '
                  f'{json.dumps(section[sub], ensure_ascii=False)[:260]}')

trace = (m.get('atomic_skills') or {}).get('trace') or []
print(f'\n{"skill":<26}{"status":<10}{"seconds":>9}')
for entry in trace:
    print(f"{entry.get('skill_id', ''):<26}{entry.get('status', ''):<10}"
          f"{entry.get('duration_s', 0):>9.1f}")

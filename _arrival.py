"""Progress of the reval16 runs, and the two numbers the fixes were about."""
import json
import math
import sys
from pathlib import Path

PREFIX = sys.argv[1] if len(sys.argv) > 1 else 'reval16_'


def tail(path: Path):
    last = None
    with path.open(encoding='utf-8') as fp:
        for line in fp:
            if line.strip():
                last = line
    try:
        return json.loads(last) if last else None
    except json.JSONDecodeError:
        return None


def head(path: Path):
    with path.open(encoding='utf-8') as fp:
        for line in fp:
            if line.strip():
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    return None
    return None


for run in sorted(p for p in Path('runs').glob(f'{PREFIX}*') if p.is_dir()):
    meta, frames = run / 'meta.json', run / 'frames.jsonl'
    status, rate = None, None
    if meta.exists():
        try:
            m = json.loads(meta.read_text(encoding='utf-8'))
            status = m.get('status')
            rate = (m.get('lidar_recording') or {}).get('startup_rate')
        except json.JSONDecodeError:
            pass
    log = Path(f'runs/{run.name}.log')
    if rate is None and log.exists():
        for ln in log.read_text(encoding='utf-8', errors='replace').splitlines():
            if "'rate_hz'" in ln:
                rate = ln.split(':', 1)[-1].strip()
    seed_gap, nav_gap = None, None
    if frames.exists():
        first = head(frames)
        if first:
            ex, ey, _ = first['base_xy_yaw']
            tx, ty = first['lift_link_pose'][0][:2]
            seed_gap = math.hypot(ex - tx, ey - ty)
        gaps = []
        with frames.open(encoding='utf-8') as fp:
            for line in fp:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (r.get('atomic_skill') or {}).get('active_skill') in (
                        'nav_to_pose', 'align_to_pose'):
                    ex, ey, _ = r['base_xy_yaw']
                    tx, ty = r['lift_link_pose'][0][:2]
                    gaps.append(math.hypot(ex - tx, ey - ty))
        if gaps:
            nav_gap = sorted(gaps)[len(gaps) // 2]
    line = f'{run.name:<16}'
    line += f'seed {seed_gap * 1000:>5.0f} mm  ' if seed_gap is not None \
        else 'seed    --   '
    line += f'nav err {nav_gap * 1000:>5.0f} mm  ' if nav_gap is not None \
        else 'nav err   --   '
    if status and status != 'running':
        trace = []
        try:
            trace = (json.loads(meta.read_text(encoding='utf-8'))
                     .get('atomic_skills') or {}).get('trace') or []
        except json.JSONDecodeError:
            pass
        ok = sum(1 for e in trace if e.get('status') == 'success')
        line += f'DONE {ok}/{len(trace)} skills  {str(status)[:60]}'
    elif frames.exists():
        rec = tail(frames)
        sk = (rec or {}).get('atomic_skill') or {}
        line += (f"t={(rec or {}).get('sim_time', 0):7.1f}s  "
                 f"{sk.get('active_skill_id')} {sk.get('active_skill_progress')}")
    else:
        line += 'starting...'
    print(line)
    if rate:
        print(f'{"":<16}rate {rate}')

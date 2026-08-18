import json
from pathlib import Path

rows, seen = [], set()
paths = list(Path("results").glob("*.meta.json")) + list(
    Path("runs").glob("*/meta.json"))
for p in paths:
    name = (p.stem.replace(".meta", "") if p.parent.name == "results"
            else p.parent.name)
    if name in seen:
        continue
    try:
        m = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        continue
    d = m.get("depth_docking") or {}
    retries = d.get("retries") or []
    low = d.get("lowered_at") or {}
    if not retries and low.get("e_lat_mm") is None:
        continue
    seen.add(name)
    first = (abs(retries[0]["at_e_lat_mm"]) if retries
             else abs(low["e_lat_mm"]))
    rows.append((name, first, len(retries),
                 low.get("e_lat_mm"),
                 str(m.get("status"))[:7]))

print(f"{'run':<24}{'first_arrival':>14}{'retries':>9}{'gate':>8}  status")
for r in sorted(rows, key=lambda r: r[1]):
    print(f"{r[0]:<24}{r[1]:>12.1f}mm{r[2]:>9}"
          f"{(r[3] if r[3] is not None else 0):>8.1f}  {r[4]}")

batch = [r[1] for r in rows if r[0].startswith("batch1")]
recent = [r[1] for r in rows if r[0].startswith(("reval", "spot", "rebuild"))]
for label, group in (("batch1", batch), ("reval/spot/rebuild", recent)):
    if group:
        group = sorted(group)
        print(f"\n{label}: n={len(group)} median "
              f"{group[len(group) // 2]:.0f} mm, max {max(group):.0f} mm")

"""Summarise the anomaly episode set and render a per-type contact sheet.

Reports what was authored, what the expert did about it, and -- the part that
matters for a vision verifier -- how much of each episode the anomaly was
actually inside the ego frustum. Detection latency has to be measured from
first visibility, not from injection, or the model is charged for not seeing
through walls.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path

import numpy as np

from recompute_visibility import process as ego_visibility


def load(root: Path, prefix: str) -> list[dict]:
    rows = []
    for meta_path in sorted(root.glob(f"{prefix}*/meta.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        anomaly = meta.get("anomaly") or {}
        episode = meta_path.parent
        frames_path = episode / "frames.jsonl"
        visible = total = 0
        first_visible = None
        min_distance = None
        if frames_path.is_file():
            with frames_path.open("r", encoding="utf-8") as stream:
                for index, line in enumerate(stream):
                    if not line.strip():
                        continue
                    total += 1
                    tel = (json.loads(line) or {}).get("anomaly") or {}
                    if tel.get("in_ego_fov"):
                        visible += 1
                        if first_visible is None:
                            first_visible = index
                    d = tel.get("distance_m")
                    if d is not None:
                        min_distance = d if min_distance is None else min(min_distance, d)
        # The injector's live flag used a guessed 87 deg cone with no vertical
        # test and disagreed with the rendered frames; recompute from the
        # recorded projection matrix and report both so the gap is visible.
        corrected = None
        try:
            corrected = ego_visibility(episode)
        except Exception:
            corrected = None
        status = str(meta.get("status", ""))
        rows.append({
            "ego_visible_fraction_corrected": (
                corrected.get("ego_visible_fraction") if corrected else None),
            "ego_first_visible_frame_corrected": (
                corrected.get("ego_first_visible_frame") if corrected else None),
            "directory": episode.name,
            "seed": meta.get("seed"),
            "type": anomaly.get("type", "unlabelled"),
            "params": anomaly.get("params", {}),
            "prim_path": anomaly.get("prim_path"),
            "status": status,
            "expert_succeeded": status == "success",
            "frames": total,
            "visible_frames": visible,
            "visible_fraction": round(visible / total, 4) if total else 0.0,
            "first_visible_frame": first_visible,
            "min_distance_m": min_distance,
        })
    return rows


def contact_sheet(rows, root: Path, out_path: Path, per_type: int = 3):
    """One row per anomaly type; frames sampled where the anomaly is visible."""
    try:
        import cv2
    except ImportError:
        print("cv2 unavailable; skipping contact sheet")
        return
    by_type = collections.defaultdict(list)
    for row in rows:
        by_type[row["type"]].append(row)

    tiles, labels = [], []
    for kind in sorted(by_type):
        picked = [r for r in by_type[kind] if r["visible_frames"] > 0][:per_type]
        if not picked and by_type[kind]:
            picked = by_type[kind][:per_type]
        for row in picked:
            episode = root / row["directory"]
            index = row["first_visible_frame"]
            if index is None:
                index = max(0, row["frames"] // 3)
            # step a little past first visibility so the anomaly is well framed
            index = min(index + 12, max(0, row["frames"] - 1))
            image = cv2.imread(str(episode / "ego" / "rgb" / f"{index:06d}.jpg"))
            if image is None:
                continue
            image = cv2.resize(image, (424, 240))
            tiles.append(image)
            labels.append(f"{kind}  f{index}  {row['directory'][-12:]}")
    if not tiles:
        print("no frames to render")
        return

    cols = 3
    rows_n = math.ceil(len(tiles) / cols)
    h, w = 240, 424
    pad = 26
    sheet = np.zeros((rows_n * (h + pad), cols * w, 3), dtype=np.uint8)
    for i, (tile, label) in enumerate(zip(tiles, labels)):
        r, c = divmod(i, cols)
        y0 = r * (h + pad)
        sheet[y0 + pad:y0 + pad + h, c * w:(c + 1) * w] = tile
        cv2.putText(sheet, label, (c * w + 8, y0 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), sheet)
    print(f"wrote {out_path}  ({len(tiles)} tiles)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path,
        default=Path(r"C:/Users/70650/Desktop/Forklift_DATACOLLECTION/episodes_anomaly_v1"),
    )
    parser.add_argument("--prefix", default="ep_anomaly_v1_")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()

    rows = load(args.root, args.prefix)
    if not rows:
        print(f"no episodes under {args.root}")
        return 1

    by_type = collections.Counter(r["type"] for r in rows)
    print(f"episodes: {len(rows)}\n")
    print(f"{'anomaly type':18s} {'n':>4s} {'expert ok':>10s} "
          f"{'ego vis (real)':>15s} {'live flag':>11s} {'min dist':>9s}")
    for kind, n in sorted(by_type.items()):
        subset = [r for r in rows if r["type"] == kind]
        ok = sum(1 for r in subset if r["expert_succeeded"])
        vf = np.mean([r["visible_fraction"] for r in subset])
        cv = [r["ego_visible_fraction_corrected"] for r in subset
              if r["ego_visible_fraction_corrected"] is not None]
        md = [r["min_distance_m"] for r in subset if r["min_distance_m"] is not None]
        print(f"{kind:18s} {n:4d} {ok:6d}/{n:<3d} "
              f"{(np.mean(cv) if cv else float('nan')):15.3f} "
              f"{vf:11.3f} {(np.mean(md) if md else float('nan')):9.2f}")

    failures = collections.Counter()
    for r in rows:
        if r["expert_succeeded"]:
            continue
        s = r["status"].lower()
        key = ("settle" if "settle" in s else
               "timeout" if "timeout" in s else
               "mpc_gate" if "mpc" in s else
               "hole_centre" if "lateral mismatch" in s else
               "pallet_shift" if "pallet moved" in s else
               "penetration" if "penetration" in s else "other")
        failures[key] += 1
    print(f"\nexpert outcome: {sum(1 for r in rows if r['expert_succeeded'])}/"
          f"{len(rows)} completed")
    if failures:
        print("failure modes among anomaly episodes:")
        for k, v in failures.most_common():
            print(f"  {k:16s} {v}")

    # An anomaly that never enters the ego frustum is not usable for training
    # an ego-only verifier. Judge this on the recomputed visibility, not the
    # injector's live flag, which over-reports. These episodes are still valid
    # data for a third-person verifier -- the follow stream is recorded too.
    invisible = [
        r for r in rows
        if r["type"] not in ("none", "unlabelled")
        and not r["type"].endswith("_FAILED")
        and (r["ego_visible_fraction_corrected"] or 0.0) == 0.0
    ]
    setup_failed = [r for r in rows if r["type"].endswith("_FAILED")]
    if invisible or setup_failed:
        print()
        if invisible:
            by_kind = collections.Counter(r["type"] for r in invisible)
            print(f"!! {len(invisible)} episode(s) have an anomaly that never "
                  "enters the EGO frustum.")
            print("   These are unusable for an ego-only verifier but remain "
                  "valid for a third-person one (follow stream is recorded).")
            for kind, n in by_kind.most_common():
                print(f"     {kind:18s} {n}")
        if setup_failed:
            print(f"!! {len(setup_failed)} episode(s) failed anomaly setup:")
            for r in setup_failed:
                print(f"     seed {r['seed']}  {r['type']}  {r['params']}")

    payload = {
        "schema": "forksentinel_anomaly_set_summary_v1",
        "ego_invisible_episodes": [r["directory"] for r in invisible],
        "ego_invisible_note": (
            "anomaly never inside the ego frustum by the recomputed "
            "projection test; use the follow stream for these types"
        ),
        "ego_invisible_seeds": [r["seed"] for r in invisible],
        "setup_failed_episodes": [r["directory"] for r in setup_failed],
        "episodes": len(rows),
        "by_type": dict(by_type),
        "expert_completed": sum(1 for r in rows if r["expert_succeeded"]),
        "failure_modes": dict(failures),
        "rows": rows,
    }
    out = args.out_dir / "anomaly_set_summary.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
                   encoding="utf-8")
    print(f"\nwrote {out}")
    contact_sheet(rows, args.root, args.out_dir / "anomaly_contact_sheet.jpg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

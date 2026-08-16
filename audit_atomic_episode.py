#!/usr/bin/env python3
"""Fail-closed audit for a recorded AtomicSkill forklift episode.

The audit is intentionally Isaac-independent.  It verifies the persisted skill
trace, frame telemetry, camera-file continuity, delivery gate, offline planner
gate, and source provenance, then writes ``audit_report.json`` beside the
episode metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


EXPECTED_SKILLS = [
    "nav_to_pose",
    "align_to_pose",
    "set_fork_height",
    "dock_linear",
    "acquire_cargo",
    "reverse_distance",
    "turn_to_heading",
    "reverse_line_to",
    "verify_cargo",
    "turn_to_heading",
    "nav_to_pose",
    "align_to_pose",
    "dock_linear",
    "release_cargo",
    "reverse_distance",
    "set_fork_height",
    "settle",
    "verify_delivery",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def finite_sequence(value: Any, length: int) -> bool:
    return (
        isinstance(value, list)
        and len(value) == length
        and all(isinstance(item, (int, float)) and math.isfinite(item) for item in value)
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("episode", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    episode = args.episode.resolve()
    project = Path(__file__).resolve().parent
    output = (args.output or episode / "audit_report.json").resolve()
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, details: Any) -> None:
        checks.append({"name": name, "passed": bool(passed), "details": details})

    meta_path = episode / "meta.json"
    frames_path = episode / "frames.jsonl"
    check("required_metadata_files", meta_path.is_file() and frames_path.is_file(), {
        "meta": str(meta_path), "frames": str(frames_path)
    })
    if not meta_path.is_file() or not frames_path.is_file():
        report = {"schema": "forksentinel_atomic_episode_audit_v1", "overall_pass": False,
                  "checks": checks}
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 1

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    atomic = meta.get("atomic_skills", {})
    trace = atomic.get("trace", [])
    integration = meta.get("atomic_integration", {})

    check("episode_status_success", meta.get("status") == "success", meta.get("status"))
    check("executor_fail_closed", atomic.get("fail_closed") is True, atomic.get("fail_closed"))
    check("executor_not_halted", atomic.get("halted") is False, atomic.get("halted"))
    check("executor_has_no_failure", atomic.get("failure_skill_id") is None,
          atomic.get("failure_skill_id"))

    trace_names = [entry.get("name") for entry in trace]
    trace_statuses = [entry.get("status") for entry in trace]
    sequence_ok = all(
        entry.get("sequence") == index
        and entry.get("skill_id") == f"{index:03d}:{EXPECTED_SKILLS[index - 1]}"
        for index, entry in enumerate(trace, 1)
    ) if len(trace) == len(EXPECTED_SKILLS) else False
    check("exact_atomic_skill_sequence", trace_names == EXPECTED_SKILLS and sequence_ok, {
        "expected": EXPECTED_SKILLS,
        "actual": trace_names,
        "sequence_fields_valid": sequence_ok,
    })
    check("all_atomic_skills_success", len(trace) == 18 and all(s == "success" for s in trace_statuses), {
        "count": len(trace), "statuses": trace_statuses
    })

    assist_events = integration.get("assist_events", [])
    assist_count = integration.get("assist_event_count")
    check("assist_event_accounting", assist_count == len(assist_events), {
        "declared": assist_count, "observed": len(assist_events)
    })

    frame_errors: list[str] = []
    active_counts: Counter[str] = Counter()
    active_sequences: list[int] = []
    frame_count = 0
    first_sim_time: float | None = None
    last_sim_time: float | None = None
    previous_sim_time = -math.inf
    max_frame_tilt = 0.0
    min_positive_frame_clearance = math.inf

    with frames_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                frame = json.loads(line)
            except Exception as exc:  # noqa: BLE001
                frame_errors.append(f"line {line_number}: invalid JSON: {exc}")
                continue
            expected_index = line_number - 1
            if frame.get("idx") != expected_index:
                frame_errors.append(
                    f"line {line_number}: idx={frame.get('idx')} expected={expected_index}"
                )
            sim_time = frame.get("sim_time")
            if not isinstance(sim_time, (int, float)) or not math.isfinite(sim_time):
                frame_errors.append(f"line {line_number}: invalid sim_time={sim_time!r}")
            else:
                if sim_time < previous_sim_time:
                    frame_errors.append(
                        f"line {line_number}: sim_time regressed {previous_sim_time}->{sim_time}"
                    )
                previous_sim_time = sim_time
                first_sim_time = sim_time if first_sim_time is None else first_sim_time
                last_sim_time = sim_time
            if not finite_sequence(frame.get("base_xy_yaw"), 3):
                frame_errors.append(f"line {line_number}: invalid base_xy_yaw")
            if not finite_sequence(frame.get("action"), 3):
                frame_errors.append(f"line {line_number}: invalid action")
            if not finite_sequence(frame.get("cargo_xyz"), 3):
                frame_errors.append(f"line {line_number}: invalid cargo_xyz")

            snapshot = frame.get("atomic_skill")
            if not isinstance(snapshot, dict):
                frame_errors.append(f"line {line_number}: missing atomic_skill snapshot")
            else:
                active_name = snapshot.get("active_skill")
                active_id = snapshot.get("active_skill_id")
                active_sequence = snapshot.get("active_skill_sequence")
                if not active_name or not active_id or not isinstance(active_sequence, int):
                    frame_errors.append(f"line {line_number}: incomplete active skill identity")
                else:
                    if frame.get("phase") != f"atomic:{active_name}":
                        frame_errors.append(
                            f"line {line_number}: phase={frame.get('phase')!r}, skill={active_name!r}"
                        )
                    if active_id != f"{active_sequence:03d}:{active_name}":
                        frame_errors.append(f"line {line_number}: inconsistent active_skill_id")
                    active_counts[active_id] += 1
                    active_sequences.append(active_sequence)
                tilt = snapshot.get("active_skill_max_tilt_deg")
                if isinstance(tilt, (int, float)) and math.isfinite(tilt):
                    max_frame_tilt = max(max_frame_tilt, float(tilt))
                clearance = snapshot.get("active_skill_min_clearance_m")
                if isinstance(clearance, (int, float)) and math.isfinite(clearance) and clearance > 0:
                    min_positive_frame_clearance = min(
                        min_positive_frame_clearance, float(clearance)
                    )
            frame_count += 1

    expected_active_sequences = [
        entry["sequence"] for entry in trace if isinstance(entry.get("steps"), int) and entry["steps"] > 0
    ]
    observed_active_sequences = sorted(set(active_sequences))
    active_order_ok = all(a <= b for a, b in zip(active_sequences, active_sequences[1:]))
    if observed_active_sequences != expected_active_sequences:
        frame_errors.append(
            "active sequences differ from positive-step trace: "
            f"observed={observed_active_sequences}, expected={expected_active_sequences}"
        )
    if not active_order_ok:
        frame_errors.append("active skill sequence regressed")

    check("frame_jsonl_integrity", not frame_errors and frame_count == meta.get("num_frames"), {
        "frame_count": frame_count,
        "meta_num_frames": meta.get("num_frames"),
        "first_sim_time_s": first_sim_time,
        "last_sim_time_s": last_sim_time,
        "active_frame_counts": dict(active_counts),
        "max_frame_tilt_deg": max_frame_tilt,
        "min_positive_frame_clearance_m": (
            None if math.isinf(min_positive_frame_clearance) else min_positive_frame_clearance
        ),
        "errors": frame_errors[:25],
        "error_count": len(frame_errors),
    })

    image_specs = [
        ("ego", "rgb", ".jpg"),
        ("ego", "depth", ".png"),
        ("follow", "rgb", ".jpg"),
    ]
    image_report: dict[str, Any] = {}
    image_ok = True
    for stream, kind, suffix in image_specs:
        directory = episode / stream / kind
        files = sorted(directory.glob(f"*{suffix}")) if directory.is_dir() else []
        expected_names = [f"{index:06d}{suffix}" for index in range(frame_count)]
        actual_names = [path.name for path in files]
        nonempty = all(path.stat().st_size > 0 for path in files)
        valid = actual_names == expected_names and nonempty
        image_ok &= valid
        sample_indices = sorted(set([0, frame_count // 2, frame_count - 1])) if frame_count else []
        samples = {
            files[index].name: {"bytes": files[index].stat().st_size, "sha256": sha256(files[index])}
            for index in sample_indices if index < len(files)
        }
        image_report[f"{stream}/{kind}"] = {
            "count": len(files), "suffix": suffix, "continuous": valid, "samples": samples
        }

    disabled_report: dict[str, int] = {}
    for kind in ("rgb", "depth"):
        directory = episode / "third" / kind
        count = len(list(directory.iterdir())) if directory.is_dir() else 0
        disabled_report[f"third/{kind}"] = count
        image_ok &= count == 0
    image_report["disabled_streams"] = disabled_report
    check("camera_file_continuity", image_ok, image_report)

    final_trace = trace[-1] if trace else {}
    final_details = final_trace.get("details", {})
    final_spec = final_trace.get("spec", {}).get("params", {})
    delivery_checks = {
        "reported_failures_empty": final_details.get("failures") == [],
        "xy_within_tolerance": final_details.get("delivery_xy_error_m", math.inf)
        <= final_trace.get("spec", {}).get("position_tolerance_m", -math.inf),
        "z_within_tolerance": final_details.get("pallet_abs_z_m", math.inf)
        <= final_spec.get("max_abs_pallet_z_m", -math.inf),
        "tilt_within_tolerance": final_details.get("pallet_tilt_deg", math.inf)
        <= final_spec.get("max_pallet_tilt_deg", -math.inf),
        "box_centered": final_details.get("box_pallet_xy_m", math.inf)
        <= final_spec.get("max_box_xy_m", -math.inf),
        "forklift_retired": final_details.get("base_to_pallet_m", -math.inf)
        >= final_spec.get("min_base_to_pallet_m", math.inf),
    }
    check("final_delivery_gate", all(delivery_checks.values()), {
        "checks": delivery_checks,
        "metrics": final_details,
        "thresholds": final_spec,
    })

    gate_path = project / "atomic_navigation_gate.json"
    gate = json.loads(gate_path.read_text(encoding="utf-8")) if gate_path.is_file() else {}
    check("offline_navigation_gate", gate.get("overall_pass") is True, {
        "path": str(gate_path), "overall_pass": gate.get("overall_pass")
    })

    provenance = meta.get("atomic_provenance", {})
    provenance_report: dict[str, Any] = {}
    provenance_ok = True
    for label in ("runner", "collector", "mesh"):
        path_value = provenance.get(label)
        expected_hash = provenance.get(f"{label}_sha256")
        artifact = Path(path_value) if path_value else None
        actual_hash = sha256(artifact) if artifact and artifact.is_file() else None
        valid = actual_hash is not None and actual_hash == expected_hash
        provenance_ok &= valid
        provenance_report[label] = {
            "path": path_value, "expected_sha256": expected_hash,
            "actual_sha256": actual_hash, "matches": valid,
        }
    check("bound_source_provenance", provenance_ok, provenance_report)

    artifact_paths = [
        meta_path,
        frames_path,
        gate_path,
        project / "atomic_skills.py",
        project / "atomic_collector_adapter.py",
        project / "run_atomic_fulltask.py",
        project / "costmap.py",
        project / "nav_planner.py",
        project / "audit_atomic_episode.py",
        episode / "video_follow.mp4",
    ]
    artifact_hashes = {
        str(path): {"bytes": path.stat().st_size, "sha256": sha256(path)}
        for path in artifact_paths if path.is_file()
    }

    nav_results = [
        {
            "skill_id": entry.get("skill_id"),
            "assist_used": entry.get("assist_used"),
            "assist_reasons": entry.get("assist_reasons"),
            "planner_expansions": entry.get("details", {}).get("planner_expansions"),
            "planned_path_points": entry.get("planned_path_points"),
            "planned_path_length_m": entry.get("planned_path_length_m"),
            "goal_position_error_m": entry.get("goal_position_error_m"),
            "goal_heading_error_rad": entry.get("goal_heading_error_rad"),
            "min_clearance_m": entry.get("min_clearance_m"),
            "max_tilt_deg": entry.get("max_tilt_deg"),
        }
        for entry in trace if entry.get("name") == "nav_to_pose"
    ]

    # assist_events only counts discrete mark_assist() calls.  The kinematic
    # cargo carry never raises one: it is reported per skill, and it taints
    # every skill run while the pallet is attached (7 of 18 in the smoke4
    # baseline, on top of the 5 discrete motion events).  An unassisted run
    # therefore has to be clean on both.
    assisted_skills = [
        {
            "skill_id": entry.get("skill_id"),
            "name": entry.get("name"),
            "assist_reasons": entry.get("assist_reasons"),
        }
        for entry in trace if entry.get("assist_used")
    ]

    overall_pass = all(item["passed"] for item in checks)
    report = {
        "schema": "forksentinel_atomic_episode_audit_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "episode": str(episode),
        "overall_pass": overall_pass,
        "classification": (
            "assisted_atomic_baseline"
            if (assist_events or assisted_skills)
            else "unassisted_atomic_run"
        ),
        "summary": {
            "status": meta.get("status"),
            "frame_count": frame_count,
            "skill_count": len(trace),
            "successful_skills": sum(status == "success" for status in trace_statuses),
            "assist_event_count": len(assist_events),
            "assisted_skill_count": len(assisted_skills),
            "delivery_xy_error_m": final_details.get("delivery_xy_error_m"),
            "box_pallet_xy_m": final_details.get("box_pallet_xy_m"),
            "base_to_pallet_m": final_details.get("base_to_pallet_m"),
        },
        "checks": checks,
        "assist_events": assist_events,
        "assisted_skills": assisted_skills,
        "navigation_results": nav_results,
        "artifact_hashes": artifact_hashes,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "overall_pass": overall_pass,
        "classification": report["classification"],
        "summary": report["summary"],
        "failed_checks": [item["name"] for item in checks if not item["passed"]],
        "output": str(output),
    }, indent=2, ensure_ascii=False))
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

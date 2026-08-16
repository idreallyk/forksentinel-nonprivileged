"""Fail-closed atomic-skill execution for the forklift collector.

This module deliberately has no Isaac Sim dependency.  ``collect_episode.py``
injects the simulator-specific operations through :class:`AtomicContext` and
the task itself is then expressed only as calls of the following form::

    executor.run(SkillSpec(
        name="nav_to_pose",
        goal_pose=(3.105, 13.951, math.pi / 2),
        timeout_s=90.0,
        max_steps=6000,
        params={"allow_reverse": False, "loaded": True},
        require_cargo_before=True,
    ))

Every registered controller callback has one uniform signature::

    callback(spec: SkillSpec,
             runtime: SkillRuntime,
             context: AtomicContext) -> SkillOutcome | Mapping | None

Long-running callbacks must call ``runtime.checkpoint()`` in their control
loop.  That samples the executed path and enforces the skill's time/step
budget.  Existing collector helpers with their own timeout can be wrapped by a
short callback; the executor still validates their final budget and all
postconditions.

``SkillExecutor`` is intentionally fail-closed: the first failed skill sends
the supplied emergency-stop command, appends a failed ``SkillResult``, latches
the executor, and raises ``SkillFailed``.  A latched executor cannot run any
later skill.  This makes it difficult for a task orchestrator to accidentally
continue after a partial pickup or failed navigation.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, MutableMapping
from typing import Optional, Sequence, Tuple


SCHEMA_VERSION = "forksentinel_atomic_skills_v1"


# ---------------------------------------------------------------------------
# Exceptions


class AtomicSkillError(RuntimeError):
    """Base class for atomic-skill errors."""


class SkillLimitExceeded(AtomicSkillError):
    """Raised by ``SkillRuntime.checkpoint`` on timeout or step overflow."""


class SkillFailed(AtomicSkillError):
    """Raised after a failed result has been recorded and the vehicle stopped."""

    def __init__(self, result: "SkillResult") -> None:
        self.result = result
        super().__init__(
            f"atomic skill {result.skill_id} failed: {result.reason}")


class ExecutorHalted(AtomicSkillError):
    """Raised when code tries to continue after an earlier skill failure."""


class RegistryError(AtomicSkillError):
    """Raised for a missing or inconsistent skill/controller registration."""


# ---------------------------------------------------------------------------
# Public data contracts


@dataclass(frozen=True)
class SkillSpec:
    """Immutable request for exactly one bounded, observable skill.

    ``goal_pose`` is ``(x, y, heading)`` in the collector's fork/front heading
    convention.  If supplied, the executor computes final position and heading
    error and enforces the configured tolerances.  Controller-specific inputs
    belong in ``params``; they are copied so callers cannot mutate a running
    request.
    """

    name: str
    goal_pose: Optional[Tuple[float, float, float]] = None
    timeout_s: float = 60.0
    max_steps: Optional[int] = 7200
    params: Mapping[str, Any] = field(default_factory=dict)
    position_tolerance_m: Optional[float] = 0.25
    heading_tolerance_rad: Optional[float] = math.radians(5.0)
    enforce_goal: bool = True
    allow_assist: bool = False
    require_cargo_before: Optional[bool] = None
    require_cargo_after: Optional[bool] = None
    tags: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        name = str(self.name).strip()
        if not name:
            raise ValueError("skill name must be non-empty")
        object.__setattr__(self, "name", name)
        if not math.isfinite(float(self.timeout_s)) or self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive and finite")
        if self.max_steps is not None and int(self.max_steps) <= 0:
            raise ValueError("max_steps must be positive or None")
        if self.max_steps is not None:
            object.__setattr__(self, "max_steps", int(self.max_steps))
        if self.position_tolerance_m is not None:
            value = float(self.position_tolerance_m)
            if not math.isfinite(value) or value < 0:
                raise ValueError("position_tolerance_m must be non-negative")
            object.__setattr__(self, "position_tolerance_m", value)
        if self.heading_tolerance_rad is not None:
            value = float(self.heading_tolerance_rad)
            if not math.isfinite(value) or value < 0:
                raise ValueError("heading_tolerance_rad must be non-negative")
            object.__setattr__(self, "heading_tolerance_rad", value)
        if self.goal_pose is not None:
            object.__setattr__(self, "goal_pose", _normalise_goal(self.goal_pose))
        object.__setattr__(self, "params", dict(self.params))
        object.__setattr__(self, "tags", dict(self.tags))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "goal_pose": _goal_dict(self.goal_pose),
            "timeout_s": float(self.timeout_s),
            "max_steps": self.max_steps,
            "params": _json_value(self.params),
            "position_tolerance_m": self.position_tolerance_m,
            "heading_tolerance_rad": self.heading_tolerance_rad,
            "enforce_goal": bool(self.enforce_goal),
            "allow_assist": bool(self.allow_assist),
            "require_cargo_before": self.require_cargo_before,
            "require_cargo_after": self.require_cargo_after,
            "tags": _json_value(self.tags),
        }


@dataclass
class SkillOutcome:
    """Optional structured data returned by a controller callback."""

    ok: bool = True
    reason: str = "completed"
    assist_used: bool = False
    assist_reasons: Sequence[str] = field(default_factory=tuple)
    planned_path: Optional[Sequence[Any]] = None
    executed_path: Optional[Sequence[Any]] = None
    min_clearance_m: Optional[float] = None
    max_tilt_deg: Optional[float] = None
    goal_position_error_m: Optional[float] = None
    goal_heading_error_rad: Optional[float] = None
    details: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_callback(cls, value: Any) -> "SkillOutcome":
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, bool):
            return cls(ok=value, reason="completed" if value else "callback returned false")
        if not isinstance(value, Mapping):
            raise TypeError(
                "skill callback must return SkillOutcome, Mapping, bool, or None")
        known = {
            "ok", "reason", "assist_used", "assist_reasons", "planned_path",
            "executed_path", "path", "min_clearance_m", "max_tilt_deg",
            "goal_position_error_m", "goal_heading_error_rad", "details",
        }
        details = dict(value.get("details") or {})
        extras = {str(key): item for key, item in value.items() if key not in known}
        if extras:
            details["callback_extra"] = extras
        return cls(
            ok=bool(value.get("ok", True)),
            reason=str(value.get("reason", "completed")),
            assist_used=bool(value.get("assist_used", False)),
            assist_reasons=tuple(str(v) for v in value.get("assist_reasons", ())),
            planned_path=value.get("planned_path"),
            executed_path=value.get("executed_path", value.get("path")),
            min_clearance_m=_optional_finite(value.get("min_clearance_m")),
            max_tilt_deg=_optional_finite(value.get("max_tilt_deg")),
            goal_position_error_m=_optional_finite(
                value.get("goal_position_error_m")),
            goal_heading_error_rad=_optional_finite(
                value.get("goal_heading_error_rad")),
            details=details,
        )


@dataclass(frozen=True)
class SkillResult:
    """JSON-ready, uniform evidence record for one completed skill attempt."""

    schema_version: str
    skill_id: str
    sequence: int
    name: str
    status: str
    reason: str
    failure_kind: Optional[str]
    spec: Mapping[str, Any]
    start_time_s: float
    end_time_s: float
    duration_s: float
    wall_duration_s: float
    start_step: int
    end_step: int
    steps: int
    start_pose: Mapping[str, Any]
    end_pose: Mapping[str, Any]
    goal_pose: Optional[Mapping[str, Any]]
    goal_position_error_m: Optional[float]
    goal_heading_error_rad: Optional[float]
    cargo_before: Any
    cargo_after: Any
    cargo_attached_before: Optional[bool]
    cargo_attached_after: Optional[bool]
    assist_used: bool
    assist_reasons: Sequence[str]
    stop_command_sent: bool
    path: Sequence[Mapping[str, Any]]
    path_points: int
    path_length_m: float
    planned_path: Sequence[Mapping[str, Any]]
    planned_path_points: int
    planned_path_length_m: float
    gear_changes: int
    min_clearance_m: Optional[float]
    max_tilt_deg: Optional[float]
    details: Mapping[str, Any]

    @property
    def success(self) -> bool:
        return self.status == "success"

    def to_dict(self) -> Dict[str, Any]:
        # Dataclass fields are already normalised, but this last pass also
        # handles numpy scalar values supplied by a controller in ``details``.
        return _json_value(self.__dict__)


SkillCallback = Callable[[SkillSpec, "SkillRuntime", "AtomicContext"], Any]


@dataclass
class AtomicContext:
    """Simulator bindings supplied by the dynamically patched collector.

    Required callbacks are deliberately tiny and read-only except for
    ``emergency_stop``.  ``get_pose`` may return the collector's
    ``(x, y, yaw, heading)`` tuple or a mapping with those keys.
    """

    get_pose: Callable[[], Any]
    sim_time: Callable[[], float]
    step_count: Callable[[], int]
    emergency_stop: Callable[[], Any]
    callbacks: MutableMapping[str, SkillCallback] = field(default_factory=dict)
    cargo_state: Optional[Callable[[], Any]] = None
    cargo_attached: Optional[Callable[[], Optional[bool]]] = None
    clearance_m: Optional[Callable[[Mapping[str, float]], Optional[float]]] = None
    tilt_deg: Optional[Callable[[], Optional[float]]] = None
    assist_token: Optional[Callable[[], Any]] = None
    logger: Optional[Callable[[str], Any]] = None
    path_sample_distance_m: float = 0.03
    path_sample_heading_rad: float = math.radians(1.0)

    def __post_init__(self) -> None:
        for name in ("get_pose", "sim_time", "step_count", "emergency_stop"):
            if not callable(getattr(self, name)):
                raise TypeError(f"AtomicContext.{name} must be callable")
        self.callbacks = dict(self.callbacks)
        if self.path_sample_distance_m < 0 or self.path_sample_heading_rad < 0:
            raise ValueError("path sample thresholds must be non-negative")

    def register_callback(self, key: str, callback: SkillCallback) -> None:
        key = str(key).strip()
        if not key or not callable(callback):
            raise TypeError("callback key must be non-empty and callback callable")
        if key in self.callbacks:
            raise RegistryError(f"controller callback already registered: {key}")
        self.callbacks[key] = callback

    def pose_snapshot(self) -> Dict[str, float]:
        return _normalise_pose(self.get_pose())

    def cargo_snapshot(self) -> Any:
        value = self.cargo_state() if self.cargo_state is not None else {}
        value = _json_value(value)
        attached = self.attached_snapshot()
        if isinstance(value, dict) and "attached" not in value:
            value = dict(value)
            value["attached"] = attached
        return value

    def attached_snapshot(self) -> Optional[bool]:
        if self.cargo_attached is None:
            return None
        value = self.cargo_attached()
        return None if value is None else bool(value)

    def assist_snapshot(self) -> Any:
        return self.assist_token() if self.assist_token is not None else None

    def log(self, message: str) -> None:
        if self.logger is None:
            return
        try:
            self.logger(message)
        except Exception:
            # Logging must never change the control result.
            pass


@dataclass(frozen=True)
class SkillDefinition:
    name: str
    callback_key: str
    goal_required: bool = False
    cargo_before: Optional[bool] = None
    cargo_after: Optional[bool] = None


# ---------------------------------------------------------------------------
# Runtime and executor


class SkillRuntime:
    """Per-skill progress object passed to the controller callback."""

    def __init__(self, executor: "SkillExecutor", spec: SkillSpec,
                 definition: SkillDefinition, sequence: int) -> None:
        self.executor = executor
        self.context = executor.context
        self.spec = spec
        self.definition = definition
        self.sequence = sequence
        self.skill_id = f"{sequence:03d}:{spec.name}"
        self.start_time_s = float(self.context.sim_time())
        self.start_step = int(self.context.step_count())
        self.start_wall = time.monotonic()
        self.start_pose = self.context.pose_snapshot()
        self.cargo_before = self.context.cargo_snapshot()
        self.cargo_attached_before = self.context.attached_snapshot()
        self.assist_before = self.context.assist_snapshot()
        self.progress_label = "starting"
        self.progress_details: Dict[str, Any] = {}
        self.assist_used = False
        self.assist_reasons: List[str] = []
        self.min_clearance_m: Optional[float] = None
        self.max_tilt_deg: Optional[float] = None
        self.path: List[Dict[str, Any]] = []
        self.observe(self.start_pose, force_path=True)

    @property
    def elapsed_s(self) -> float:
        return max(0.0, float(self.context.sim_time()) - self.start_time_s)

    @property
    def steps(self) -> int:
        return max(0, int(self.context.step_count()) - self.start_step)

    def set_progress(self, label: str, **details: Any) -> None:
        self.progress_label = str(label)
        if details:
            self.progress_details.update(details)

    def mark_assist(self, reason: str = "controller assist") -> None:
        self.assist_used = True
        reason = str(reason)
        if reason and reason not in self.assist_reasons:
            self.assist_reasons.append(reason)

    def observe(self, pose: Any = None, *, clearance_m: Optional[float] = None,
                tilt_deg: Optional[float] = None, force_path: bool = False) -> None:
        snapshot = (_normalise_pose(pose) if pose is not None
                    else self.context.pose_snapshot())
        if clearance_m is None and self.context.clearance_m is not None:
            clearance_m = self.context.clearance_m(snapshot)
        clearance_m = _optional_finite(clearance_m)
        if clearance_m is not None:
            self.min_clearance_m = (clearance_m if self.min_clearance_m is None
                                    else min(self.min_clearance_m, clearance_m))
        if tilt_deg is None and self.context.tilt_deg is not None:
            tilt_deg = self.context.tilt_deg()
        tilt_deg = _optional_finite(tilt_deg)
        if tilt_deg is not None:
            absolute = abs(tilt_deg)
            self.max_tilt_deg = (absolute if self.max_tilt_deg is None
                                 else max(self.max_tilt_deg, absolute))
        point = {
            "x": snapshot["x"],
            "y": snapshot["y"],
            "heading": snapshot["heading"],
            "time_s": float(self.context.sim_time()),
            "step": int(self.context.step_count()),
        }
        if force_path or not self.path or self._path_point_changed(point):
            self.path.append(point)

    def checkpoint(self, progress: Optional[str] = None, *, pose: Any = None,
                   clearance_m: Optional[float] = None,
                   tilt_deg: Optional[float] = None,
                   details: Optional[Mapping[str, Any]] = None) -> None:
        """Sample telemetry and abort a controller that exceeded its budget."""
        if progress is not None:
            self.progress_label = str(progress)
        if details:
            self.progress_details.update(details)
        self.observe(pose, clearance_m=clearance_m, tilt_deg=tilt_deg)
        error = self.limit_error()
        if error is not None:
            raise SkillLimitExceeded(error)

    def limit_error(self) -> Optional[str]:
        if self.elapsed_s > self.spec.timeout_s + 1e-9:
            return (f"timeout: {self.elapsed_s:.3f}s exceeded "
                    f"{self.spec.timeout_s:.3f}s")
        if self.spec.max_steps is not None and self.steps > self.spec.max_steps:
            return (f"step budget: {self.steps} exceeded "
                    f"{self.spec.max_steps}")
        return None

    def active_dict(self) -> Dict[str, Any]:
        # ``active_snapshot`` is normally called from save_frame, so it also
        # samples pose/clearance/tilt at the exact recorded observation.
        self.observe()
        return {
            "schema_version": SCHEMA_VERSION,
            "active_skill": self.spec.name,
            "active_skill_id": self.skill_id,
            "active_skill_sequence": self.sequence,
            "active_skill_step": self.steps,
            "active_skill_elapsed_s": self.elapsed_s,
            "active_skill_progress": self.progress_label,
            "active_skill_progress_details": _json_value(self.progress_details),
            "active_skill_goal_pose": _goal_dict(self.spec.goal_pose),
            "active_skill_assist_used": self.assist_used,
            "active_skill_min_clearance_m": self.min_clearance_m,
            "active_skill_max_tilt_deg": self.max_tilt_deg,
        }

    def _path_point_changed(self, point: Mapping[str, Any]) -> bool:
        previous = self.path[-1]
        distance = math.hypot(point["x"] - previous["x"],
                              point["y"] - previous["y"])
        heading = abs(_wrap(point["heading"] - previous["heading"]))
        return (distance >= self.context.path_sample_distance_m
                or heading >= self.context.path_sample_heading_rad)


class SkillExecutor:
    """Registry-backed, sequential, fail-closed atomic-skill executor."""

    def __init__(self, context: AtomicContext) -> None:
        self.context = context
        self._registry: Dict[str, SkillDefinition] = {}
        self._trace: List[SkillResult] = []
        self._active: Optional[SkillRuntime] = None
        self._halted = False
        self._failure: Optional[SkillResult] = None

    @property
    def halted(self) -> bool:
        return self._halted

    @property
    def active_skill(self) -> Optional[str]:
        return self._active.spec.name if self._active is not None else None

    @property
    def active_skill_step(self) -> Optional[int]:
        return self._active.steps if self._active is not None else None

    @property
    def trace(self) -> Tuple[SkillResult, ...]:
        return tuple(self._trace)

    @property
    def failure(self) -> Optional[SkillResult]:
        return self._failure

    def register(self, definition: SkillDefinition) -> None:
        if not isinstance(definition, SkillDefinition):
            raise TypeError("definition must be SkillDefinition")
        if not definition.name or not definition.callback_key:
            raise RegistryError("skill name and callback key must be non-empty")
        if definition.name in self._registry:
            raise RegistryError(f"skill already registered: {definition.name}")
        self._registry[definition.name] = definition

    def register_callback_skill(
            self, name: str, callback: Optional[SkillCallback] = None, *,
            callback_key: Optional[str] = None, goal_required: bool = False,
            cargo_before: Optional[bool] = None,
            cargo_after: Optional[bool] = None) -> None:
        key = callback_key or name
        if callback is not None:
            self.context.register_callback(key, callback)
        self.register(SkillDefinition(
            name=name, callback_key=key, goal_required=goal_required,
            cargo_before=cargo_before, cargo_after=cargo_after))

    def assert_ready(self, specs: Iterable[SkillSpec]) -> None:
        """Fail before recording if a planned sequence lacks a controller."""
        errors = []
        for index, spec in enumerate(specs, start=1):
            definition = self._registry.get(spec.name)
            if definition is None:
                errors.append(f"#{index} unknown skill {spec.name!r}")
                continue
            if definition.callback_key not in self.context.callbacks:
                errors.append(
                    f"#{index} {spec.name!r} missing callback "
                    f"{definition.callback_key!r}")
            if definition.goal_required and spec.goal_pose is None:
                errors.append(f"#{index} {spec.name!r} requires goal_pose")
        if errors:
            raise RegistryError("atomic sequence is not ready: " + "; ".join(errors))

    def active_snapshot(self) -> Dict[str, Any]:
        """Small per-frame record; safe to merge into ``frames.jsonl``."""
        if self._active is None:
            return {
                "schema_version": SCHEMA_VERSION,
                "active_skill": None,
                "active_skill_id": None,
                "active_skill_sequence": None,
                "active_skill_step": None,
                "active_skill_elapsed_s": None,
                "active_skill_progress": None,
                "active_skill_progress_details": {},
                "active_skill_goal_pose": None,
                "active_skill_assist_used": False,
                "active_skill_min_clearance_m": None,
                "active_skill_max_tilt_deg": None,
            }
        return self._active.active_dict()

    def trace_dicts(self) -> List[Dict[str, Any]]:
        return [result.to_dict() for result in self._trace]

    def checkpoint(self, progress: Optional[str] = None, **kwargs: Any) -> None:
        """Forward a simulator control-loop checkpoint to the active skill.

        The dynamically patched collector calls this once after every physics
        step.  Setup/calibration steps happen before a skill is active and are
        intentionally ignored; task motion can therefore never bypass the
        active skill's timeout, step budget, path, clearance, or tilt sampling.
        """
        if self._active is not None:
            self._active.checkpoint(progress, **kwargs)

    def mark_assist(self, reason: str) -> None:
        """Attribute a collector-side fallback to the active skill."""
        if self._active is not None:
            self._active.mark_assist(reason)

    def telemetry(self) -> Dict[str, Any]:
        """Full metadata payload for ``meta.json``."""
        return {
            "schema_version": SCHEMA_VERSION,
            "fail_closed": True,
            "halted": self._halted,
            "registered_skills": sorted(self._registry),
            "active": self.active_snapshot(),
            "failure_skill_id": (
                self._failure.skill_id if self._failure is not None else None),
            "trace": self.trace_dicts(),
        }

    def run(self, spec: SkillSpec) -> SkillResult:
        """Run exactly one skill; raise ``SkillFailed`` on any failure."""
        if not isinstance(spec, SkillSpec):
            raise TypeError("SkillExecutor.run requires a SkillSpec")
        if self._halted:
            failed_id = self._failure.skill_id if self._failure else "unknown"
            raise ExecutorHalted(
                f"executor halted by {failed_id}; no later skill may run")
        if self._active is not None:
            raise AtomicSkillError(
                f"nested/concurrent skill execution is forbidden; "
                f"{self._active.skill_id} is active")

        definition = self._registry.get(spec.name)
        if definition is None:
            # A definition is needed to construct the runtime.  Use a sentinel
            # so the rejected attempt still gets a complete trace record.
            definition = SkillDefinition(spec.name, spec.name)
            preflight_error = f"unregistered atomic skill: {spec.name}"
        elif definition.callback_key not in self.context.callbacks:
            preflight_error = (
                f"missing controller callback {definition.callback_key!r} "
                f"for skill {spec.name!r}")
        elif definition.goal_required and spec.goal_pose is None:
            preflight_error = f"skill {spec.name!r} requires goal_pose"
        else:
            preflight_error = None

        runtime = SkillRuntime(self, spec, definition, len(self._trace) + 1)
        self._active = runtime
        self.context.log(
            f"[atomic] START {runtime.skill_id} step={runtime.start_step} "
            f"pose={runtime.start_pose}")

        if preflight_error is not None:
            self._fail(runtime, "registry", preflight_error)

        expected_before = (spec.require_cargo_before
                           if spec.require_cargo_before is not None
                           else definition.cargo_before)
        cargo_error = self._cargo_condition_error(
            "before", expected_before, runtime.cargo_attached_before)
        if cargo_error is not None:
            self._fail(runtime, "precondition", cargo_error)

        try:
            callback = self.context.callbacks[definition.callback_key]
            outcome = SkillOutcome.from_callback(callback(spec, runtime, self.context))
        except SkillLimitExceeded as exc:
            self._fail(runtime, "limit", str(exc))
        except Exception as exc:
            self._fail(
                runtime, "exception",
                f"{type(exc).__name__}: {exc}")

        # The above failure paths always raise SkillFailed.
        runtime.observe(force_path=True)
        if outcome.assist_used:
            runtime.assist_used = True
        for reason in outcome.assist_reasons:
            runtime.mark_assist(reason)
        if _assist_changed(runtime.assist_before, self.context.assist_snapshot()):
            runtime.mark_assist("context assist token changed")
        if not outcome.ok:
            self._fail(runtime, "controller", outcome.reason, outcome)
        limit_error = runtime.limit_error()
        if limit_error is not None:
            self._fail(runtime, "limit", limit_error, outcome)

        cargo_after_attached = self.context.attached_snapshot()
        expected_after = (spec.require_cargo_after
                          if spec.require_cargo_after is not None
                          else definition.cargo_after)
        cargo_error = self._cargo_condition_error(
            "after", expected_after, cargo_after_attached)
        if cargo_error is not None:
            self._fail(runtime, "postcondition", cargo_error, outcome)

        errors = self._goal_errors(runtime, outcome)
        goal_error = self._goal_condition_error(spec, *errors)
        if goal_error is not None:
            self._fail(runtime, "postcondition", goal_error, outcome)
        if runtime.assist_used and not spec.allow_assist:
            self._fail(
                runtime, "postcondition",
                "controller used assistance but SkillSpec.allow_assist is false",
                outcome)

        result = self._make_result(
            runtime, outcome, "success", outcome.reason, None,
            stop_command_sent=False, goal_errors=errors)
        self._trace.append(result)
        self._active = None
        self.context.log(
            f"[atomic] OK {result.skill_id} steps={result.steps} "
            f"duration={result.duration_s:.3f}s")
        return result

    def _fail(self, runtime: SkillRuntime, failure_kind: str, reason: str,
              outcome: Optional[SkillOutcome] = None) -> None:
        outcome = outcome or SkillOutcome(ok=False, reason=reason)
        runtime.progress_label = "emergency_stop"
        stop_sent = False
        stop_error = None
        try:
            self.context.emergency_stop()
            stop_sent = True
        except Exception as exc:
            stop_error = f"{type(exc).__name__}: {exc}"
        try:
            runtime.observe(force_path=True)
        except Exception as exc:
            if stop_error is None:
                stop_error = f"telemetry after stop: {type(exc).__name__}: {exc}"
        if stop_error:
            reason = f"{reason}; emergency stop error: {stop_error}"
        errors = self._goal_errors(runtime, outcome)
        result = self._make_result(
            runtime, outcome, "failed", reason, failure_kind,
            stop_command_sent=stop_sent, goal_errors=errors)
        self._trace.append(result)
        self._failure = result
        self._halted = True
        self._active = None
        self.context.log(
            f"[atomic] FAIL {result.skill_id} kind={failure_kind}: {reason}")
        raise SkillFailed(result)

    def _make_result(
            self, runtime: SkillRuntime, outcome: SkillOutcome, status: str,
            reason: str, failure_kind: Optional[str], *,
            stop_command_sent: bool,
            goal_errors: Tuple[Optional[float], Optional[float]]) -> SkillResult:
        end_time = float(self.context.sim_time())
        end_step = int(self.context.step_count())
        end_pose = _safe_pose(self.context, runtime.start_pose)
        cargo_after = _safe_call(self.context.cargo_snapshot, None)
        attached_after = _safe_call(self.context.attached_snapshot, None)

        assist_used = runtime.assist_used or outcome.assist_used
        assist_reasons = list(runtime.assist_reasons)
        for item in outcome.assist_reasons:
            text = str(item)
            if text not in assist_reasons:
                assist_reasons.append(text)
        if _assist_changed(runtime.assist_before,
                           _safe_call(self.context.assist_snapshot, None)):
            assist_used = True
            if "context assist token changed" not in assist_reasons:
                assist_reasons.append("context assist token changed")

        executed = (_normalise_path(outcome.executed_path)
                    if outcome.executed_path is not None
                    else _normalise_path(runtime.path))
        if not executed:
            executed = _normalise_path([runtime.start_pose, end_pose])
        planned = _normalise_path(outcome.planned_path)
        minimum = _minimum_optional(
            runtime.min_clearance_m, outcome.min_clearance_m)
        maximum_tilt = _maximum_optional(
            runtime.max_tilt_deg, outcome.max_tilt_deg)
        position_error, heading_error = goal_errors
        details = dict(outcome.details)
        details["last_progress"] = runtime.progress_label
        details["last_progress_details"] = _json_value(runtime.progress_details)

        return SkillResult(
            schema_version=SCHEMA_VERSION,
            skill_id=runtime.skill_id,
            sequence=runtime.sequence,
            name=runtime.spec.name,
            status=status,
            reason=str(reason),
            failure_kind=failure_kind,
            spec=runtime.spec.to_dict(),
            start_time_s=runtime.start_time_s,
            end_time_s=end_time,
            duration_s=max(0.0, end_time - runtime.start_time_s),
            wall_duration_s=max(0.0, time.monotonic() - runtime.start_wall),
            start_step=runtime.start_step,
            end_step=end_step,
            steps=max(0, end_step - runtime.start_step),
            start_pose=_json_value(runtime.start_pose),
            end_pose=_json_value(end_pose),
            goal_pose=_goal_dict(runtime.spec.goal_pose),
            goal_position_error_m=position_error,
            goal_heading_error_rad=heading_error,
            cargo_before=_json_value(runtime.cargo_before),
            cargo_after=_json_value(cargo_after),
            cargo_attached_before=runtime.cargo_attached_before,
            cargo_attached_after=attached_after,
            assist_used=assist_used,
            assist_reasons=tuple(assist_reasons),
            stop_command_sent=stop_command_sent,
            path=tuple(executed),
            path_points=len(executed),
            path_length_m=_path_length(executed),
            planned_path=tuple(planned),
            planned_path_points=len(planned),
            planned_path_length_m=_path_length(planned),
            gear_changes=_gear_changes(planned),
            min_clearance_m=minimum,
            max_tilt_deg=maximum_tilt,
            details=_json_value(details),
        )

    @staticmethod
    def _cargo_condition_error(
            when: str, expected: Optional[bool], actual: Optional[bool]
            ) -> Optional[str]:
        if expected is None:
            return None
        if actual is None:
            return (f"cargo-attached state unavailable for {when} "
                    f"condition (expected {expected})")
        if bool(actual) != bool(expected):
            return (f"cargo {when} condition failed: attached={actual}, "
                    f"expected {expected}")
        return None

    @staticmethod
    def _goal_errors(runtime: SkillRuntime, outcome: SkillOutcome
                     ) -> Tuple[Optional[float], Optional[float]]:
        position_error = outcome.goal_position_error_m
        heading_error = outcome.goal_heading_error_rad
        goal = runtime.spec.goal_pose
        if goal is None:
            return position_error, heading_error
        end_pose = _safe_pose(runtime.context, runtime.start_pose)
        if position_error is None:
            position_error = math.hypot(
                end_pose["x"] - goal[0], end_pose["y"] - goal[1])
        if heading_error is None:
            heading_error = abs(_wrap(end_pose["heading"] - goal[2]))
        return _optional_finite(position_error), _optional_finite(heading_error)

    @staticmethod
    def _goal_condition_error(
            spec: SkillSpec, position_error: Optional[float],
            heading_error: Optional[float]) -> Optional[str]:
        if not spec.enforce_goal:
            return None
        # Manipulation/verification skills usually have no vehicle pose goal.
        # They may still opt into an outcome-defined error (for example cargo
        # delivery XY error), in which case the corresponding tolerance below
        # remains enforceable.
        if (spec.goal_pose is None and position_error is None
                and heading_error is None):
            return None
        failures = []
        if spec.position_tolerance_m is not None:
            if position_error is None:
                if spec.goal_pose is not None:
                    failures.append("position goal error unavailable")
            elif position_error > spec.position_tolerance_m:
                failures.append(
                    f"position error {position_error:.3f}m > "
                    f"{spec.position_tolerance_m:.3f}m")
        if spec.heading_tolerance_rad is not None:
            if heading_error is None:
                if spec.goal_pose is not None:
                    failures.append("heading goal error unavailable")
            elif heading_error > spec.heading_tolerance_rad:
                failures.append(
                    f"heading error {math.degrees(heading_error):.2f}deg > "
                    f"{math.degrees(spec.heading_tolerance_rad):.2f}deg")
        return "; ".join(failures) if failures else None


# ---------------------------------------------------------------------------
# Standard forklift skill registry and spec helpers


STANDARD_SKILLS: Tuple[SkillDefinition, ...] = (
    SkillDefinition("nav_to_pose", "nav_to_pose", goal_required=True),
    SkillDefinition("align_to_pose", "align_to_pose", goal_required=True),
    SkillDefinition("dock_linear", "dock_linear", goal_required=True),
    SkillDefinition("set_fork_height", "set_fork_height"),
    SkillDefinition("acquire_cargo", "acquire_cargo",
                    cargo_before=False, cargo_after=True),
    SkillDefinition("verify_cargo", "verify_cargo", cargo_before=True,
                    cargo_after=True),
    SkillDefinition("reverse_distance", "reverse_distance"),
    SkillDefinition("turn_to_heading", "turn_to_heading"),
    SkillDefinition("reverse_line_to", "reverse_line_to"),
    SkillDefinition("release_cargo", "release_cargo",
                    cargo_before=True, cargo_after=False),
    SkillDefinition("verify_delivery", "verify_delivery", cargo_before=False,
                    cargo_after=False),
    SkillDefinition("settle", "settle"),
)


def build_standard_executor(context: AtomicContext) -> SkillExecutor:
    """Create an executor with the canonical A4-to-B4 skill vocabulary."""
    executor = SkillExecutor(context)
    for definition in STANDARD_SKILLS:
        executor.register(definition)
    return executor


def nav_to_pose_spec(
        goal_pose: Sequence[float], *, timeout_s: float = 90.0,
        max_steps: Optional[int] = 6000, allow_reverse: bool = False,
        loaded: Optional[bool] = None, allow_assist: bool = False,
        position_tolerance_m: float = 0.25,
        heading_tolerance_rad: float = math.radians(5.0),
        **planner_params: Any) -> SkillSpec:
    """Explicit request contract for the costmap/Hybrid-A* nav skill.

    The registered ``nav_to_pose`` callback owns planning and tracking.  It
    should return the planned path and minimum clearance in ``SkillOutcome``
    and call ``runtime.checkpoint`` inside the tracking loop.
    """
    params = {
        "allow_reverse": bool(allow_reverse),
        "loaded": loaded,
        **planner_params,
    }
    return SkillSpec(
        name="nav_to_pose",
        goal_pose=_normalise_goal(goal_pose),
        timeout_s=timeout_s,
        max_steps=max_steps,
        params=params,
        position_tolerance_m=position_tolerance_m,
        heading_tolerance_rad=heading_tolerance_rad,
        allow_assist=allow_assist,
        require_cargo_before=loaded,
        require_cargo_after=loaded,
    )


# ---------------------------------------------------------------------------
# Normalisation helpers


def _wrap(angle: float) -> float:
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def _normalise_goal(goal: Any) -> Tuple[float, float, float]:
    if isinstance(goal, Mapping):
        values = (goal.get("x"), goal.get("y"), goal.get("heading"))
    else:
        values = tuple(goal)
        if len(values) == 4:
            # Collector pose tuple: x, y, yaw, heading.
            values = (values[0], values[1], values[3])
    if len(values) != 3:
        raise ValueError("goal_pose must be (x, y, heading)")
    result = tuple(float(value) for value in values)
    if not all(math.isfinite(value) for value in result):
        raise ValueError("goal_pose values must be finite")
    return result[0], result[1], _wrap(result[2])


def _normalise_pose(pose: Any) -> Dict[str, float]:
    if isinstance(pose, Mapping):
        x, y = pose.get("x"), pose.get("y")
        heading = pose.get("heading")
        yaw = pose.get("yaw")
        if heading is None and yaw is not None:
            heading = _wrap(float(yaw) + math.pi)
    else:
        values = tuple(pose)
        if len(values) == 4:
            x, y, yaw, heading = values
        elif len(values) == 3:
            x, y, heading = values
            yaw = _wrap(float(heading) - math.pi)
        else:
            raise ValueError("pose must be (x,y,heading), (x,y,yaw,heading), or mapping")
    x, y, heading = float(x), float(y), float(heading)
    yaw = _wrap(heading - math.pi) if yaw is None else float(yaw)
    if not all(math.isfinite(value) for value in (x, y, yaw, heading)):
        raise ValueError("pose contains non-finite values")
    return {"x": x, "y": y, "yaw": _wrap(yaw), "heading": _wrap(heading)}


def _goal_dict(goal: Optional[Sequence[float]]) -> Optional[Dict[str, float]]:
    if goal is None:
        return None
    return {"x": float(goal[0]), "y": float(goal[1]),
            "heading": _wrap(float(goal[2]))}


def _normalise_path(path: Optional[Sequence[Any]]) -> List[Dict[str, Any]]:
    if path is None:
        return []
    result = []
    for raw in path:
        if isinstance(raw, Mapping):
            pose = _normalise_pose(raw)
            item = {"x": pose["x"], "y": pose["y"],
                    "heading": pose["heading"]}
            for key in ("gear", "time_s", "step"):
                if key in raw and raw[key] is not None:
                    item[key] = _json_value(raw[key])
        else:
            values = tuple(raw)
            if len(values) < 3:
                raise ValueError("path point must contain x, y, heading")
            item = {"x": float(values[0]), "y": float(values[1]),
                    "heading": _wrap(float(values[2]))}
            if len(values) >= 4:
                item["gear"] = int(values[3])
        result.append(item)
    return result


def _path_length(path: Sequence[Mapping[str, Any]]) -> float:
    return float(sum(
        math.hypot(path[index]["x"] - path[index - 1]["x"],
                   path[index]["y"] - path[index - 1]["y"])
        for index in range(1, len(path))))


def _gear_changes(path: Sequence[Mapping[str, Any]]) -> int:
    gears = [point.get("gear") for point in path if point.get("gear") is not None]
    return sum(gears[index] != gears[index - 1]
               for index in range(1, len(gears)))


def _optional_finite(value: Any) -> Optional[float]:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _minimum_optional(*values: Optional[float]) -> Optional[float]:
    finite = [float(value) for value in values
              if value is not None and math.isfinite(float(value))]
    return min(finite) if finite else None


def _maximum_optional(*values: Optional[float]) -> Optional[float]:
    finite = [abs(float(value)) for value in values
              if value is not None and math.isfinite(float(value))]
    return max(finite) if finite else None


def _assist_changed(before: Any, after: Any) -> bool:
    if before is None or after is None:
        return False
    if isinstance(before, bool) and isinstance(after, bool):
        return (not before) and after
    try:
        if isinstance(before, (int, float)) and isinstance(after, (int, float)):
            return float(after) > float(before)
        return after != before
    except Exception:
        return False


def _safe_call(callback: Callable[[], Any], fallback: Any) -> Any:
    try:
        return callback()
    except Exception:
        return fallback


def _safe_pose(context: AtomicContext, fallback: Mapping[str, Any]
               ) -> Dict[str, float]:
    try:
        return context.pose_snapshot()
    except Exception:
        return dict(fallback)


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_value(item) for item in value]
    # Numpy scalars/arrays are accepted without making numpy a dependency.
    if hasattr(value, "item"):
        try:
            return _json_value(value.item())
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            return _json_value(value.tolist())
        except Exception:
            pass
    return str(value)


# ---------------------------------------------------------------------------
# Dependency-free self-test


def _self_test() -> None:
    state = {
        "pose": [0.0, 0.0, -math.pi, 0.0],
        "time": 0.0,
        "step": 0,
        "cargo": False,
        "assist": 0,
        "stops": 0,
        "active_seen": False,
    }

    def stop() -> None:
        state["stops"] += 1

    context = AtomicContext(
        get_pose=lambda: tuple(state["pose"]),
        sim_time=lambda: state["time"],
        step_count=lambda: state["step"],
        emergency_stop=stop,
        cargo_state=lambda: {"attached": state["cargo"], "id": "test-pallet"},
        cargo_attached=lambda: state["cargo"],
        clearance_m=lambda pose: 1.5 - 0.1 * pose["x"],
        tilt_deg=lambda: 0.25,
        assist_token=lambda: state["assist"],
    )

    executor = build_standard_executor(context)

    def nav(spec: SkillSpec, runtime: SkillRuntime,
            _context: AtomicContext) -> SkillOutcome:
        planned = []
        for index in range(1, 6):
            state["pose"][0] = index / 5.0
            state["time"] += 0.1
            state["step"] += 6
            planned.append((state["pose"][0], 0.0, 0.0, 1))
            runtime.checkpoint("tracking", details={"index": index})
            state["active_seen"] = (
                state["active_seen"] or executor.active_skill == "nav_to_pose"
                and executor.active_skill_step == state["step"])
        return SkillOutcome(planned_path=planned, min_clearance_m=1.4)

    def acquire(_spec: SkillSpec, runtime: SkillRuntime,
                _context: AtomicContext) -> None:
        runtime.set_progress("attaching")
        state["cargo"] = True
        state["time"] += 0.05
        state["step"] += 3
        runtime.checkpoint()

    context.register_callback("nav_to_pose", nav)
    context.register_callback("acquire_cargo", acquire)
    executor.assert_ready([
        nav_to_pose_spec((1.0, 0.0, 0.0), loaded=False),
        SkillSpec("acquire_cargo", position_tolerance_m=None,
                  heading_tolerance_rad=None),
    ])
    nav_result = executor.run(nav_to_pose_spec(
        (1.0, 0.0, 0.0), loaded=False, timeout_s=2.0,
        max_steps=60, position_tolerance_m=0.01,
        heading_tolerance_rad=0.01))
    assert nav_result.success and nav_result.steps == 30
    assert nav_result.path_points >= 2 and nav_result.planned_path_points == 5
    assert nav_result.min_clearance_m is not None
    assert nav_result.goal_position_error_m == 0.0
    assert state["active_seen"]
    cargo_result = executor.run(SkillSpec(
        "acquire_cargo", timeout_s=1.0, max_steps=10,
        position_tolerance_m=None, heading_tolerance_rad=None))
    assert cargo_result.cargo_attached_before is False
    assert cargo_result.cargo_attached_after is True
    json.dumps(executor.telemetry(), allow_nan=False)

    # The first failure must stop, be traced, and permanently latch execution.
    failed_context = AtomicContext(
        get_pose=lambda: (0.0, 0.0, -math.pi, 0.0),
        sim_time=lambda: 0.0,
        step_count=lambda: 0,
        emergency_stop=stop,
        callbacks={"settle": lambda *_: SkillOutcome(
            ok=False, reason="injected self-test failure")},
    )
    failed_executor = build_standard_executor(failed_context)
    try:
        failed_executor.run(SkillSpec(
            "settle", position_tolerance_m=None,
            heading_tolerance_rad=None))
        raise AssertionError("failed skill unexpectedly returned")
    except SkillFailed as exc:
        assert exc.result.failure_kind == "controller"
        assert exc.result.stop_command_sent
    assert failed_executor.halted and len(failed_executor.trace) == 1
    try:
        failed_executor.run(SkillSpec(
            "settle", position_tolerance_m=None,
            heading_tolerance_rad=None))
        raise AssertionError("halted executor unexpectedly continued")
    except ExecutorHalted:
        pass
    json.dumps(failed_executor.telemetry(), allow_nan=False)


if __name__ == "__main__":
    _self_test()
    print("atomic_skills self-test: PASS")

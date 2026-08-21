"""Choose the next atomic skill at runtime from observations.

Phase 1 of removing the pre-planned 18-step script: the task still owns a
*vocabulary* of instantiated skills (the same templates, parameterised from
the map and the two slots), but the execution order is decided step by step
by a policy that only sees what a supervisor could see -- the estimated pose,
the load sensor, and the outcome of the previous skill.  Nothing indexes into
a fixed sequence.

The policy here is a rule table over geometric predicates.  It exists to
prove the propose -> veto -> execute -> observe loop and to write decision
records for behaviour-cloning data; a learned selector replaces `RulePolicy`
without touching the loop.

The veto layer ("Can") reuses the validators the scripted path already
trusts: cargo preconditions and, for navigation, a resolvable planning goal
on the static costmap.  A vetoed proposal is a policy bug and fails closed.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Optional

from atomic_skills import SkillExecutor, SkillSpec
from nav_planner import resolve_planning_goal, wrap

SELECTOR_ENV = "FORKSENTINEL_SKILL_SELECTOR"

# The instantiated vocabulary, in the order build_fulltask_specs emits it.
# Order is used only to *name* the pool entries; execution order is the
# policy's decision.
POOL_ROLES = (
    "nav_pickup", "align_pickup", "fork_pickup", "dock_pickup",
    "acquire", "reverse_pickup", "turn_north", "reverse_transit",
    "verify_cargo", "turn_east", "nav_place", "align_place",
    "dock_place", "release", "reverse_place", "fork_restore",
    "settle", "verify_delivery",
)

_EXPECTED_NAMES = (
    "nav_to_pose", "align_to_pose", "set_fork_height", "dock_linear",
    "acquire_cargo", "reverse_distance", "turn_to_heading",
    "reverse_line_to", "verify_cargo", "turn_to_heading", "nav_to_pose",
    "align_to_pose", "dock_linear", "release_cargo", "reverse_distance",
    "set_fork_height", "settle", "verify_delivery",
)

_DECISIONS: list[dict[str, Any]] = []


def classify_pool(specs: list[SkillSpec]) -> dict[str, SkillSpec]:
    """Name each instantiated skill; fail on vocabulary drift."""
    names = tuple(spec.name for spec in specs)
    if names != _EXPECTED_NAMES:
        raise RuntimeError(
            f"skill pool drifted from the expected vocabulary: {names}")
    return dict(zip(POOL_ROLES, specs))


@dataclass(frozen=True)
class Observation:
    """What the selector is allowed to see."""

    x: float
    y: float
    heading: float
    cargo: bool
    last_role: Optional[str]

    def near(self, goal, radius_m: float) -> bool:
        return math.hypot(self.x - goal[0], self.y - goal[1]) <= radius_m

    def facing(self, heading: float, tolerance_deg: float = 30.0) -> bool:
        return abs(wrap(self.heading - heading)) <= math.radians(tolerance_deg)


class RulePolicy:
    """Observation-driven skill selection over the instantiated pool.

    Deliberately has no step counter and no copy of the canonical order:
    every branch is a predicate on the observation.  ``last_role`` is the
    one piece of memory (equivalent to an RNN's hidden state) and is only
    used where geometry alone cannot distinguish adjacent states
    (fork-height / settle / verify chains, which do not move the truck).
    """

    def __init__(self, pool: Mapping[str, SkillSpec]) -> None:
        self.pool = pool
        goal = {role: spec.goal_pose for role, spec in pool.items()}
        self.g_nav_pickup = goal["nav_pickup"]
        self.g_align_pickup = goal["align_pickup"]
        self.g_dock_pickup = goal["dock_pickup"]
        self.g_reverse_pickup = goal["reverse_pickup"]
        self.g_nav_place = goal["nav_place"]
        self.g_align_place = goal["align_place"]
        self.g_dock_place = goal["dock_place"]
        self.west = self.g_align_pickup[2]
        self.east = self.g_align_place[2]
        self.north = self.g_nav_pickup[2]

    def decide(self, obs: Observation) -> Optional[str]:
        if obs.last_role == "verify_delivery":
            return None

        if not obs.cargo:
            # Deep in the source slot with the tines under the pallet.
            if obs.near(self.g_dock_pickup, 0.35) and obs.facing(self.west):
                return "acquire"
            # After the placement: back out, restore forks, settle, verify.
            if obs.last_role == "release":
                return "reverse_place"
            if obs.last_role == "reverse_place":
                return "fork_restore"
            if obs.last_role == "fork_restore":
                return "settle"
            if obs.last_role == "settle":
                return "verify_delivery"
            # At the pickup mouth, facing the pallet.
            if obs.near(self.g_align_pickup, 0.45) and obs.facing(self.west):
                if obs.last_role == "fork_pickup":
                    return "dock_pickup"
                return "fork_pickup"
            # At the pre-turn point south of the slot, still on the aisle
            # heading: the 90 deg turn belongs to the measured arc, never to
            # an in-place yaw at the mouth.
            if obs.near(self.g_nav_pickup, 0.55) and obs.facing(self.north):
                return "align_pickup"
            return "nav_pickup"

        # Carrying.
        if obs.near(self.g_dock_pickup, 0.35) and obs.facing(self.west):
            return "reverse_pickup"
        if obs.near(self.g_reverse_pickup, 0.50) and obs.facing(self.west):
            return "turn_north"
        if obs.near(self.g_dock_place, 0.40) and obs.facing(self.east):
            return "release"
        if obs.near(self.g_align_place, 0.50) and obs.facing(self.east):
            return "dock_place"
        if obs.near(self.g_nav_place, 0.55) and obs.facing(self.north):
            return "align_place"
        if obs.x < 0.0 and obs.facing(self.north):
            if obs.y > 10.0:
                return "reverse_transit"
            if obs.last_role != "verify_cargo":
                return "verify_cargo"
            return "turn_east"
        if obs.x < 0.0 and obs.facing(self.east, 40.0):
            return "nav_place"
        raise RuntimeError(
            f"policy has no rule for observation {obs}; refusing to guess")


class DTSelectorPolicy:
    """Learned selector: a Decision-Transformer-style classifier.

    Same contract as RulePolicy.  Termination stays a rule -- after a
    successful verify_delivery there is nothing left to classify -- and the
    veto layer stays outside, so the model only ever ranks the vocabulary.
    """

    def __init__(self, pool: Mapping[str, SkillSpec], checkpoint: str,
                 src_xy, dst_xy) -> None:
        from skill_selector import ROLES, SequentialSelector, encode_observation
        if tuple(POOL_ROLES) != tuple(ROLES):
            raise RuntimeError("selector role vocabulary drifted from pool")
        self.pool = pool
        self.src_xy = (float(src_xy[0]), float(src_xy[1]))
        self.dst_xy = (float(dst_xy[0]), float(dst_xy[1]))
        self.selector = SequentialSelector(checkpoint)
        self.encode = encode_observation
        self.roles = ROLES
        self._last_index: Optional[int] = None

    def decide(self, obs: Observation) -> Optional[str]:
        if obs.last_role == "verify_delivery":
            return None
        features = self.encode(obs.x, obs.y, obs.heading, obs.cargo,
                               self.src_xy, self.dst_xy)
        index, _logits = self.selector.step(features, self._last_index)
        self._last_index = index
        return self.roles[index]


def _veto_reason(ns: Mapping[str, Any], executor: SkillExecutor,
                 spec: SkillSpec, obs: Observation) -> Optional[str]:
    """The Can layer: reject proposals the world cannot take."""
    expected = spec.require_cargo_before
    if expected is not None and bool(expected) != obs.cargo:
        return (f"cargo precondition: skill expects "
                f"{'loaded' if expected else 'unloaded'}, truck is "
                f"{'loaded' if obs.cargo else 'unloaded'}")
    if spec.name == "nav_to_pose" and spec.goal_pose is not None:
        costmap = (ns.get("_ATOMIC_STATE") or {}).get("map")
        if costmap is not None:
            params = spec.params
            resolved = resolve_planning_goal(
                costmap,
                (obs.x, obs.y, obs.heading),
                spec.goal_pose,
                float(params.get("terminal_handoff_m", 0.0)),
                footprint={
                    "clearance": float(
                        params.get("planning_clearance_m", 0.15))},
            )
            if resolved is None:
                return "no free planning goal at the requested pose"
    return None


def policy_spec_stream(namespace: Mapping[str, Any],
                       executor: SkillExecutor,
                       specs: list[SkillSpec],
                       max_skills: int = 40) -> Iterator[SkillSpec]:
    """Yield the next skill to run, one observation at a time."""
    ns = namespace
    pool = classify_pool(list(specs))
    log = ns.get("log", print)
    checkpoint = os.environ.get(SELECTOR_ENV)
    if checkpoint:
        policy = DTSelectorPolicy(pool, checkpoint,
                                  ns["SRC"][:2], ns["DST"][:2])
        log(f"[policy] 使用学习选择器: {checkpoint}")
    else:
        policy = RulePolicy(pool)
    _DECISIONS.clear()
    _DECISIONS.append({"policy": type(policy).__name__,
                       "checkpoint": checkpoint})
    last_role: Optional[str] = None

    for _ in range(max_skills):
        x, y, _yaw, heading = ns["get_pose"]()
        cargo = bool(executor.context.cargo_attached())
        obs = Observation(x=float(x), y=float(y), heading=float(heading),
                          cargo=cargo, last_role=last_role)
        role = policy.decide(obs)
        record = {
            "sim_time_s": round(float(ns["sim_time"]), 3),
            "pose": [round(obs.x, 3), round(obs.y, 3),
                     round(math.degrees(obs.heading), 1)],
            "cargo": obs.cargo,
            "last_role": last_role,
            "chosen": role,
        }
        if role is None:
            record["done"] = True
            _DECISIONS.append(record)
            log("[policy] 任务完成判定: verify_delivery 已通过")
            return
        spec = pool[role]
        veto = _veto_reason(ns, executor, spec, obs)
        record["veto"] = veto
        _DECISIONS.append(record)
        log(f"[policy] pose=({obs.x:+.2f},{obs.y:+.2f},"
            f"{math.degrees(obs.heading):+.0f}deg) cargo={obs.cargo} "
            f"last={last_role} -> {role}"
            + (f" [VETO: {veto}]" if veto else ""))
        if veto is not None:
            raise RuntimeError(f"policy proposal {role} vetoed: {veto}")
        yield spec
        last_role = role

    raise RuntimeError(f"policy did not finish within {max_skills} skills")


def policy_telemetry() -> dict[str, Any]:
    return {
        "schema": "forksentinel_skill_policy_v1",
        "policy": "rule_table",
        "decisions": list(_DECISIONS),
    }

"""Core data types shared by the deterministic engine and the agent."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

Vec3 = tuple[float, float, float]
PREFERENCES = ("shortest", "clearance")


class NavError(Exception):
    """Base class for expected navigation errors."""


class MalformedInput(NavError):
    """Raised when a scene, session or request cannot be parsed."""


def as_number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MalformedInput(f"{what} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise MalformedInput(f"{what} must be finite, got {value!r}")
    return number


def as_vec3(value: Any, what: str) -> Vec3:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise MalformedInput(f"{what} must be an array of three numbers, got {value!r}")
    return (
        as_number(value[0], f"{what}[0]"),
        as_number(value[1], f"{what}[1]"),
        as_number(value[2], f"{what}[2]"),
    )


@dataclass(frozen=True)
class Obstacle:
    id: str
    lo: Vec3
    hi: Vec3

    def inflated(self, distance: float) -> "Obstacle":
        return Obstacle(
            self.id,
            tuple(v - distance for v in self.lo),  # type: ignore[return-value]
            tuple(v + distance for v in self.hi),  # type: ignore[return-value]
        )

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "min": list(self.lo), "max": list(self.hi)}

    @classmethod
    def from_dict(cls, data: Any, index: int) -> "Obstacle":
        if not isinstance(data, dict):
            raise MalformedInput(f"obstacles[{index}] must be an object")
        obstacle_id = data.get("id")
        if not isinstance(obstacle_id, str) or not obstacle_id.strip():
            raise MalformedInput(f"obstacles[{index}].id must be a non-empty string")
        lo = as_vec3(data.get("min"), f"obstacles[{index}].min")
        hi = as_vec3(data.get("max"), f"obstacles[{index}].max")
        for axis in range(3):
            if lo[axis] > hi[axis]:
                raise MalformedInput(
                    f"obstacles[{index}] has min > max on axis {axis}"
                )
        return cls(obstacle_id, lo, hi)


@dataclass
class Constraints:
    start: Vec3
    goal: Vec3
    bounds_min: Vec3
    bounds_max: Vec3
    max_altitude: float
    max_distance: float
    clearance: float
    obstacles: list[Obstacle] = field(default_factory=list)
    preference: str = "shortest"

    def clone(self) -> "Constraints":
        return Constraints(
            start=self.start,
            goal=self.goal,
            bounds_min=self.bounds_min,
            bounds_max=self.bounds_max,
            max_altitude=self.max_altitude,
            max_distance=self.max_distance,
            clearance=self.clearance,
            obstacles=list(self.obstacles),
            preference=self.preference,
        )

    def applied(self) -> dict[str, Any]:
        """The subset written to result.constraints_applied."""
        return {
            "start": list(self.start),
            "goal": list(self.goal),
            "max_altitude": self.max_altitude,
            "max_distance": self.max_distance,
            "clearance": self.clearance,
            "obstacle_ids": [obstacle.id for obstacle in self.obstacles],
            "obstacles": [obstacle.as_dict() for obstacle in self.obstacles],
        }

    def to_state(self) -> dict[str, Any]:
        return {
            "start": list(self.start),
            "goal": list(self.goal),
            "bounds": {"min": list(self.bounds_min), "max": list(self.bounds_max)},
            "max_altitude": self.max_altitude,
            "max_distance": self.max_distance,
            "clearance": self.clearance,
            "obstacles": [obstacle.as_dict() for obstacle in self.obstacles],
            "preference": self.preference,
        }

    @classmethod
    def from_state(cls, data: Any) -> "Constraints":
        return parse_constraints(data, fallback_id="session")[0]


@dataclass
class RouteRecord:
    id: str
    waypoints: list[Vec3]
    length: float
    min_clearance: float
    checks: dict[str, bool]
    failed: list[str]
    source: str = ""

    @property
    def valid(self) -> bool:
        return not self.failed and all(self.checks.values())

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "length_m": round(self.length, 3),
            "min_clearance_m": round(self.min_clearance, 3),
            "waypoints": len(self.waypoints),
            "source": self.source,
        }


@dataclass
class Proof:
    code: str
    reason: str
    kind: str = "proven"

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "code": self.code, "reason": self.reason}


@dataclass
class ErrorInfo:
    code: str
    message: str

    def as_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message}


def parse_constraints(data: Any, fallback_id: str = "scene") -> tuple[Constraints, str]:
    if not isinstance(data, dict):
        raise MalformedInput("scene must be a JSON object")
    bounds = data.get("bounds")
    if not isinstance(bounds, dict):
        raise MalformedInput("scene.bounds must be an object with min and max")
    bounds_min = as_vec3(bounds.get("min"), "bounds.min")
    bounds_max = as_vec3(bounds.get("max"), "bounds.max")
    for axis in range(3):
        if bounds_min[axis] > bounds_max[axis]:
            raise MalformedInput(f"bounds.min > bounds.max on axis {axis}")

    max_distance = as_number(data.get("max_distance"), "max_distance")
    if max_distance <= 0:
        raise MalformedInput("max_distance must be greater than zero")
    clearance = as_number(data.get("clearance"), "clearance")
    if clearance < 0:
        raise MalformedInput("clearance must be zero or greater")

    preference = data.get("preference") or "shortest"
    if preference not in PREFERENCES:
        raise MalformedInput(
            f"preference must be one of {list(PREFERENCES)}, got {preference!r}"
        )

    obstacles_raw = data.get("obstacles")
    if obstacles_raw is None:
        obstacles_raw = []
    if not isinstance(obstacles_raw, list):
        raise MalformedInput("scene.obstacles must be an array")
    obstacles = [
        Obstacle.from_dict(item, index) for index, item in enumerate(obstacles_raw)
    ]

    scene_id = data.get("id")
    if not isinstance(scene_id, str) or not scene_id.strip():
        scene_id = fallback_id

    constraints = Constraints(
        start=as_vec3(data.get("start"), "start"),
        goal=as_vec3(data.get("goal"), "goal"),
        bounds_min=bounds_min,
        bounds_max=bounds_max,
        max_altitude=as_number(data.get("max_altitude"), "max_altitude"),
        max_distance=max_distance,
        clearance=clearance,
        obstacles=obstacles,
        preference=preference,
    )
    return constraints, scene_id.strip()


def load_scene_file(path: str | Path) -> tuple[Constraints, str]:
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise MalformedInput(f"cannot read scene {path}: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise MalformedInput(f"scene {path} is not valid JSON: {exc}") from exc
    return parse_constraints(data, fallback_id=path.stem)

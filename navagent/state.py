"""Per-request mutable state shared by graph nodes and tools."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import Settings
from .distinctness import routes_distinct
from .events import EventLogger
from .geometry import sample_polyline
from .models import Constraints, ErrorInfo, Proof, RouteRecord, Vec3
from .ranking import rank_routes


def route_signature(waypoints: list[Vec3]) -> tuple[tuple[float, float, float], ...]:
    return tuple(tuple(round(value, 6) for value in point) for point in waypoints)


@dataclass
class RunContext:
    settings: Settings
    constraints: Constraints
    preference: str
    scene_id: str
    request: str
    out_path: Path
    scene_dir: Path
    events: EventLogger
    scene_path: Path | None = None
    model: Any = None
    tools: list[Any] = field(default_factory=list)
    tool_map: dict[str, Any] = field(default_factory=dict)
    system_prompt: str = ""
    attempts: int = 0
    max_attempts: int = 12
    routes: dict[str, RouteRecord] = field(default_factory=dict)
    rejected: dict[str, RouteRecord] = field(default_factory=dict)
    seen: set[tuple[tuple[float, float, float], ...]] = field(default_factory=set)
    samples: dict[str, list[Vec3]] = field(default_factory=dict)
    proof: Proof | None = None
    submitted: bool = False
    rationale: str = ""
    error: ErrorInfo | None = None
    finalized: bool = False
    force_finalize: bool = False
    last_result: dict[str, Any] | None = None
    llm_turns: int = 0
    tool_calls: int = 0
    nudges: int = 0
    tool_failures: dict[str, int] = field(default_factory=dict)

    def add_route(self, record: RouteRecord) -> bool:
        signature = route_signature(record.waypoints)
        if signature in self.seen:
            return False
        self.seen.add(signature)
        if record.valid:
            self.routes[record.id] = record
            self.samples[record.id] = sample_polyline(record.waypoints)
        else:
            self.rejected[record.id] = record
        return True

    def reset_routes(self) -> None:
        self.routes.clear()
        self.rejected.clear()
        self.seen.clear()
        self.samples.clear()
        self.proof = None

    def selected_routes(self) -> list[RouteRecord]:
        ordered = rank_routes(list(self.routes.values()), self.preference)
        selected: list[RouteRecord] = []
        for route in ordered:
            if all(
                routes_distinct(
                    route.waypoints,
                    other.waypoints,
                    first_samples=self.samples.get(route.id),
                    second_samples=self.samples.get(other.id),
                )
                for other in selected
            ):
                selected.append(route)
                if len(selected) == 3:
                    break
        return selected

    def summary(self) -> dict[str, Any]:
        selected = self.selected_routes()
        valid = rank_routes(list(self.routes.values()), self.preference)
        return {
            "scene_id": self.scene_id,
            "preference": self.preference,
            "constraints": self.constraints.applied(),
            "attempts_used": self.attempts,
            "attempts_remaining": max(0, self.max_attempts - self.attempts),
            "max_attempts": self.max_attempts,
            "valid_route_count": len(valid),
            "distinct_valid_count": len(selected),
            "selected_routes": [route.summary() for route in selected],
            "other_valid_routes": [route.summary() for route in valid[:6]],
            "rejected_count": len(self.rejected),
            "proof": self.proof.as_dict() if self.proof else None,
            "submitted": self.submitted,
        }

    def status_line(self) -> str:
        selected = self.selected_routes()
        parts = [
            f"preference={self.preference}",
            f"attempts={self.attempts}/{self.max_attempts}",
            f"distinct_valid={len(selected)}",
            f"valid={len(self.routes)}",
            f"rejected={len(self.rejected)}",
        ]
        if self.proof:
            parts.append(f"proof={self.proof.code}")
        return " | ".join(parts)

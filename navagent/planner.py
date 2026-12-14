"""Deterministic route generation: analytic detours plus 3D grid A*.

The generator never relies on the LLM for geometry. It returns candidate
polylines; every candidate is later validated segment-by-segment.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Iterable, Sequence

from .geometry import (
    clamp_point,
    clean_polyline,
    point_obstacles_distance,
    segment_obstacles_distance,
)
from .infeasibility import find_proof
from .models import Constraints, Vec3
from .validator import segment_is_valid

BASE_RESOLUTION = 0.25
FINE_RESOLUTION = 0.125
MAX_WAYPOINTS = 30
DEFAULT_MAX_CANDIDATES = 48
MAX_ASTAR_EXPANSIONS = 400_000


@dataclass(frozen=True)
class _Node:
    index: tuple[int, int, int]


class _Grid:
    def __init__(self, constraints: Constraints, margin: float, resolution: float):
        self.constraints = constraints
        self.margin = margin
        self.resolution = resolution
        self.lo = constraints.bounds_min
        self.hi = constraints.bounds_max
        self.n = tuple(
            int(math.floor((self.hi[axis] - self.lo[axis]) / resolution + 1e-9)) + 1
            for axis in range(3)
        )
        max_z = min(constraints.max_altitude, self.hi[2])
        if max_z < self.lo[2] - 1e-9:
            self.nz = 0
        else:
            self.nz = (
                int(math.floor((max_z - self.lo[2]) / resolution + 1e-9)) + 1
            )
        self.threshold = constraints.clearance + margin
        self._free_cache: dict[tuple[int, int, int], bool] = {}

    def point(self, index: tuple[int, int, int]) -> Vec3:
        return (
            self.lo[0] + index[0] * self.resolution,
            self.lo[1] + index[1] * self.resolution,
            self.lo[2] + index[2] * self.resolution,
        )

    def free(self, index: tuple[int, int, int]) -> bool:
        if any(index[axis] < 0 or index[axis] >= self.n[axis] for axis in range(3)):
            return False
        if index[2] >= self.nz:
            return False
        cached = self._free_cache.get(index)
        if cached is not None:
            return cached
        point = self.point(index)
        ok = all(
            point_obstacles_distance(point, [obstacle]) >= self.threshold - 1e-9
            for obstacle in self.constraints.obstacles
        )
        self._free_cache[index] = ok
        return ok

    def nearest_free(self, point: Vec3, radius: int = 2) -> list[tuple[int, int, int]]:
        center = [
            min(
                max(int(round((point[axis] - self.lo[axis]) / self.resolution)), 0),
                self.n[axis] - 1,
            )
            for axis in range(3)
        ]
        candidates: list[tuple[float, tuple[int, int, int]]] = []
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                for dz in range(-radius, radius + 1):
                    index = (center[0] + dx, center[1] + dy, center[2] + dz)
                    if not self.free(index):
                        continue
                    node_point = self.point(index)
                    distance_sq = sum(
                        (node_point[axis] - point[axis]) ** 2 for axis in range(3)
                    )
                    candidates.append((distance_sq, index))
        candidates.sort(key=lambda item: (item[0], item[1]))
        return [index for _, index in candidates[:6]]

    def search(
        self,
        start: tuple[int, int, int],
        goal: tuple[int, int, int],
        z_target: float,
        y_target: float | None,
    ) -> list[tuple[int, int, int]] | None:
        if start == goal:
            return [start]
        goal_point = self.point(goal)
        neighbours = (
            (1, 0, 0),
            (-1, 0, 0),
            (0, 1, 0),
            (0, -1, 0),
            (0, 0, 1),
            (0, 0, -1),
        )
        open_heap: list[tuple[float, float, tuple[int, int, int]]] = []
        g_score = {start: 0.0}
        parent: dict[tuple[int, int, int], tuple[int, int, int]] = {}
        heapq.heappush(open_heap, (0.0, 0.0, start))
        expansions = 0
        while open_heap:
            _, current_g, current = heapq.heappop(open_heap)
            if current_g > g_score.get(current, math.inf) + 1e-12:
                continue
            if current == goal:
                path = [current]
                while path[-1] in parent:
                    path.append(parent[path[-1]])
                path.reverse()
                return path
            expansions += 1
            if expansions > MAX_ASTAR_EXPANSIONS:
                return None
            current_point = self.point(current)
            for offset in neighbours:
                neighbour = (
                    current[0] + offset[0],
                    current[1] + offset[1],
                    current[2] + offset[2],
                )
                if not self.free(neighbour):
                    continue
                neighbour_point = self.point(neighbour)
                step = self.resolution
                if y_target is not None:
                    step += 0.10 * abs(neighbour_point[1] - y_target)
                step += 0.15 * abs(neighbour_point[2] - z_target)
                tentative = current_g + step
                if tentative >= g_score.get(neighbour, math.inf) - 1e-12:
                    continue
                g_score[neighbour] = tentative
                parent[neighbour] = current
                heuristic = math.dist(neighbour_point, goal_point)
                heapq.heappush(open_heap, (tentative + heuristic, tentative, neighbour))
        return None


def _connector_ok(constraints: Constraints, start: Vec3, end: Vec3) -> bool:
    return segment_is_valid(constraints, start, end, constraints.clearance)


def _smooth(
    waypoints: Sequence[Vec3], constraints: Constraints, margin: float
) -> list[Vec3]:
    required = constraints.clearance + max(0.0, margin - 0.2)
    points = list(waypoints)
    if len(points) <= 2:
        return points
    result = [points[0]]
    index = 0
    while index < len(points) - 1:
        next_index = len(points) - 1
        while next_index > index + 1:
            if segment_is_valid(constraints, points[index], points[next_index], required):
                break
            next_index -= 1
        result.append(points[next_index])
        index = next_index
    return clean_polyline(result)


def _astar(
    grid: _Grid,
    constraints: Constraints,
    z_target: float,
    y_target: float | None,
) -> list[Vec3] | None:
    starts = grid.nearest_free(constraints.start)
    goals = grid.nearest_free(constraints.goal)
    for start_index in starts:
        start_point = grid.point(start_index)
        if not _connector_ok(constraints, constraints.start, start_point):
            continue
        for goal_index in goals:
            goal_point = grid.point(goal_index)
            if not _connector_ok(constraints, goal_point, constraints.goal):
                continue
            path = grid.search(start_index, goal_index, z_target, y_target)
            if not path:
                continue
            waypoints = clean_polyline(
                [constraints.start] + [grid.point(index) for index in path] + [constraints.goal]
            )
            waypoints = _smooth(waypoints, constraints, grid.margin)
            if 2 <= len(waypoints) <= MAX_WAYPOINTS:
                return waypoints
    return None


def _bound_face_routes(constraints: Constraints) -> list[list[Vec3]]:
    routes: list[list[Vec3]] = []
    for axis in (1, 2):
        for extreme, direction in (
            (constraints.bounds_min[axis], 1.0),
            (constraints.bounds_max[axis], -1.0),
        ):
            for offset in (0.0, 0.5, 1.5, 3.0):
                value = extreme + direction * offset
                if axis == 2:
                    value = min(value, constraints.max_altitude)
                if value < constraints.bounds_min[axis] - 1e-9:
                    continue
                if value > constraints.bounds_max[axis] + 1e-9:
                    continue
                first = list(constraints.start)
                second = list(constraints.goal)
                first[axis] = value
                second[axis] = value
                routes.append(
                    [constraints.start, tuple(first), tuple(second), constraints.goal]
                )
    return routes


def _obstacle_detours(constraints: Constraints) -> list[list[Vec3]]:
    routes: list[list[Vec3]] = []
    for obstacle in constraints.obstacles:
        lo = [obstacle.lo[axis] - constraints.clearance for axis in range(3)]
        hi = [obstacle.hi[axis] + constraints.clearance for axis in range(3)]
        for axis in (0, 1, 2):
            for side in (-1.0, 1.0):
                for margin in (0.1, 0.5, 1.5):
                    value = lo[axis] - margin if side < 0 else hi[axis] + margin
                    if axis == 2 and value > constraints.max_altitude + 1e-9:
                        continue
                    if value < constraints.bounds_min[axis] - 1e-9:
                        continue
                    if value > constraints.bounds_max[axis] + 1e-9:
                        continue
                    crossing_axis = 1 if axis == 0 else 0
                    remaining = 3 - axis - crossing_axis
                    remaining_values = [constraints.start[remaining]]
                    if remaining == 2:
                        remaining_values.extend(
                            [
                                constraints.bounds_min[2] + 0.05,
                                min(constraints.bounds_max[2], constraints.max_altitude)
                                - 0.05,
                            ]
                        )
                    else:
                        remaining_values.extend(
                            [
                                constraints.bounds_min[remaining] + 0.05,
                                constraints.bounds_max[remaining] - 0.05,
                            ]
                        )
                    for remaining_value in remaining_values:
                        remaining_value = min(
                            max(remaining_value, constraints.bounds_min[remaining]),
                            constraints.bounds_max[remaining],
                        )
                        if remaining == 2:
                            remaining_value = min(
                                remaining_value, constraints.max_altitude
                            )
                        if remaining_value < constraints.bounds_min[remaining] - 1e-9:
                            continue
                        first = [0.0, 0.0, 0.0]
                        second = [0.0, 0.0, 0.0]
                        first[axis] = second[axis] = value
                        first[remaining] = second[remaining] = remaining_value
                        first[crossing_axis] = min(
                            max(
                                lo[crossing_axis] - margin,
                                constraints.bounds_min[crossing_axis],
                            ),
                            constraints.bounds_max[crossing_axis],
                        )
                        second[crossing_axis] = min(
                            max(
                                hi[crossing_axis] + margin,
                                constraints.bounds_min[crossing_axis],
                            ),
                            constraints.bounds_max[crossing_axis],
                        )
                        routes.append(
                            [
                                constraints.start,
                                tuple(first),
                                tuple(second),
                                constraints.goal,
                            ]
                        )
    return routes


def _endpoint_extra(constraints: Constraints) -> float:
    if not constraints.obstacles:
        return 3.0
    extras = [
        point_obstacles_distance(point, constraints.obstacles) - constraints.clearance
        for point in (constraints.start, constraints.goal)
    ]
    return max(0.0, min(min(extras), 5.0))


def _z_targets(constraints: Constraints, hint: str) -> list[float]:
    upper = min(constraints.bounds_max[2], constraints.max_altitude)
    if upper < constraints.bounds_min[2] - 1e-9:
        return []
    low = constraints.bounds_min[2] + 0.05
    high = upper - 0.05
    start_z = min(max(constraints.start[2], constraints.bounds_min[2]), upper)
    if hint == "above":
        values = [high]
    elif hint == "low":
        values = [low]
    else:
        values = [start_z, low, high]
    unique: list[float] = []
    for value in values:
        if value < constraints.bounds_min[2] - 1e-9:
            continue
        if value > upper + 1e-9:
            continue
        if not any(abs(value - other) < 1e-9 for other in unique):
            unique.append(value)
    return unique


def _y_target(constraints: Constraints, hint: str) -> float | None:
    if hint == "north":
        return constraints.bounds_max[1] - 0.05
    if hint == "south":
        return constraints.bounds_min[1] + 0.05
    return None


def _max_feasible_margin(constraints: Constraints, resolution: float) -> float:
    extra = _endpoint_extra(constraints)
    if extra <= 1e-6:
        return 0.0

    def feasible(margin: float) -> bool:
        grid = _Grid(constraints, margin, resolution)
        return _astar(grid, constraints, constraints.start[2], None) is not None

    if feasible(extra):
        return extra
    low, high = 0.0, extra
    for _ in range(5):
        middle = (low + high) / 2.0
        if feasible(middle):
            low = middle
        else:
            high = middle
    return low


def _margins(constraints: Constraints, strategy: str) -> list[float]:
    extra = _endpoint_extra(constraints)
    if strategy == "clearance":
        best = _max_feasible_margin(constraints, BASE_RESOLUTION)
        values = [best, best * 0.75, best * 0.5, min(1.0, best), 0.05]
    elif strategy == "shortest":
        values = [0.05, min(0.5, extra)]
    else:
        values = [0.05, min(0.75, extra), min(1.5, extra), extra * 0.6, extra]
    values.append(0.0 if extra < 0.05 else 0.05)
    unique: list[float] = []
    for value in values:
        value = max(0.0, min(value, extra + 1e-6))
        value = round(value, 4)
        if not any(abs(value - other) < 1e-9 for other in unique):
            unique.append(value)
    return sorted(unique)


def _signature(waypoints: Iterable[Vec3]) -> tuple[tuple[float, float, float], ...]:
    return tuple(tuple(round(value, 6) for value in point) for point in waypoints)


def generate_candidates(
    constraints: Constraints,
    strategy: str = "auto",
    hint: str = "none",
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    seed: int = 7,
) -> list[list[Vec3]]:
    """Generate distinct candidate polylines. Validation happens elsewhere."""
    del seed  # reserved for future randomised strategies; deterministic today
    if strategy == "direct":
        return [[constraints.start, constraints.goal]]
    if find_proof(constraints) is not None:
        return []

    candidates: list[list[Vec3]] = []
    margins = _margins(constraints, strategy)
    z_targets = _z_targets(constraints, hint)
    y_target = _y_target(constraints, hint)
    grids: dict[float, _Grid] = {}
    found_astar = False
    for margin in margins:
        if margin not in grids:
            grids[margin] = _Grid(constraints, margin, BASE_RESOLUTION)
        for z_target in z_targets:
            route = _astar(grids[margin], constraints, z_target, y_target)
            if route:
                candidates.append(route)
                found_astar = True

    if not found_astar:
        for margin in sorted({0.05, min(0.5, _endpoint_extra(constraints))}):
            grid = _Grid(constraints, margin, FINE_RESOLUTION)
            for z_target in z_targets:
                route = _astar(grid, constraints, z_target, y_target)
                if route:
                    candidates.append(route)

    candidates.extend(_bound_face_routes(constraints))
    candidates.extend(_obstacle_detours(constraints))

    unique: list[list[Vec3]] = []
    seen: set[tuple[tuple[float, float, float], ...]] = set()
    for route in candidates:
        cleaned = clean_polyline(route)
        if not 2 <= len(cleaned) <= MAX_WAYPOINTS:
            continue
        signature = _signature(cleaned)
        if signature in seen:
            continue
        seen.add(signature)
        unique.append(cleaned)
        if len(unique) >= max_candidates:
            break
    return unique

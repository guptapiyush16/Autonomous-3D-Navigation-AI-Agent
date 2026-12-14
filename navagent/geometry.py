"""Exact-enough geometric primitives for the navigation rules.

Distances are Euclidean metres. A segment/box minimum is found by minimising
the (convex) squared point-to-box distance over the segment with ternary
search, which lets us validate whole segments rather than just waypoints.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

from .models import Constraints, Obstacle, Vec3

EPS = 1e-9


def subtract(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def distance(a: Vec3, b: Vec3) -> float:
    return math.sqrt(
        (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2
    )


def point_box_distance(point: Vec3, obstacle: Obstacle) -> float:
    total = 0.0
    for axis in range(3):
        lo = obstacle.lo[axis]
        hi = obstacle.hi[axis]
        value = point[axis]
        if value < lo:
            delta = lo - value
        elif value > hi:
            delta = value - hi
        else:
            continue
        total += delta * delta
    return math.sqrt(total)


def point_obstacles_distance(point: Vec3, obstacles: Sequence[Obstacle]) -> float:
    if not obstacles:
        return math.inf
    return min(point_box_distance(point, obstacle) for obstacle in obstacles)


def segment_box_distance(
    start: Vec3, end: Vec3, obstacle: Obstacle, iterations: int = 80
) -> float:
    delta = (end[0] - start[0], end[1] - start[1], end[2] - start[2])

    def squared(t: float) -> float:
        point = (
            start[0] + t * delta[0],
            start[1] + t * delta[1],
            start[2] + t * delta[2],
        )
        return point_box_distance(point, obstacle) ** 2

    lo, hi = 0.0, 1.0
    for _ in range(iterations):
        third = (hi - lo) / 3.0
        m1 = lo + third
        m2 = hi - third
        if squared(m1) <= squared(m2):
            hi = m2
        else:
            lo = m1
    return math.sqrt(max(0.0, squared((lo + hi) / 2.0)))


def segment_obstacles_distance(
    start: Vec3, end: Vec3, obstacles: Sequence[Obstacle]
) -> float:
    if not obstacles:
        return math.inf
    return min(
        segment_box_distance(start, end, obstacle) for obstacle in obstacles
    )


def polyline_length(waypoints: Sequence[Vec3]) -> float:
    return sum(
        distance(waypoints[index], waypoints[index + 1])
        for index in range(len(waypoints) - 1)
    )


def polyline_min_clearance(
    waypoints: Sequence[Vec3], obstacles: Sequence[Obstacle]
) -> float:
    if not obstacles:
        return math.inf
    minimum = math.inf
    for index in range(len(waypoints) - 1):
        value = segment_obstacles_distance(
            waypoints[index], waypoints[index + 1], obstacles
        )
        minimum = min(minimum, value)
    return minimum


def sample_polyline(waypoints: Sequence[Vec3], step: float = 0.02) -> list[Vec3]:
    """Sample along each segment every ``step`` metres (endpoints included)."""
    if not waypoints:
        return []
    points: list[Vec3] = []
    for index in range(len(waypoints) - 1):
        start = waypoints[index]
        end = waypoints[index + 1]
        length = distance(start, end)
        count = max(1, int(math.ceil(length / step)))
        for step_index in range(count):
            t = step_index / count
            points.append(
                (
                    start[0] + t * (end[0] - start[0]),
                    start[1] + t * (end[1] - start[1]),
                    start[2] + t * (end[2] - start[2]),
                )
            )
    points.append(waypoints[-1])
    return points


def in_bounds(point: Vec3, constraints: Constraints, eps: float = EPS) -> bool:
    for axis in range(3):
        if point[axis] < constraints.bounds_min[axis] - eps:
            return False
        if point[axis] > constraints.bounds_max[axis] + eps:
            return False
    return True


def clamp_point(point: Vec3, constraints: Constraints) -> Vec3:
    return (
        min(max(point[0], constraints.bounds_min[0]), constraints.bounds_max[0]),
        min(max(point[1], constraints.bounds_min[1]), constraints.bounds_max[1]),
        min(max(point[2], constraints.bounds_min[2]), constraints.bounds_max[2]),
    )


def clean_polyline(waypoints: Iterable[Vec3]) -> list[Vec3]:
    cleaned: list[Vec3] = []
    for point in waypoints:
        point = (float(point[0]), float(point[1]), float(point[2]))
        if not cleaned or distance(cleaned[-1], point) > 1e-12:
            cleaned.append(point)
    return cleaned

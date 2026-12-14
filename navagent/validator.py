"""Segment-level route validation and metrics."""
from __future__ import annotations

import math
from typing import Any, Sequence

from .geometry import (
    in_bounds,
    polyline_length,
    polyline_min_clearance,
    segment_obstacles_distance,
)
from .models import Constraints, RouteRecord, Vec3

CLEARANCE_EPS = 1e-6
DISTANCE_EPS = 1e-6
BOUNDS_EPS = 1e-9
CHECK_ORDER = ("obstacle_clearance", "bounds", "altitude", "distance")


def _coerce_waypoints(raw: Any) -> tuple[list[Vec3], bool]:
    if not isinstance(raw, (list, tuple)):
        return [], False
    points: list[Vec3] = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            return points, False
        try:
            point = (float(item[0]), float(item[1]), float(item[2]))
        except (TypeError, ValueError):
            return points, False
        if not all(math.isfinite(value) for value in point):
            return points, False
        points.append(point)
    return points, True


def _same_point(a: Vec3, b: Vec3, eps: float = 1e-9) -> bool:
    return all(abs(a[axis] - b[axis]) <= eps for axis in range(3))


def validate_waypoints(
    constraints: Constraints,
    raw_waypoints: Any,
    route_id: str,
    source: str = "",
) -> RouteRecord:
    points, parsed = _coerce_waypoints(raw_waypoints)
    shape_ok = (
        parsed
        and 2 <= len(points) <= 30
        and _same_point(points[0], constraints.start)
        and _same_point(points[-1], constraints.goal)
    )

    length = polyline_length(points) if len(points) >= 2 else 0.0
    clearance = (
        polyline_min_clearance(points, constraints.obstacles)
        if len(points) >= 2
        else 0.0
    )
    if not math.isfinite(clearance):
        # No obstacles: report a finite, neutral metric.
        clearance = float(constraints.max_distance)

    if shape_ok:
        bounds_ok = all(in_bounds(point, constraints) for point in points)
        altitude_ok = all(
            point[2] <= constraints.max_altitude + BOUNDS_EPS for point in points
        )
        clearance_ok = (
            not constraints.obstacles
            or clearance >= constraints.clearance - CLEARANCE_EPS
        )
        distance_ok = length <= constraints.max_distance + DISTANCE_EPS
    else:
        bounds_ok = altitude_ok = clearance_ok = distance_ok = False

    checks = {
        "obstacle_clearance": bool(clearance_ok),
        "bounds": bool(bounds_ok),
        "altitude": bool(altitude_ok),
        "distance": bool(distance_ok),
    }
    failed = [name for name in CHECK_ORDER if not checks[name]]
    return RouteRecord(
        id=route_id,
        waypoints=points,
        length=length,
        min_clearance=clearance,
        checks=checks,
        failed=failed,
        source=source,
    )


def segment_is_valid(
    constraints: Constraints,
    start: Vec3,
    end: Vec3,
    required_clearance: float,
) -> bool:
    """Line-of-sight test used while smoothing a planned path."""
    if not in_bounds(start, constraints) or not in_bounds(end, constraints):
        return False
    if start[2] > constraints.max_altitude + BOUNDS_EPS:
        return False
    if end[2] > constraints.max_altitude + BOUNDS_EPS:
        return False
    if not constraints.obstacles:
        return True
    clearance = segment_obstacles_distance(start, end, constraints.obstacles)
    return clearance >= required_clearance - CLEARANCE_EPS

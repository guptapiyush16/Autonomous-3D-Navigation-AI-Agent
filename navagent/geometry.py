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


def _sq(x: float) -> float:
    return x * x


def _segment_aabb_intersect_slab(p0: Vec3, p1: Vec3, bmin: Vec3, bmax: Vec3) -> bool:
    """Slab method for segment-AABB intersection."""
    tmin = 0.0
    tmax = 1.0
    d = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
    
    for i in range(3):
        if abs(d[i]) < EPS:
            if p0[i] < bmin[i] - EPS or p0[i] > bmax[i] + EPS:
                return False
        else:
            inv_d = 1.0 / d[i]
            t1 = (bmin[i] - p0[i]) * (1.0 / d[i])
            t2 = (bmax[i] - p0[i]) * (1.0 / d[i])
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return False
    return True


def _point_box_distance_sq(point: Vec3, bmin: Vec3, bmax: Vec3) -> float:
    total = 0.0
    for i in range(3):
        if point[i] < bmin[i]:
            d = bmin[i] - point[i]
            total += d * d
        elif point[i] > bmax[i]:
            d = point[i] - bmax[i]
            total += d * d
    return total


def _segment_segment_distance_sq(p0: Vec3, p1: Vec3, q0: Vec3, q1: Vec3) -> float:
    """Squared distance between two segments in 3D."""
    u = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
    v = (q1[0] - q0[0], q1[1] - q0[1], q1[2] - q0[2])
    w = (p0[0] - q0[0], p0[1] - q0[1], p0[2] - q0[2])
    
    a = u[0]*u[0] + u[1]*u[1] + u[2]*u[2]
    b = u[0]*v[0] + u[1]*v[1] + u[2]*v[2]
    c = v[0]*v[0] + v[1]*v[1] + v[2]*v[2]
    d = u[0]*w[0] + u[1]*w[1] + u[2]*w[2]
    e = v[0]*w[0] + v[1]*w[1] + v[2]*w[2]
    D = a*c - b*b
    
    SMALL_NUM = 1e-12
    
    sD = D
    tD = D
    
    if D < 1e-12:
        sN = 0.0
        sD = 1.0
        tN = (v[0]*w[0] + v[1]*w[1] + v[2]*w[2])
        tD = c
    else:
        sN = b*e - c*d
        tN = a*e - b*d
        if sN < 0.0:
            sN = 0.0
            tN = e
            tD = c
        elif sN > sD:
            sN = sD
            tN = e + b
            tD = c
    
    if tN < 0.0:
        tN = 0.0
        if -d < 0.0:
            sN = 0.0
        elif -d > a:
            sN = sD
        else:
            sN = -d
            sD = a
    elif tN > tD:
        tN = tD
        if (-d + b) < 0.0:
            sN = 0
        elif (-d + b) > a:
            sN = sD
        else:
            sN = (-d + b)
            sD = a
    
    sc = 0.0 if abs(sN) < 1e-12 else sN / sD
    tc = 0.0 if abs(tN) < 1e-12 else tN / tD
    
    dP = (
        w[0] + sc*u[0] - tc*v[0],
        w[1] + sc*u[1] - tc*v[1],
        w[2] + sc*u[2] - tc*v[2]
    )
    return dP[0]*dP[0] + dP[1]*dP[1] + dP[2]*dP[2]


def _point_segment_distance_sq(p: Vec3, q0: Vec3, q1: Vec3) -> float:
    v = (q1[0] - q0[0], q1[1] - q0[1], q1[2] - q0[2])
    w = (p[0] - q0[0], p[1] - q0[1], p[2] - q0[2])
    c1 = q0[0]*v[0] + q0[1]*v[1] + q0[2]*v[2]
    if c1 <= 0:
        return (p[0] - q0[0])**2 + (p[1] - q0[1])**2 + (p[2] - q0[2])**2
    c2 = v[0]*v[0] + v[1]*v[1] + v[2]*v[2]
    if c2 <= c1:
        return (p[0] - q1[0])**2 + (p[1] - q1[1])**2 + (p[2] - q1[2])**2
    t = c1 / c2
    pb = (q0[0] + t*v[0], q0[1] + t*v[1], q0[2] + t*v[2])
    return (p[0] - pb[0])**2 + (p[1] - pb[1])**2 + (p[2] - pb[2])**2


def _segment_aabb_intersect_slab(p0: Vec3, p1: Vec3, bmin: Vec3, bmax: Vec3) -> bool:
    tmin = 0.0
    tmax = 1.0
    d = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
    
    for i in range(3):
        if abs(d[i]) < EPS:
            if p0[i] < bmin[i] - EPS or p0[i] > bmax[i] + EPS:
                return False
        else:
            inv_d = 1.0 / d[i]
            t1 = (bmin[i] - p0[i]) * inv_d
            t2 = (bmax[i] - p0[i]) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return False
    return True


def _point_box_distance_sq(point: Vec3, bmin: Vec3, bmax: Vec3) -> float:
    total = 0.0
    for i in range(3):
        if point[i] < bmin[i]:
            d = bmin[i] - point[i]
            total += d * d
        elif point[i] > bmax[i]:
            d = point[i] - bmax[i]
            total += d * d
    return total


def _segment_box_distance_exact(p0: Vec3, p1: Vec3, bmin: Vec3, bmax: Vec3) -> float:
    if _segment_aabb_intersect_slab(p0, p1, bmin, bmax):
        return 0.0
    
    min_dist_sq = float('inf')
    
    # Endpoints to box
    for p in (p0, p1):
        dist_sq = _point_box_distance_sq(p, bmin, bmax)
        if dist_sq < min_dist_sq:
            min_dist_sq = dist_sq
    
    # Corners
    corners = [
        (bmin[0], bmin[1], bmin[2]),
        (bmax[0], bmin[1], bmin[2]),
        (bmin[0], bmax[1], bmin[2]),
        (bmax[0], bmax[1], bmin[2]),
        (bmin[0], bmin[1], bmax[2]),
        (bmax[0], bmin[1], bmax[2]),
        (bmin[0], bmax[1], bmax[2]),
        (bmax[0], bmax[1], bmax[2]),
    ]
    for corner in corners:
        dist_sq = _point_segment_distance_sq(corner, p0, p1)
        if dist_sq < min_dist_sq:
            min_dist_sq = dist_sq
    
    # Edges
    edges = [
        ((bmin[0], bmin[1], bmin[2]), (bmax[0], bmin[1], bmin[2])),
        ((bmax[0], bmin[1], bmin[2]), (bmax[0], bmax[1], bmin[2])),
        ((bmax[0], bmax[1], bmin[2]), (bmin[0], bmax[1], bmin[2])),
        ((bmin[0], bmax[1], bmin[2]), (bmin[0], bmin[1], bmin[2])),
        ((bmin[0], bmin[1], bmax[2]), (bmax[0], bmin[1], bmax[2])),
        ((bmax[0], bmin[1], bmax[2]), (bmax[0], bmax[1], bmax[2])),
        ((bmax[0], bmax[1], bmax[2]), (bmin[0], bmax[1], bmax[2])),
        ((bmin[0], bmax[1], bmax[2]), (bmin[0], bmin[1], bmax[2])),
        ((bmin[0], bmin[1], bmin[2]), (bmin[0], bmin[1], bmax[2])),
        ((bmax[0], bmin[1], bmin[2]), (bmax[0], bmin[1], bmax[2])),
        ((bmax[0], bmax[1], bmin[2]), (bmax[0], bmax[1], bmax[2])),
        ((bmin[0], bmax[1], bmin[2]), (bmin[0], bmax[1], bmax[2])),
    ]
    
    for e0, e1 in edges:
        dist_sq = _segment_segment_distance_sq(p0, p1, e0, e1)
        if dist_sq < min_dist_sq:
            min_dist_sq = dist_sq
    
    return math.sqrt(min_dist_sq)


def segment_box_distance(
    start: Vec3, end: Vec3, obstacle: Obstacle, iterations: int = 80
) -> float:
    """Exact distance from segment to obstacle box.
    The iterations parameter is kept for backward compatibility but ignored.
    """
    return _segment_box_distance_exact(start, end, obstacle.lo, obstacle.hi)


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

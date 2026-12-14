"""Distinctness check from the assignment.

Two routes are distinct when some point of one is at least 1.5 m away from
every point of the other, checked in both directions, on points sampled every
0.02 m. A 1.5 m cell grid makes the threshold test exact and fast.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable, Sequence

from .geometry import sample_polyline
from .models import Vec3

DISTINCT_THRESHOLD = 1.5
SAMPLE_STEP = 0.02


def _cell(point: Vec3, size: float) -> tuple[int, int, int]:
    return (
        int(math.floor(point[0] / size)),
        int(math.floor(point[1] / size)),
        int(math.floor(point[2] / size)),
    )


def _grid(points: Iterable[Vec3], size: float) -> dict[tuple[int, int, int], list[Vec3]]:
    cells: dict[tuple[int, int, int], list[Vec3]] = defaultdict(list)
    for point in points:
        cells[_cell(point, size)].append(point)
    return cells


def _has_far_point(
    points: Sequence[Vec3],
    other_grid: dict[tuple[int, int, int], list[Vec3]],
    size: float,
    threshold: float,
) -> bool:
    """True if some point in ``points`` has no other point within threshold."""
    limit_sq = threshold * threshold
    for point in points:
        cell = _cell(point, size)
        close = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for other in other_grid.get(
                        (cell[0] + dx, cell[1] + dy, cell[2] + dz), ()
                    ):
                        d2 = (
                            (point[0] - other[0]) ** 2
                            + (point[1] - other[1]) ** 2
                            + (point[2] - other[2]) ** 2
                        )
                        if d2 < limit_sq:
                            close = True
                            break
                    if close:
                        break
                if close:
                    break
            if close:
                break
        if not close:
            return True
    return False


def routes_distinct(
    first: Sequence[Vec3],
    second: Sequence[Vec3],
    threshold: float = DISTINCT_THRESHOLD,
    first_samples: Sequence[Vec3] | None = None,
    second_samples: Sequence[Vec3] | None = None,
) -> bool:
    a = first_samples if first_samples is not None else sample_polyline(first, SAMPLE_STEP)
    b = second_samples if second_samples is not None else sample_polyline(second, SAMPLE_STEP)
    if not a or not b:
        return False
    grid_b = _grid(b, threshold)
    if not _has_far_point(a, grid_b, threshold, threshold):
        return False
    grid_a = _grid(a, threshold)
    return _has_far_point(b, grid_a, threshold, threshold)

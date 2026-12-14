"""Ranking rules, including the 0.001 m primary-value tie window."""
from __future__ import annotations

from typing import Callable, Sequence

from .models import RouteRecord

TIE_TOLERANCE = 0.001


def _flat(waypoints: Sequence[tuple[float, float, float]]) -> tuple[float, ...]:
    values: list[float] = []
    for point in waypoints:
        values.extend(point)
    return tuple(values)


def _group_by_primary(
    ordered: Sequence[RouteRecord], primary: Callable[[RouteRecord], float]
) -> list[list[RouteRecord]]:
    groups: list[list[RouteRecord]] = []
    for route in ordered:
        if not groups:
            groups.append([route])
            continue
        anchor = primary(groups[-1][0])
        if abs(primary(route) - anchor) <= TIE_TOLERANCE + 1e-12:
            groups[-1].append(route)
        else:
            groups.append([route])
    return groups


def rank_routes(
    routes: Sequence[RouteRecord], preference: str = "shortest"
) -> list[RouteRecord]:
    routes = list(routes)
    if not routes:
        return []
    if preference == "clearance":
        # Primary: descending minimum clearance. Secondary: shorter length.
        ordered = sorted(
            routes,
            key=lambda r: (-r.min_clearance, r.length, len(r.waypoints), _flat(r.waypoints)),
        )
        groups = _group_by_primary(ordered, lambda r: -r.min_clearance)
        result: list[RouteRecord] = []
        for group in groups:
            result.extend(
                sorted(
                    group,
                    key=lambda r: (r.length, len(r.waypoints), _flat(r.waypoints)),
                )
            )
        return result

    # Primary: ascending length. Secondary: more minimum clearance.
    ordered = sorted(
        routes,
        key=lambda r: (r.length, -r.min_clearance, len(r.waypoints), _flat(r.waypoints)),
    )
    groups = _group_by_primary(ordered, lambda r: r.length)
    result = []
    for group in groups:
        result.extend(
            sorted(
                group,
                key=lambda r: (-r.min_clearance, len(r.waypoints), _flat(r.waypoints)),
            )
        )
    return result

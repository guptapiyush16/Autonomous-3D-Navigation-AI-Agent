"""Honest, limited infeasibility proofs."""
from __future__ import annotations

from .geometry import distance, in_bounds, point_obstacles_distance
from .models import Constraints, Proof

EPS = 1e-9


def _endpoint_proof(constraints: Constraints) -> Proof | None:
    for name, point in (("start", constraints.start), ("goal", constraints.goal)):
        if not in_bounds(point, constraints):
            return Proof(
                "START_OR_GOAL_INVALID",
                f"{name} {list(point)} lies outside the inclusive bounds "
                f"{list(constraints.bounds_min)}..{list(constraints.bounds_max)}.",
            )
        if point[2] > constraints.max_altitude + EPS:
            return Proof(
                "START_OR_GOAL_INVALID",
                f"{name} altitude {point[2]} exceeds max_altitude "
                f"{constraints.max_altitude}.",
            )
        clearance = point_obstacles_distance(point, constraints.obstacles)
        if clearance < constraints.clearance - 1e-6:
            return Proof(
                "START_OR_GOAL_INVALID",
                f"{name} is {clearance:.3f} m from an obstacle, below the required "
                f"clearance {constraints.clearance} m.",
            )
    if distance(constraints.start, constraints.goal) > constraints.max_distance + 1e-6:
        return Proof(
            "DISTANCE_LIMIT",
            f"The straight-line start-to-goal distance "
            f"{distance(constraints.start, constraints.goal):.3f} m already exceeds "
            f"max_distance {constraints.max_distance} m, so no route can fit.",
        )
    return None


def _separator_proof(constraints: Constraints) -> Proof | None:
    """A single inflated obstacle that spans the whole allowed cross-section."""
    for obstacle in constraints.obstacles:
        inflated = obstacle.inflated(constraints.clearance)
        for axis in range(3):
            others = [index for index in range(3) if index != axis]
            covers = all(
                inflated.lo[index] <= constraints.bounds_min[index] + EPS
                and inflated.hi[index] >= constraints.bounds_max[index] - EPS
                for index in others
            )
            if not covers:
                continue
            start_side = constraints.start[axis]
            goal_side = constraints.goal[axis]
            separated = (
                start_side < inflated.lo[axis] - EPS
                and goal_side > inflated.hi[axis] + EPS
            ) or (
                goal_side < inflated.lo[axis] - EPS
                and start_side > inflated.hi[axis] + EPS
            )
            if not separated:
                continue
            axis_name = "xyz"[axis]
            other_names = "".join("xyz"[index] for index in others)
            return Proof(
                "WALL_SEPARATES_START_GOAL",
                f"Obstacle {obstacle.id} inflated by the required {constraints.clearance} m "
                f"clearance spans the full {other_names}-cross-section of the bounds "
                f"(inflated {axis_name} range {inflated.lo[axis]:.3f}..{inflated.hi[axis]:.3f}) "
                f"and separates start {axis_name}={start_side} from goal "
                f"{axis_name}={goal_side}; no continuous route can cross it.",
            )
    return None


def find_proof(constraints: Constraints) -> Proof | None:
    return _endpoint_proof(constraints) or _separator_proof(constraints)

"""Result assembly, status logic and schema validation."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .config import project_root
from .models import ErrorInfo, NavError, RouteRecord
from .state import RunContext

SCHEMA_PATH = project_root() / "schema" / "result.schema.json"


def _route_json(record: RouteRecord, rank: int) -> dict[str, Any]:
    return {
        "id": f"R{rank}",
        "rank": rank,
        "waypoints": [
            [round(value, 6) for value in point] for point in record.waypoints
        ],
        "length_m": round(record.length, 3),
        "min_clearance_m": round(record.min_clearance, 3),
        "validation": {
            "status": "valid",
            "checks": {
                "obstacle_clearance": True,
                "bounds": True,
                "altitude": True,
                "distance": True,
            },
        },
    }


def _route_phrase(records: list[RouteRecord]) -> str:
    parts = []
    for index, record in enumerate(records, start=1):
        parts.append(
            f"R{index}: {record.length:.3f} m, min clearance "
            f"{record.min_clearance:.3f} m"
        )
    return "; ".join(parts)


def _explanation(
    status: str,
    preference: str,
    selected: list[RouteRecord],
    proof: Any,
    attempts: int,
    rationale: str,
) -> str:
    if status == "ok":
        word = "highest-clearance" if preference == "clearance" else "shortest"
        text = (
            f"R1 is the {word} of {len(selected)} distinct validated routes: "
            f"{_route_phrase(selected)}. Preference: {preference}."
        )
    elif status == "partial":
        text = (
            f"Only {len(selected)} distinct validated route(s) were found after "
            f"{attempts} attempts (search budget exhausted): {_route_phrase(selected)}."
        )
    elif status == "infeasible":
        text = f"Infeasible. {proof.reason}"
    else:
        text = (
            f"No valid route was found after {attempts} planning attempts, and no "
            "infeasibility proof could be established."
        )
    if rationale:
        text += f" Agent rationale: {rationale}"
    return text


def build_result(ctx: RunContext) -> dict[str, Any]:
    attempts = max(0, min(ctx.attempts, ctx.max_attempts))
    if ctx.error is not None:
        return error_result(
            scene_id=ctx.scene_id,
            request=ctx.request,
            code=ctx.error.code,
            message=ctx.error.message,
            attempts=attempts,
        )

    selected = ctx.selected_routes()
    proof = ctx.proof if not selected else None
    if len(selected) >= 3:
        status = "ok"
    elif selected:
        status = "partial"
    elif proof is not None:
        status = "infeasible"
    else:
        status = "not_found"

    routes = [
        _route_json(record, rank) for rank, record in enumerate(selected[:3], start=1)
    ]
    rejected = []
    for record in list(ctx.rejected.values())[:12]:
        if not record.failed:
            continue
        rejected.append(
            {
                "id": record.id,
                "waypoints": [
                    [round(value, 6) for value in point] for point in record.waypoints
                ],
                "failed_checks": list(record.failed),
            }
        )

    result: dict[str, Any] = {
        "schema_version": "1.0",
        "scene_id": ctx.scene_id,
        "request": ctx.request,
        "status": status,
        "preference": ctx.preference,
        "constraints_applied": ctx.constraints.applied(),
        "routes": routes,
        "recommended_route_id": routes[0]["id"] if routes else None,
        "attempts": attempts,
        "max_attempts": ctx.max_attempts,
        "explanation": _explanation(
            status, ctx.preference, selected, proof, attempts, ctx.rationale
        ),
    }
    if rejected:
        result["rejected_routes"] = rejected
    if status == "partial":
        result["shortfall"] = {
            "kind": "budget_exhausted",
            "code": "FEWER_DISTINCT_ROUTES_EXIST",
            "reason": (
                f"Only {len(selected)} distinct valid route(s) were found after "
                f"{attempts} attempts; the search budget was exhausted."
            ),
        }
    elif status == "infeasible":
        result["shortfall"] = proof.as_dict()
    elif status == "not_found":
        result["shortfall"] = {
            "kind": "budget_exhausted",
            "code": "SEARCH_BUDGET_EXHAUSTED",
            "reason": (
                f"No valid route after {attempts} attempts and no proof of "
                "infeasibility was established."
            ),
        }
    return result


def error_result(
    scene_id: str,
    request: str,
    code: str,
    message: str,
    attempts: int = 0,
) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "scene_id": scene_id or "unknown",
        "request": request,
        "status": "error",
        "preference": None,
        "constraints_applied": None,
        "routes": [],
        "recommended_route_id": None,
        "rejected_routes": [],
        "attempts": max(0, min(attempts, 12)),
        "max_attempts": 12,
        "error": {"code": code, "message": message or "unknown error"},
        "explanation": message or "unknown error",
    }


def schema_errors(result: dict[str, Any]) -> list[str]:
    if not SCHEMA_PATH.is_file():
        return []
    import jsonschema

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    return [
        f"{'/'.join(str(part) for part in error.absolute_path)}: {error.message}"
        for error in sorted(validator.iter_errors(result), key=lambda item: list(item.path))
    ]


def write_result(ctx: RunContext) -> dict[str, Any]:
    result = build_result(ctx)
    problems = schema_errors(result)
    if problems:
        ctx.events.log("schema_error", errors=problems[:8])
        result = error_result(
            scene_id=ctx.scene_id,
            request=ctx.request,
            code="OTHER",
            message="internal result failed schema validation: " + "; ".join(problems[:3]),
            attempts=ctx.attempts,
        )
    path = Path(ctx.out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)
    ctx.last_result = result
    ctx.events.log(
        "result_written",
        path=str(path),
        status=result["status"],
        attempts=result["attempts"],
        routes=len(result["routes"]),
    )
    return result


def write_error_file(
    ctx: RunContext | None,
    out_path: str | Path,
    scene_id: str,
    request: str,
    code: str,
    message: str,
    attempts: int = 0,
) -> dict[str, Any]:
    result = error_result(scene_id, request, code, message, attempts)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)
    if ctx is not None:
        ctx.last_result = result
        ctx.events.log(
            "result_written",
            path=str(path),
            status="error",
            attempts=attempts,
        )
    return result

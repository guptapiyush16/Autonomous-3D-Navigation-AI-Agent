"""Tool definitions exposed to the LLM plus their deterministic handlers."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Literal

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from .infeasibility import find_proof
from .models import (
    Constraints,
    MalformedInput,
    Vec3,
    as_number,
    as_vec3,
    load_scene_file,
)
from .planner import generate_candidates
from .state import RunContext
from .validator import validate_waypoints


class EmptyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LoadCaseArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str = Field(min_length=1, max_length=32)


class SetConstraintsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start: list[float] | None = None
    goal: list[float] | None = None
    max_altitude: float | None = None
    max_distance: float | None = None
    clearance: float | None = None
    preference: Literal["shortest", "clearance"] | None = None
    obstacle_ids: list[str] | None = None


class GenerateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    strategy: Literal["auto", "shortest", "clearance", "direct"] = "auto"
    hint: Literal["none", "north", "south", "above", "low"] = "none"
    max_candidates: int = Field(default=36, ge=4, le=60)


class SubmitArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rationale: str = Field(default="", max_length=2000)


def normalize_tool_args(raw: Any) -> Any:
    if raw is None:
        return {}
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return raw
    if isinstance(raw, dict):
        for key in ("object", "arguments", "args"):
            if set(raw.keys()) == {key} and isinstance(raw[key], dict):
                return raw[key]
    return raw


def tool_signature(name: str, args: Any) -> str:
    try:
        payload = json.dumps(args, sort_keys=True, default=str)
    except Exception:
        payload = repr(args)
    return f"{name}:{payload}"


def _rejection_note(record: Any) -> dict[str, Any]:
    reasons: list[str] = []
    if "obstacle_clearance" in record.failed:
        reasons.append(
            f"min clearance {record.min_clearance:.3f} m < required "
            f"{'clearance'}"
        )
    if "bounds" in record.failed:
        reasons.append("enters or leaves bounds / malformed endpoints")
    if "altitude" in record.failed:
        reasons.append("exceeds max_altitude")
    if "distance" in record.failed:
        reasons.append(f"length {record.length:.3f} m exceeds max_distance")
    return {
        "id": record.id,
        "failed_checks": record.failed,
        "length_m": round(record.length, 3),
        "min_clearance_m": round(record.min_clearance, 3),
        "why": "; ".join(reasons) or "validation failed",
        "source": record.source,
    }


def _resolve_case_file(scene_dir: Path, case_id: str) -> Path:
    clean = case_id.strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", clean):
        raise ValueError(f"invalid case id {case_id!r}")
    candidates = [
        scene_dir / f"case_{clean.lower()}.json",
        scene_dir / f"case_{clean}.json",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise ValueError(
        f"case file for {clean!r} not found next to the scene "
        f"(looked for {candidates[0].name} and {candidates[1].name})"
    )


def plan_once(
    ctx: RunContext,
    strategy: str = "auto",
    hint: str = "none",
    max_candidates: int = 36,
    source: str = "tool",
) -> dict[str, Any]:
    """One planning attempt: one generator call followed by validation."""
    if ctx.attempts >= ctx.max_attempts:
        return {
            "ok": False,
            "error": f"attempt budget exhausted ({ctx.attempts}/{ctx.max_attempts})",
            "attempts_used": ctx.attempts,
            "attempts_remaining": 0,
        }
    ctx.attempts += 1
    ctx.events.log(
        "attempt_start",
        attempt=ctx.attempts,
        strategy=strategy,
        hint=hint,
        source=source,
    )
    started = time.time()
    candidates = generate_candidates(
        ctx.constraints,
        strategy=strategy,
        hint=hint,
        max_candidates=max_candidates,
        seed=ctx.settings.seed,
    )
    for index, waypoints in enumerate(candidates):
        record = validate_waypoints(
            ctx.constraints,
            waypoints,
            route_id=f"c{ctx.attempts}_{index}",
            source=f"{strategy}/{hint}",
        )
        ctx.add_route(record)
    selected = ctx.selected_routes()
    elapsed = round(time.time() - started, 3)
    rejected = list(ctx.rejected.values())
    result: dict[str, Any] = {
        "ok": True,
        "attempt": ctx.attempts,
        "attempts_used": ctx.attempts,
        "attempts_remaining": max(0, ctx.max_attempts - ctx.attempts),
        "strategy": strategy,
        "hint": hint,
        "candidates_generated": len(candidates),
        "valid_total": len(ctx.routes),
        "distinct_valid": len(selected),
        "selected": [
            {**record.summary(), "rank": index + 1}
            for index, record in enumerate(selected)
        ],
        "rejected_sample": [_rejection_note(record) for record in rejected[-5:]]
        if rejected
        else [],
        "seconds": elapsed,
    }
    if len(selected) >= 3:
        result["next"] = (
            "Three distinct valid routes are available. Review their metrics and "
            "call submit_result when ready."
        )
    elif not ctx.routes:
        if find_proof(ctx.constraints) is not None:
            result["proof_available"] = True
            result["next"] = (
                "No valid route was found and a deterministic proof exists. "
                "Call check_infeasibility, then submit_result."
            )
        else:
            result["next"] = (
                "No valid routes from this attempt. Try another strategy or hint. "
                "If all fail, call check_infeasibility."
            )
    else:
        result["next"] = (
            "Fewer than 3 distinct valid routes. Try a different strategy/hint "
            "(clearance, north, south, above, low) or reduce the requested clearance."
        )
    ctx.events.log(
        "attempt_end",
        attempt=ctx.attempts,
        candidates=len(candidates),
        valid_total=len(ctx.routes),
        rejected_total=len(ctx.rejected),
        distinct_valid=len(selected),
        seconds=elapsed,
    )
    return result


def build_tools(ctx: RunContext) -> tuple[list[StructuredTool], dict[str, StructuredTool]]:
    def wrap(name: str, description: str, schema: type[BaseModel], handler: Any) -> StructuredTool:
        def run(**kwargs: Any) -> str:
            ctx.tool_calls += 1
            ctx.events.log("tool_call", tool=name, args=kwargs)
            remaining = ctx.settings.simulate_tool_failure.get(name, 0)
            if remaining > 0:
                ctx.settings.simulate_tool_failure[name] = remaining - 1
                ctx.events.log(
                    "tool_failure", tool=name, simulated=True, remaining=remaining - 1
                )
                raise RuntimeError(
                    f"simulated failure in tool {name} "
                    f"({remaining - 1} more simulated failures queued)"
                )
            result = handler(**kwargs)
            ctx.events.log("tool_result", tool=name, result=result)
            return json.dumps(result, ensure_ascii=False, default=str)

        return StructuredTool.from_function(
            func=run,
            name=name,
            description=description,
            args_schema=schema,
        )

    def get_state(**_: Any) -> dict[str, Any]:
        return {"ok": True, **ctx.summary()}

    def load_case_obstacles(case_id: str) -> dict[str, Any]:
        path = _resolve_case_file(ctx.scene_dir, case_id)
        loaded, scene_id = load_scene_file(path)
        ctx.constraints.obstacles = list(loaded.obstacles)
        ctx.scene_id = scene_id
        ctx.reset_routes()
        ctx.events.log(
            "constraints_changed",
            change="obstacles",
            case=case_id,
            scene_id=scene_id,
            obstacle_ids=[obstacle.id for obstacle in loaded.obstacles],
            source_file=str(path),
        )
        return {
            "ok": True,
            "scene_id": ctx.scene_id,
            "obstacles": [obstacle.id for obstacle in loaded.obstacles],
            "constraints": ctx.constraints.applied(),
            "note": "Obstacles replaced; all other constraints were retained.",
        }

    def set_constraints(**patch: Any) -> dict[str, Any]:
        changed: list[str] = []
        geometry_changed = False
        constraints = ctx.constraints
        if patch.get("start") is not None:
            constraints.start = as_vec3(patch["start"], "start")
            changed.append("start")
            geometry_changed = True
        if patch.get("goal") is not None:
            constraints.goal = as_vec3(patch["goal"], "goal")
            changed.append("goal")
            geometry_changed = True
        if patch.get("max_altitude") is not None:
            constraints.max_altitude = as_number(
                patch["max_altitude"], "max_altitude"
            )
            changed.append("max_altitude")
            geometry_changed = True
        if patch.get("max_distance") is not None:
            value = as_number(patch["max_distance"], "max_distance")
            if value <= 0:
                raise ValueError("max_distance must be greater than zero")
            constraints.max_distance = value
            changed.append("max_distance")
            geometry_changed = True
        if patch.get("clearance") is not None:
            value = as_number(patch["clearance"], "clearance")
            if value < 0:
                raise ValueError("clearance must be zero or greater")
            constraints.clearance = value
            changed.append("clearance")
            geometry_changed = True
        if patch.get("obstacle_ids") is not None:
            wanted = [str(value) for value in patch["obstacle_ids"]]
            by_id = {obstacle.id: obstacle for obstacle in constraints.obstacles}
            missing = [value for value in wanted if value not in by_id]
            if missing:
                raise ValueError(f"unknown obstacle ids: {missing}")
            constraints.obstacles = [by_id[value] for value in wanted]
            changed.append("obstacle_ids")
            geometry_changed = True
        if patch.get("preference") is not None:
            preference = str(patch["preference"])
            if preference not in ("shortest", "clearance"):
                raise ValueError("preference must be shortest or clearance")
            ctx.preference = preference
            constraints.preference = preference
            changed.append("preference")
        if geometry_changed:
            ctx.reset_routes()
        if changed:
            ctx.events.log(
                "constraints_changed",
                changed=changed,
                constraints=constraints.applied(),
                preference=ctx.preference,
            )
        return {
            "ok": True,
            "changed": changed,
            "constraints": constraints.applied(),
            "preference": ctx.preference,
            "note": "Unchanged constraints were retained."
            if changed
            else "No fields were provided; nothing changed.",
        }

    def generate_routes(
        strategy: str = "auto", hint: str = "none", max_candidates: int = 36
    ) -> dict[str, Any]:
        return plan_once(
            ctx,
            strategy=strategy,
            hint=hint,
            max_candidates=max_candidates,
            source="llm",
        )

    def validate_routes(**_: Any) -> dict[str, Any]:
        previous = {**ctx.routes, **ctx.rejected}
        ctx.routes.clear()
        ctx.rejected.clear()
        ctx.seen.clear()
        ctx.samples.clear()
        for record in previous.values():
            ctx.add_route(
                validate_waypoints(
                    ctx.constraints,
                    record.waypoints,
                    route_id=record.id,
                    source=record.source,
                )
            )
        selected = ctx.selected_routes()
        return {
            "ok": True,
            "valid_total": len(ctx.routes),
            "distinct_valid": len(selected),
            "rejected": [_rejection_note(record) for record in ctx.rejected.values()],
            "selected": [record.summary() for record in selected],
        }

    def rank_routes(**_: Any) -> dict[str, Any]:
        selected = ctx.selected_routes()
        return {
            "ok": True,
            "preference": ctx.preference,
            "routes": [
                {**record.summary(), "rank": index + 1}
                for index, record in enumerate(selected)
            ],
            "note": "Rank 1 is the recommendation. Only validated distinct routes appear.",
        }

    def check_infeasibility(**_: Any) -> dict[str, Any]:
        proof = find_proof(ctx.constraints)
        ctx.proof = proof
        ctx.events.log(
            "infeasibility_check",
            proven=proof is not None,
            code=proof.code if proof else None,
            reason=proof.reason if proof else None,
        )
        if proof is not None:
            return {
                "ok": True,
                "proven": True,
                "proof": proof.as_dict(),
                "next": "A proof exists. Call submit_result to report infeasible.",
            }
        return {
            "ok": True,
            "proven": False,
            "reason": (
                "No endpoint violation or full cross-section barrier was found, "
                "so infeasibility cannot be proven. Continue planning; not_found "
                "requires all 12 attempts."
            ),
        }

    def submit_result(rationale: str = "") -> dict[str, Any]:
        if ctx.error is not None:
            raise RuntimeError(f"cannot submit while in error state: {ctx.error.message}")
        selected = ctx.selected_routes()
        if ctx.proof is not None and selected:
            ctx.events.log(
                "proof_contradicted",
                code=ctx.proof.code,
                valid_routes=len(selected),
            )
            ctx.proof = None
        if ctx.proof is not None:
            ctx.submitted = True
            ctx.rationale = rationale.strip()[:1200]
            ctx.events.log("submit", status="infeasible", code=ctx.proof.code)
            return {
                "ok": True,
                "status": "infeasible",
                "proof": ctx.proof.as_dict(),
                "attempts": ctx.attempts,
            }
        if len(selected) >= 3:
            ctx.submitted = True
            ctx.rationale = rationale.strip()[:1200]
            ctx.events.log(
                "submit",
                status="ok",
                recommended=selected[0].id,
                routes=[record.summary() for record in selected],
            )
            return {
                "ok": True,
                "status": "ok",
                "recommended": selected[0].id,
                "routes": [record.summary() for record in selected],
            }
        if ctx.attempts >= ctx.max_attempts:
            status = "partial" if selected else "not_found"
            ctx.submitted = True
            ctx.rationale = rationale.strip()[:1200]
            ctx.events.log("submit", status=status, attempts=ctx.attempts)
            return {
                "ok": True,
                "status": status,
                "distinct_valid": len(selected),
                "attempts": ctx.attempts,
            }
        return {
            "ok": False,
            "submitted": False,
            "distinct_valid": len(selected),
            "attempts_remaining": ctx.max_attempts - ctx.attempts,
            "reason": (
                f"Cannot submit yet: {len(selected)} distinct valid route(s) and "
                f"{ctx.max_attempts - ctx.attempts} attempt(s) remain. Keep planning; "
                "try a different strategy/hint, or call check_infeasibility if "
                "planning keeps failing."
            ),
        }

    specs = [
        (
            "get_state",
            "Inspect current constraints, preference, attempts, validated routes and any proof. "
            "Free call (not a planning attempt).",
            EmptyArgs,
            get_state,
        ),
        (
            "load_case_obstacles",
            "Replace the obstacle set with the obstacles from case_<id>.json next to --scene. "
            "Retains start, goal, bounds, altitude, distance, clearance and preference.",
            LoadCaseArgs,
            load_case_obstacles,
        ),
        (
            "set_constraints",
            "Apply only the requested changes: start, goal, max_altitude, max_distance, "
            "clearance, preference, or a subset of obstacle_ids. Unchanged values are kept.",
            SetConstraintsArgs,
            set_constraints,
        ),
        (
            "generate_routes",
            "Run one deterministic planning attempt (one generator call + validation). "
            "Returns up to three distinct valid routes and rejected-candidate reasons. "
            "Maximum 12 attempts per request.",
            GenerateArgs,
            generate_routes,
        ),
        (
            "validate_routes",
            "Re-validate all candidate routes against the current constraints. Free call.",
            EmptyArgs,
            validate_routes,
        ),
        (
            "rank_routes",
            "Rank validated distinct routes using the current preference. Rank 1 is the "
            "recommendation. Free call.",
            EmptyArgs,
            rank_routes,
        ),
        (
            "check_infeasibility",
            "Look for a deterministic proof that no route can exist (endpoint violation, "
            "distance limit, or a clearance-inflated obstacle spanning the full cross-section).",
            EmptyArgs,
            check_infeasibility,
        ),
        (
            "submit_result",
            "Finalise the request and write result.json. Only accepted with 3 distinct valid "
            "routes, a proof, or all 12 attempts used. Rationale is a short explanation; the "
            "engine appends authoritative metrics.",
            SubmitArgs,
            submit_result,
        ),
    ]
    tools = [wrap(name, description, schema, handler) for name, description, schema, handler in specs]
    return tools, {tool.name: tool for tool in tools}

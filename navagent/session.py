"""Persistent session state across CLI invocations."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import Constraints, MalformedInput
from .state import RunContext


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_session(path: str | Path) -> dict[str, Any] | None:
    path = Path(path)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MalformedInput(f"session {path} is not readable JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise MalformedInput(f"session {path} must contain a JSON object")
    if "constraints" not in data:
        raise MalformedInput(f"session {path} has no constraints")
    # Validate eagerly so a corrupt session fails before any planning.
    Constraints.from_state(data["constraints"])
    if data.get("preference") not in (None, "shortest", "clearance"):
        raise MalformedInput(f"session {path} has an invalid preference")
    return data


def session_constraints(session: dict[str, Any]) -> tuple[Constraints, str]:
    constraints = Constraints.from_state(session["constraints"])
    preference = session.get("preference") or constraints.preference
    constraints.preference = preference
    return constraints, preference


def save_session(path: str | Path, ctx: RunContext) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, Any] = {}
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(existing, dict):
                existing = {}
        except (OSError, json.JSONDecodeError):
            existing = {}
    history = list(existing.get("history") or [])
    result = ctx.last_result or {}
    history.append(
        {
            "request": ctx.request,
            "scene_id": ctx.scene_id,
            "status": result.get("status"),
            "recommended_route_id": result.get("recommended_route_id"),
            "attempts": ctx.attempts,
            "preference": ctx.preference,
            "at": _now(),
        }
    )
    payload = {
        "schema_version": "1.0",
        "scene_path": str(ctx.scene_path) if ctx.scene_path else existing.get("scene_path"),
        "scene_id": ctx.scene_id,
        "scene_dir": str(ctx.scene_dir),
        "constraints": ctx.constraints.to_state(),
        "preference": ctx.preference,
        "created_at": existing.get("created_at") or _now(),
        "updated_at": _now(),
        "history": history[-50:],
    }
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)
    ctx.events.log("session_saved", path=str(path), entries=len(history))

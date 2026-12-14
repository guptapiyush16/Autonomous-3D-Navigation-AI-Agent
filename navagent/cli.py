"""Command-line entry point: one command, one result file."""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Sequence

from langchain_core.messages import HumanMessage

from .config import Settings, load_settings
from .events import EventLogger
from .graph import build_graph
from .llm import build_model
from .models import Constraints, ErrorInfo, MalformedInput, load_scene_file
from .prompt import SYSTEM_PROMPT, initial_request_prompt
from .result import write_error_file, write_result
from .session import load_session, save_session, session_constraints
from .state import RunContext
from .tools import build_tools


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LLM-driven 3D navigation agent with deterministic route validation."
    )
    parser.add_argument("--scene", required=True, help="scene JSON file")
    parser.add_argument("--request", required=True, help="natural-language request")
    parser.add_argument("--out", required=True, help="result JSON path")
    parser.add_argument("--session", default=None, help="persistent session JSON path")
    parser.add_argument(
        "--log-dir", default=None, help="directory for JSONL event logs"
    )
    return parser


def _logger(settings: Settings, override: str | None) -> EventLogger:
    directory = Path(override or settings.log_dir)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return EventLogger(directory / f"run_{stamp}_{os.getpid()}.jsonl")


def _print_summary(result: dict, path: Path | None = None) -> None:
    routes = result.get("routes") or []
    if routes:
        metrics = ", ".join(
            f"{route['id']}={route['length_m']}m/{route['min_clearance_m']}m"
            for route in routes
        )
    else:
        metrics = "no routes"
    path_str = f" -> {path}" if path else ""
    print(
        f"[navagent] status={result.get('status')} attempts={result.get('attempts')} "
        f"routes={len(routes)} ({metrics}){path_str}"
    )


def _notify_visualizer(visualizer_url: str, result_path: str, logger: EventLogger) -> bool:
    """Notify the visualizer that a new result is available.
    Only works if visualizer is already running. Gracefully skips if not."""
    try:
        data = json.dumps({"result_path": result_path}).encode("utf-8")
        req = urllib.request.Request(
            f"{visualizer_url.rstrip('/')}/notify",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=2) as response:
            if response.status == 200:
                logger.log("visualizer_notified", result_path=result_path)
                return True
            else:
                logger.log("visualizer_notify_failed", status=response.status, result_path=result_path)
                return False
    except urllib.error.URLError as exc:
        logger.log("visualizer_unreachable", error=str(exc), result_path=result_path)
        return False
    except Exception as exc:  # noqa: BLE001
        logger.log("visualizer_notify_error", error=str(exc), result_path=result_path)
        return False


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_path = Path(args.out)
    scene_path = Path(args.scene)
    request = args.request

    config_error: str | None = None
    try:
        settings = load_settings()
    except Exception as exc:  # noqa: BLE001 - invalid configuration
        settings = Settings()
        config_error = f"configuration error: {exc}"

    try:
        scene_constraints, scene_id = load_scene_file(scene_path)
    except Exception as exc:  # noqa: BLE001 - malformed/missing scene
        logger = _logger(settings, args.log_dir)
        logger.log(
            "run_start",
            scene=str(scene_path),
            request=request,
            session=args.session,
            provider=settings.provider,
            error=str(exc),
        )
        logger.log("malformed_input", error=str(exc))
        try:
            write_error_file(
                None,
                out_path,
                scene_path.stem or "unknown",
                request,
                "MALFORMED_INPUT",
                str(exc),
            )
        except OSError as write_exc:
            print(f"[navagent] cannot write result: {write_exc}", file=sys.stderr)
            logger.close()
            return 2
        if settings.visualizer_enabled:
            _notify_visualizer(settings.visualizer_url, str(out_path), logger)
        logger.close()
        _print_summary({})
        return 0

    logger = _logger(settings, args.log_dir)
    logger.log(
        "run_start",
        scene=str(scene_path),
        scene_id=scene_id,
        request=request,
        session=args.session,
        provider=settings.provider,
        model=settings.describe(),
    )

    if config_error:
        try:
            write_error_file(
                None, out_path, scene_id, request, "LLM_FAILURE", config_error
            )
        except OSError as exc:
            print(f"[navagent] cannot write result: {exc}", file=sys.stderr)
            logger.close()
            return 2
        if settings.visualizer_enabled:
            _notify_visualizer(settings.visualizer_url, str(out_path), logger)
        logger.log("config_error", error=config_error)
        logger.close()
        _print_summary({})
        return 0

    constraints = scene_constraints
    preference = scene_constraints.preference
    active_scene_id = scene_id
    if args.session:
        try:
            session = load_session(args.session)
        except MalformedInput as exc:
            try:
                write_error_file(
                    None, out_path, scene_id, request, "MALFORMED_INPUT", str(exc)
                )
            except OSError as write_exc:
                print(f"[navagent] cannot write result: {write_exc}", file=sys.stderr)
                logger.close()
                return 2
            if settings.visualizer_enabled:
                _notify_visualizer(settings.visualizer_url, str(out_path), logger)
            logger.close()
            _print_summary({})
            return 0
        if session is not None:
            session_scene_id = session.get("scene_id")
            session_scene_path = session.get("scene_path")
            
            # Use session's scene_id as the active scene (trust session state over scene file)
            # The session represents the user's current working context
            if session_scene_id:
                active_scene_id = session_scene_id
                # Use session constraints (preserves all user changes including loaded obstacles, modified constraints)
                constraints, preference = session_constraints(session)
                logger.log("session_loaded", path=args.session, scene_id=active_scene_id, **constraints.applied())
            else:
                # No scene_id in session, fall back to scene file
                constraints, preference = session_constraints(session)
                active_scene_id = scene_id
                logger.log("session_loaded", path=args.session, **constraints.applied())
            
            if session_scene_path and Path(session_scene_path) != scene_path:
                logger.log(
                    "session_scene_mismatch",
                    session_scene=session_scene_path,
                    current_scene=str(scene_path),
                )

    ctx = RunContext(
        settings=settings,
        constraints=constraints,
        preference=preference,
        scene_id=active_scene_id,
        request=request,
        out_path=out_path,
        scene_dir=scene_path.resolve().parent,
        scene_path=scene_path,
        events=logger,
        system_prompt=SYSTEM_PROMPT,
    )

    try:
        ctx.model = build_model(settings)
    except Exception as exc:  # noqa: BLE001 - provider configuration
        ctx.error = ErrorInfo("LLM_FAILURE", f"cannot initialise LLM: {exc}")
        logger.log("llm_init_failure", error=str(exc))
        try:
            write_result(ctx)
        except OSError as write_exc:
            print(f"[navagent] cannot write result: {write_exc}", file=sys.stderr)
            logger.close()
            return 2
        if args.session:
            try:
                save_session(args.session, ctx)
            except Exception as session_exc:  # noqa: BLE001
                logger.log("session_save_failure", error=str(session_exc))
        if settings.visualizer_enabled:
            _notify_visualizer(settings.visualizer_url, str(out_path), logger)
        logger.close()
        _print_summary({})
        return 0

    ctx.tools, ctx.tool_map = build_tools(ctx)
    graph = build_graph(ctx)
    initial = {
        "messages": [HumanMessage(content=initial_request_prompt(request))],
        "ctx": ctx,
    }
    try:
        graph.invoke(initial, config={"recursion_limit": 120})
    except Exception as exc:  # noqa: BLE001 - unexpected graph failure
        logger.log("graph_exception", error=str(exc))
        if not ctx.finalized:
            ctx.error = ctx.error or ErrorInfo(
                "OTHER", f"agent loop failed before finalizing: {exc}"
            )
    if not ctx.finalized:
        try:
            write_result(ctx)
            ctx.finalized = True
        except OSError as exc:
            print(f"[navagent] cannot write result: {exc}", file=sys.stderr)
            logger.close()
            return 2
    # Notify visualizer
    if settings.visualizer_enabled and ctx.last_result:
        _notify_visualizer(settings.visualizer_url, str(out_path), logger)
    if args.session:
        try:
            save_session(args.session, ctx)
        except Exception as exc:  # noqa: BLE001 - session failure is non-fatal
            logger.log("session_save_failure", error=str(exc))
    logger.log("run_end", status=(ctx.last_result or {}).get("status"))
    logger.close()
    _print_summary(ctx.last_result or {}, out_path)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

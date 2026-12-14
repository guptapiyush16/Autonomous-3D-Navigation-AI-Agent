"""End-to-end tests with the stub LLM simulating the required runs."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from navagent.cli import main
from navagent.models import load_scene_file


def _run_stub(args: list[str], script: list[dict], env: dict[str, str] | None = None) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        stub_path = Path(tmp) / "stub.json"
        stub_path.write_text(json.dumps(script))
        env_vars = {
            "LLM_PROVIDER": "stub",
            "NAV_STUB_SCRIPT": str(stub_path),
        }
        if env:
            env_vars.update(env)
        import os
        old = {k: os.environ.get(k) for k in env_vars}
        for k, v in env_vars.items():
            os.environ[k] = v
        try:
            rc = main(args)
            assert rc == 0
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        # find the output file
        for arg in args:
            if arg.endswith(".json") and "out" in args[args.index(arg) - 1]:
                out_path = Path(arg)
                break
        else:
            # --out is after the arg
            for i, arg in enumerate(args):
                if arg == "--out":
                    out_path = Path(args[i + 1])
                    break
        return json.loads(out_path.read_text())


def test_case_a_stub():
    script = [
        {"tool_calls": [{"name": "get_state", "args": {}}]},
        {"tool_calls": [{"name": "generate_routes", "args": {"strategy": "auto"}}]},
        {"tool_calls": [{"name": "submit_result", "args": {"rationale": "Shortest routes selected."}}]},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        result = _run_stub(
            [
                "--scene",
                "datasets/case_a.json",
                "--request",
                "Find three routes and recommend the shortest.",
                "--out",
                f"{tmp}/result_A.json",
            ],
            script,
        )
    assert result["status"] == "ok"
    assert len(result["routes"]) == 3
    assert result["recommended_route_id"] == "R1"
    assert result["preference"] == "shortest"


def test_case_b_stub_with_session():
    script_b = [
        {"tool_calls": [
            {"name": "load_case_obstacles", "args": {"case_id": "B"}},
            {"name": "set_constraints", "args": {"max_altitude": 4}}
        ]},
        {"tool_calls": [{"name": "generate_routes", "args": {"strategy": "auto"}}]},
        {"tool_calls": [{"name": "submit_result", "args": {"rationale": "Replanned with case B obstacles at 4m altitude."}}]},
    ]
    script_bc = [
        {"tool_calls": [
            {"name": "set_constraints", "args": {"preference": "clearance"}},
            {"name": "generate_routes", "args": {"strategy": "clearance"}}
        ]},
        {"tool_calls": [{"name": "submit_result", "args": {"rationale": "Re-ranked for greatest clearance."}}]},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        session = f"{tmp}/session.json"
        result_b = _run_stub(
            [
                "--scene", "datasets/case_a.json",
                "--request", "Use case B obstacles and limit altitude to 4 m.",
                "--out", f"{tmp}/result_B.json",
                "--session", session,
            ],
            script_b,
        )
        assert result_b["status"] == "ok"
        assert result_b["constraints_applied"]["max_altitude"] == 4.0
        assert "O2" in result_b["constraints_applied"]["obstacle_ids"]
        assert result_b["preference"] == "shortest"

        result_bc = _run_stub(
            [
                "--scene", "datasets/case_a.json",
                "--request", "Now find the route with the greatest clearance among the feasible routes.",
                "--out", f"{tmp}/result_BC.json",
                "--session", session,
            ],
            script_bc,
        )
        assert result_bc["status"] == "ok"
        assert result_bc["preference"] == "clearance"
        assert result_bc["routes"][0]["min_clearance_m"] == 3.0


def test_case_c_stub():
    script_c = [
        {"tool_calls": [{"name": "generate_routes", "args": {"strategy": "auto"}}]},
        {"tool_calls": [{"name": "check_infeasibility", "args": {}}]},
        {"tool_calls": [{"name": "submit_result", "args": {"rationale": "Wall blocks all paths."}}]},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        result = _run_stub(
            [
                "--scene", "datasets/case_c.json",
                "--request", "Find three routes and recommend the shortest.",
                "--out", f"{tmp}/result_C.json",
            ],
            script_c,
        )
    assert result["status"] == "infeasible"
    assert result["shortfall"]["kind"] == "proven"
    assert result["shortfall"]["code"] == "WALL_SEPARATES_START_GOAL"
    assert len(result["routes"]) == 0


def test_malformed_scene_error():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        bad_scene = Path(tmp) / "bad.json"
        bad_scene.write_text('{"id": "broken", "start": [1,2}')
        script = [{"tool_calls": [{"name": "generate_routes", "args": {"strategy": "auto"}}]}]
        result = _run_stub(
            [
                "--scene", str(bad_scene),
                "--request", "Find a route.",
                "--out", f"{tmp}/result_bad.json",
            ],
            script,
        )
    assert result["status"] == "error"
    assert result["error"]["code"] == "MALFORMED_INPUT"


def test_invalid_route_self_correction():
    # First attempt generates invalid direct route, second attempt succeeds
    script = [
        {"tool_calls": [{"name": "generate_routes", "args": {"strategy": "direct"}}]},
        {"tool_calls": [{"name": "generate_routes", "args": {"strategy": "auto"}}]},
        {"tool_calls": [{"name": "submit_result", "args": {"rationale": "Self-corrected after invalid direct route."}}]},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        result = _run_stub(
            [
                "--scene", "datasets/case_a.json",
                "--request", "Find three routes.",
                "--out", f"{tmp}/result.json",
            ],
            script,
        )
    assert result["status"] == "ok"
    assert len(result["routes"]) == 3


def test_simulated_tool_failure():
    script = [
        {"tool_calls": [{"name": "generate_routes", "args": {"strategy": "auto"}}]},
        {"tool_calls": [{"name": "generate_routes", "args": {"strategy": "auto"}}]},
        {"tool_calls": [{"name": "generate_routes", "args": {"strategy": "auto"}}]},
        {"tool_calls": [{"name": "generate_routes", "args": {"strategy": "auto"}}]},
        {"tool_calls": [{"name": "generate_routes", "args": {"strategy": "auto"}}]},
        {"tool_calls": [{"name": "generate_routes", "args": {"strategy": "auto"}}]},
        {"tool_calls": [{"name": "generate_routes", "args": {"strategy": "auto"}}]},
        {"tool_calls": [{"name": "generate_routes", "args": {"strategy": "auto"}}]},
        {"tool_calls": [{"name": "submit_result", "args": {"rationale": "All attempts failed."}}]},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        result = _run_stub(
            [
                "--scene", "datasets/case_a.json",
                "--request", "Find three routes.",
                "--out", f"{tmp}/result.json",
            ],
            script,
            env={"NAV_SIMULATE_TOOL_FAILURE": "generate_routes:5"},
        )
    assert result["status"] == "error"
    assert result["error"]["code"] == "TOOL_FAILURE"


def test_llm_retry_then_success():
    script = [
        {"raise": "simulated LLM failure"},
        {"tool_calls": [{"name": "generate_routes", "args": {"strategy": "auto"}}]},
        {"tool_calls": [{"name": "submit_result", "args": {"rationale": "Succeeded after retry."}}]},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        result = _run_stub(
            [
                "--scene", "datasets/case_a.json",
                "--request", "Find three routes.",
                "--out", f"{tmp}/result.json",
            ],
            script,
            env={"NAV_SIMULATE_LLM_FAILURE": "1"},
        )
    assert result["status"] == "ok"
    assert len(result["routes"]) == 3


if __name__ == "__main__":  # pragma: no cover
    pytest.main([__file__, "-v"])

"""Offline test fixtures and test cases for the navigation agent."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from navagent.config import Settings, load_settings
from navagent.distinctness import routes_distinct
from navagent.geometry import (
    point_box_distance,
    point_obstacles_distance,
    polyline_length,
    segment_box_distance,
    segment_obstacles_distance,
)
from navagent.validator import segment_is_valid
from navagent.infeasibility import find_proof
from navagent.models import Constraints, MalformedInput, Obstacle, parse_constraints
from navagent.planner import generate_candidates
from navagent.ranking import rank_routes
from navagent.result import build_result, error_result, schema_errors
from navagent.stub_llm import StubChatModel
from navagent.validator import validate_waypoints


def test_point_box_distance():
    box = Obstacle("O1", (4.0, 3.0, 0.0), (6.0, 7.0, 5.0))
    assert point_box_distance((5.0, 5.0, 2.0), box) == 0.0
    assert abs(point_box_distance((3.5, 5.0, 2.0), box) - 0.5) < 1e-9
    assert abs(point_box_distance((6.0, 5.0, 2.0), box) - 0.0) < 1e-9
    assert abs(point_box_distance((7.0, 5.0, 2.0), box) - 1.0) < 1e-9


def test_segment_box_distance():
    box = Obstacle("O1", (4.0, 3.0, 0.0), (6.0, 7.0, 5.0))
    # direct through box
    assert segment_box_distance((1.0, 5.0, 2.0), (9.0, 5.0, 2.0), box) == 0.0
    # clear above
    d = segment_box_distance((1.0, 5.0, 6.0), (9.0, 5.0, 6.0), box)
    assert abs(d - 1.0) < 1e-6
    # tangent
    d = segment_box_distance((1.0, 2.5, 2.0), (9.0, 2.5, 2.0), box)
    assert abs(d - 0.5) < 1e-6


def test_polyline_length():
    wps = [(0.0, 0.0, 0.0), (3.0, 4.0, 0.0), (3.0, 4.0, 5.0)]
    assert abs(polyline_length(wps) - 10.0) < 1e-9


def test_distinctness():
    # Two parallel routes 2m apart are distinct (>=1.5m threshold)
    a = [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0)]
    b = [(0.0, 2.0, 0.0), (10.0, 2.0, 0.0)]
    assert routes_distinct(a, b)
    # Identical routes are not distinct
    c = [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0)]
    assert not routes_distinct(a, c)
    # Route 5m away is distinct
    d = [(0.0, 5.0, 0.0), (10.0, 5.0, 0.0)]
    assert routes_distinct(a, d)


def test_ranking_shortest():
    class R:
        def __init__(self, length, clearance, waypoints=None):
            self.length = length
            self.min_clearance = clearance
            self.waypoints = waypoints or [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]

    routes = [R(10.0, 1.0), R(9.0, 0.5), R(9.0, 2.0), R(11.0, 1.0)]
    ordered = rank_routes(routes, "shortest")
    assert ordered[0].length == 9.0
    assert ordered[1].length == 9.0
    # tie at 9.0 -> more clearance first
    assert ordered[0].min_clearance == 2.0
    assert ordered[1].min_clearance == 0.5


def test_ranking_clearance():
    class R:
        def __init__(self, length, clearance, waypoints=None):
            self.length = length
            self.min_clearance = clearance
            self.waypoints = waypoints or [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]

    routes = [R(10.0, 1.0), R(9.0, 0.5), R(11.0, 2.0), R(12.0, 2.0)]
    ordered = rank_routes(routes, "clearance")
    assert ordered[0].min_clearance == 2.0
    # tie at 2.0 -> shorter length first
    assert ordered[0].length == 11.0
    assert ordered[1].length == 12.0


def test_case_a_scene_load():
    constraints, scene_id = parse_constraints(
        {
            "id": "A",
            "bounds": {"min": [0, 0, 0], "max": [10, 10, 10]},
            "start": [1, 5, 2],
            "goal": [9, 5, 2],
            "max_altitude": 9,
            "max_distance": 30,
            "clearance": 0.5,
            "obstacles": [
                {"id": "O1", "min": [4, 3, 0], "max": [6, 7, 5]}
            ],
            "preference": "shortest",
        },
        "test",
    )
    assert scene_id == "A"
    assert len(constraints.obstacles) == 1
    assert constraints.max_altitude == 9.0


def test_case_c_infeasible_proof():
    constraints, _ = parse_constraints(
        {
            "id": "C",
            "bounds": {"min": [0, 0, 0], "max": [10, 10, 10]},
            "start": [1, 5, 2],
            "goal": [9, 5, 2],
            "max_altitude": 9,
            "max_distance": 30,
            "clearance": 0.5,
            "obstacles": [
                {"id": "wall", "min": [4, 0, 0], "max": [6, 10, 10]}
            ],
            "preference": "shortest",
        },
        "test",
    )
    proof = find_proof(constraints)
    assert proof is not None
    assert proof.code == "WALL_SEPARATES_START_GOAL"
    assert "spans the full yz-cross-section" in proof.reason


def test_segment_is_valid():
    constraints, _ = parse_constraints(
        {
            "bounds": {"min": [0, 0, 0], "max": [10, 10, 10]},
            "start": [1, 5, 2],
            "goal": [9, 5, 2],
            "max_altitude": 9,
            "max_distance": 30,
            "clearance": 0.5,
            "obstacles": [
                {"id": "O1", "min": [4, 3, 0], "max": [6, 7, 5]}
            ],
        },
        "test",
    )
    # direct through obstacle
    assert not segment_is_valid(constraints, (1, 5, 2), (9, 5, 2), 0.5)
    # go above
    assert segment_is_valid(constraints, (1, 5, 6), (9, 5, 6), 0.5)
    # tangent
    assert segment_is_valid(constraints, (1, 2.5, 2), (9, 2.5, 2), 0.5)


def test_generate_candidates_case_a():
    constraints, _ = parse_constraints(
        {
            "id": "A",
            "bounds": {"min": [0, 0, 0], "max": [10, 10, 10]},
            "start": [1, 5, 2],
            "goal": [9, 5, 2],
            "max_altitude": 9,
            "max_distance": 30,
            "clearance": 0.5,
            "obstacles": [
                {"id": "O1", "min": [4, 3, 0], "max": [6, 7, 5]}
            ],
            "preference": "shortest",
        },
        "test",
    )
    candidates = generate_candidates(constraints, strategy="auto", max_candidates=20)
    assert len(candidates) > 0
    valid = 0
    for wps in candidates:
        rec = validate_waypoints(constraints, wps, "t")
        if rec.valid:
            valid += 1
    assert valid >= 3


def test_build_result_ok():
    from navagent.state import RunContext
    from navagent.events import EventLogger
    from navagent.config import Settings
    from navagent.models import Constraints, RouteRecord

    constraints, _ = parse_constraints(
        {
            "bounds": {"min": [0, 0, 0], "max": [10, 10, 10]},
            "start": [1, 5, 2],
            "goal": [9, 5, 2],
            "max_altitude": 9,
            "max_distance": 30,
            "clearance": 0.5,
            "obstacles": [],
        },
        "test",
    )
    with tempfile.TemporaryDirectory() as tmp:
        log = EventLogger(Path(tmp) / "test.jsonl")
        ctx = RunContext(
            settings=Settings(),
            constraints=constraints,
            preference="shortest",
            scene_id="TEST",
            request="test",
            out_path=Path(tmp) / "out.json",
            scene_dir=Path(tmp),
            events=log,
        )
        # Create distinct routes with waypoints that produce the claimed lengths
        rec1 = RouteRecord(
            id="R0",
            waypoints=[(1.0, 5.0, 2.0), (5.0, 5.0, 2.0), (9.0, 5.0, 2.0)],
            length=8.0,
            min_clearance=1.0,
            checks={"obstacle_clearance": True, "bounds": True, "altitude": True, "distance": True},
            failed=[],
        )
        rec2 = RouteRecord(
            id="R1",
            waypoints=[(1.0, 5.0, 2.0), (5.0, 8.0, 2.0), (9.0, 5.0, 2.0)],
            length=10.0,
            min_clearance=1.0,
            checks={"obstacle_clearance": True, "bounds": True, "altitude": True, "distance": True},
            failed=[],
        )
        rec3 = RouteRecord(
            id="R2",
            waypoints=[(1.0, 5.0, 2.0), (5.0, 2.0, 2.0), (9.0, 5.0, 2.0)],
            length=12.0,
            min_clearance=1.0,
            checks={"obstacle_clearance": True, "bounds": True, "altitude": True, "distance": True},
            failed=[],
        )
        for rec in (rec1, rec2, rec3):
            ctx.add_route(rec)
        result = build_result(ctx)
        assert result["status"] == "ok"
        assert len(result["routes"]) == 3
        assert result["recommended_route_id"] == "R1"


def test_build_result_infeasible():
    from navagent.state import RunContext
    from navagent.events import EventLogger
    from navagent.config import Settings
    from navagent.models import Constraints, Proof

    constraints, _ = parse_constraints(
        {
            "bounds": {"min": [0, 0, 0], "max": [10, 10, 10]},
            "start": [1, 5, 2],
            "goal": [9, 5, 2],
            "max_altitude": 9,
            "max_distance": 30,
            "clearance": 0.5,
            "obstacles": [
                {"id": "wall", "min": [4, 0, 0], "max": [6, 10, 10]}
            ],
        },
        "test",
    )
    with tempfile.TemporaryDirectory() as tmp:
        log = EventLogger(Path(tmp) / "test.jsonl")
        ctx = RunContext(
            settings=Settings(),
            constraints=constraints,
            preference="shortest",
            scene_id="TEST",
            request="test",
            out_path=Path(tmp) / "out.json",
            scene_dir=Path(tmp),
            events=log,
        )
        ctx.proof = Proof("WALL_SEPARATES_START_GOAL", "wall separates start and goal")
        result = build_result(ctx)
        assert result["status"] == "infeasible"
        assert result["shortfall"]["kind"] == "proven"


def test_error_result_schema():
    result = error_result("SCENE", "request", "MALFORMED_INPUT", "bad json")
    errs = schema_errors(result)
    assert len(errs) == 0


def test_stub_llm():
    script = [
        {"tool_calls": [{"name": "foo", "args": {"x": 1}}]},
        {"tool_calls": [{"name": "bar", "args": {}}]},
    ]
    model = StubChatModel(turns=script)
    r1 = model.invoke([])
    assert len(r1.tool_calls) == 1
    assert r1.tool_calls[0]["name"] == "foo"
    r2 = model.invoke([])
    assert r2.tool_calls[0]["name"] == "bar"
    r3 = model.invoke([])
    assert r3.content == "done"


def test_settings_provider():
    settings = Settings(provider="ollama", ollama_model="test-model")
    assert settings.provider == "ollama"
    assert settings.describe()["model"] == "test-model"


def test_config_env(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-test")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    settings = load_settings()
    assert settings.provider == "openai"
    assert settings.openai_model == "gpt-test"


def test_malformed_scene_raises():
    with pytest.raises(MalformedInput):
        parse_constraints("not a dict", "test")
    with pytest.raises(MalformedInput):
        parse_constraints({"bounds": {"min": [0, 0, 0]}}, "test")


if __name__ == "__main__":  # pragma: no cover
    pytest.main([__file__, "-v"])

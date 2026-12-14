# VAVETEK Autonomous 3D Navigation Agent

An LLM-driven agent that navigates a virtual drone from a start point to a goal in a 3D environment with box obstacles. The agent interprets natural-language requests, calls deterministic tools to generate and validate routes, retries on failure, and recommends the best valid route.

## Architecture

```mermaid
flowchart TD
    A[run.py CLI] --> B[Load scene & session]
    B --> C[Settings from .env / LLM_PROVIDER]
    C --> D[Build ChatOllama / ChatOpenAI / Stub]
    D --> E[StateGraph Agent Loop]
    E --> F{LLM turn}
    F -->|tool call| G[Tool Node]
    F -->|no call| H[Supervisor]
    G --> I[Deterministic Tools]
    I --> J[generate_routes / load_case_obstacles / set_constraints / validate / check_infeasibility]
    J --> K[Planner + Validator]
    K --> L[Geometry / Distinctness / Ranking / Infeasibility]
    L --> M[RouteRecord]
    M --> N[Observation to LLM]
    N --> F
    H -->|nudge / exhaust attempts| F
    F -->|submit_result accepted| O[Finalize]
    O --> P[build_result + schema validation]
    P --> Q[Write result.json + session]
    Q --> R[logs/ JSONL events]
```

### Components

| Module | Responsibility |
|--------|----------------|
| `navagent/cli.py` | Thin CLI, argument parsing, session + log wiring |
| `navagent/config.py` | `LLM_PROVIDER` switch (ollama/openai/stub), env loading |
| `navagent/llm.py` | Provider factory + bounded retries |
| `navagent/graph.py` | LangGraph `StateGraph`: agent → tools → supervisor → finalize |
| `navagent/tools.py` | StructuredTool definitions + deterministic handlers |
| `navagent/planner.py` | Analytic detours + 3D A* with multiple resolutions |
| `navagent/validator.py` | Segment-level validation, metrics |
| `navagent/geometry.py` | Exact point/segment–AABB distances, sampling |
| `navagent/distinctness.py` | Bidirectional 0.02 m Hausdorff check via grid |
| `navagent/ranking.py` | Preference ranking with 0.001 m tie window |
| `navagent/infeasibility.py` | Proven proofs: endpoint violation, distance limit, cross-section wall |
| `navagent/result.py` | Schema-valid result assembly + status logic |
| `navagent/session.py` | Persistent session across calls |
| `navagent/events.py` | Redacted JSONL event log |
| `navagent/stub_llm.py` | Scripted offline model for tests |

## Quick Start

```bash
# 1. Create venv and install deps
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Copy and edit config
cp .env.example .env
# Edit LLM_PROVIDER=ollama (or openai/stub)

# 3. Start Ollama (if using local model)
ollama serve
ollama pull qwen2.5:7b   # or your preferred model

# 4. Start the 3D visualizer (in a separate terminal)
python visualizer_run.py
# Visualizer runs at http://127.0.0.1:8080

# 5. Run the four required cases (visualizer auto-updates)
python run.py --scene datasets/case_a.json \
  --request "Find three routes and recommend the shortest." \
  --out results/result_A.json --session results/session_AB.json

python run.py --scene datasets/case_a.json \
  --request "Use case B obstacles and limit altitude to 4 m." \
  --out results/result_B.json --session results/session_AB.json

python run.py --scene datasets/case_a.json \
  --request "Now find the route with the greatest clearance among the feasible routes." \
  --out results/result_B_clearance.json --session results/session_AB.json

python run.py --scene datasets/case_c.json \
  --request "Find three routes and recommend the shortest." \
  --out results/result_C.json
```

Each command exits `0` and writes a schema-valid `result.json`. The visualizer automatically displays the result.

## 3D Visualization

The visualizer provides an automatic, interactive 3D view of navigation results:

- **Left panel**: 3D environment with coordinate grid, bounds, obstacles (red), routes (R1=blue, R2=orange, R3=purple), start (green), goal (red), and a drone model on the recommended route
- **Right panel**: Navigation metrics, route table, explanation, and shortfall/error info
- **Auto-refresh**: Visualizer updates immediately after each CLI run completes
- **Scene-aware**: Loads obstacle geometries from the scene JSON file

### Visualizer Controls
- **Rotate**: Left-click + drag
- **Zoom**: Scroll wheel
- **Pan**: Right-click + drag

### Visualizer Configuration (`.env`)

| Variable | Description | Default |
|----------|-------------|---------|
| `NAV_VISUALIZER_ENABLED` | Enable/disable visualizer notifications | `true` |
| `NAV_VISUALIZER_URL` | Visualizer server URL | `http://127.0.0.1:8080` |

To disable visualizer notifications:
```bash
export NAV_VISUALIZER_ENABLED=false
```

## Configuration

Single provider switch via environment (see `.env.example`):

| Variable | Description |
|----------|-------------|
| `LLM_PROVIDER` | `ollama` \| `openai` \| `stub` (required) |
| `OLLAMA_BASE_URL` | Default `http://localhost:11434` |
| `OLLAMA_MODEL` | Default `qwen2.5:7b` |
| `OPENAI_BASE_URL` | OpenAI-compatible endpoint |
| `OPENAI_MODEL` | Model name |
| `OPENAI_API_KEY` | API key |
| `NAV_STUB_SCRIPT` | Path to JSON script when `LLM_PROVIDER=stub` |
| `NAV_LOG_DIR` | Log directory (default `logs/`) |
| `NAV_SEED` | Random seed for planner (default `7`) |

No API keys are stored in the repository.

## Required Outputs

| File | Expected status | Notes |
|------|-----------------|-------|
| `results/result_A.json` | `ok` | 3 distinct routes, shortest recommended |
| `results/result_B.json` | `ok` | Case B obstacles + altitude 4 m, retains other constraints |
| `results/result_B_clearance.json` | `ok` | Same session, preference changed to clearance |
| `results/result_C.json` | `infeasible` | Proven `WALL_SEPARATES_START_GOAL` |

All results validate against `schema/result.schema.json`.

## Testing

```bash
# Unit + e2e with stub (fully offline)
pytest -q

# Or run specific test files
pytest tests/test_core.py -v
pytest tests/test_e2e_stub.py -v
```

The test suite covers:
- Geometry (segment–box distances, length, clearance)
- Distinctness (bidirectional 0.02 m sampling)
- Ranking (shortest & clearance with tie rules)
- Infeasibility proofs (case C wall)
- Candidate generation (cases A/B)
- Result assembly (ok, infeasible, error)
- Five required scenarios: success, invalid-route self-correction, infeasible, malformed input, simulated tool/LLM failure

## Logs

Each run produces a `logs/run_<timestamp>_<pid>.jsonl` with events:
- `run_start`, `llm_call`, `llm_retry`, `tool_call`, `tool_result`, `attempt_start`, `attempt_end`, `infeasibility_check`, `submit`, `result_written`, `session_saved`, `run_end`

Secrets (`api_key`, `token`, `secret`, `password`, `authorization`) are redacted.

## Assumptions & Limitations

- The drone is a point mass; no dynamics, wind, or battery model.
- Obstacles are axis-aligned boxes; no rotation or non-convex shapes.
- Distinctness uses a 1.5 m threshold with 0.02 m sampling and spatial grid—routes that barely wiggle apart may be rejected.
- The planner uses portal families + multi-resolution 3D A*; narrow zero-width corridors (like the y=2.5 seam in case B at 0.5 m clearance) may not be found, but are not required for any mandatory run.
- Infeasibility proofs are sound but incomplete: only endpoint violations, distance limit, or a single clearance-inflated obstacle spanning the full cross-section are detected. Other impossible scenes return `not_found` after 12 attempts.
- The local Ollama model (`qwen2.5:7b`) sometimes emits multiple tool calls per turn or wraps arguments in an `object` key. The tool node normalises and executes calls sequentially; the supervisor nudges if the model stalls.
- For production reliability, an OpenAI-compatible endpoint (`LLM_PROVIDER=openai`) is recommended.

## Project Structure

```
.
├── run.py                     # CLI entry point
├── visualizer_run.py          # Visualizer server launcher
├── requirements.txt
├── .env.example
├── .gitignore
├── schema/
│   └── result.schema.json     # Output schema (provided)
├── datasets/
│   ├── case_a.json
│   ├── case_b.json
│   └── case_c.json
├── examples/
│   └── sample_result_case_a.json
├── results/                   # Committed outputs (gitignored)
├── logs/                      # JSONL event logs (gitignored)
├── navagent/
│   ├── __init__.py
│   ├── cli.py
│   ├── config.py
│   ├── llm.py
│   ├── graph.py
│   ├── tools.py
│   ├── planner.py
│   ├── validator.py
│   ├── geometry.py
│   ├── distinctness.py
│   ├── ranking.py
│   ├── infeasibility.py
│   ├── result.py
│   ├── session.py
│   ├── events.py
│   ├── stub_llm.py
│   ├── prompt.py
│   ├── models.py
│   └── state.py
├── visualizer/
│   ├── server.py              # FastAPI backend
│   ├── templates/
│   │   └── index.html         # Three.js frontend
│   └── static/                # Static assets
└── tests/
    ├── test_core.py
    └── test_e2e_stub.py
```

## License

Applicant assignment — VAVETEK AI / Engineering Recruitment.
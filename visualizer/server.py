"""FastAPI server for the 3D navigation visualizer."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

app = FastAPI(title="3D Navigation Visualizer")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")

# Store the latest result
latest_result: dict[str, Any] | None = None
latest_result_path: str | None = None
subscribers: list[asyncio.Queue] = []

import asyncio


@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the main visualizer page."""
    template_path = Path(__file__).parent / "templates" / "index.html"
    return FileResponse(template_path)


@app.post("/notify")
async def notify(request: Request):
    """Receive notification from CLI that a new result is available.
    CLI can optionally include full scene constraints (with obstacles) in 'constraints_applied'.
    """
    global latest_result, latest_result_path
    data = await request.json()
    result_path = data.get("result_path")
    if not result_path:
        raise HTTPException(status_code=400, detail="result_path required")
    
    path = Path(result_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Result file not found: {result_path}")
    
    try:
        content = path.read_text(encoding="utf-8")
        latest_result = json.loads(content)
        latest_result_path = str(path)
        
        # If constraints_applied doesn't have full obstacles, try to enrich from scene file
        if latest_result.get("constraints_applied") and "obstacles" not in latest_result["constraints_applied"]:
            scene_id = latest_result.get("scene_id")
            if scene_id:
                scene_data = await load_scene_file_internal(scene_id)
                if scene_data and scene_data.get("obstacles"):
                    latest_result["constraints_applied"]["obstacles"] = scene_data["obstacles"]
        
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=400, detail=f"Invalid JSON: {e}")
    
    # Notify all subscribers
    for queue in subscribers:
        try:
            queue.put_nowait(latest_result)
        except asyncio.QueueFull:
            pass
    
    return {"status": "ok", "result_path": latest_result_path}


async def load_scene_file_internal(scene_id: str):
    """Load scene file from datasets."""
    possible_paths = [
        Path("datasets") / f"case_{scene_id.lower()}.json",
        Path("datasets") / f"case_{scene_id}.json",
        Path("../datasets") / f"case_{scene_id.lower()}.json",
        Path("../datasets") / f"case_{scene_id}.json",
    ]
    
    for path in possible_paths:
        if path.exists():
            try:
                content = path.read_text(encoding="utf-8")
                return json.loads(content)
            except json.JSONDecodeError:
                pass
    return None


@app.get("/api/result")
async def get_result():
    """Get the latest result."""
    if latest_result is None:
        raise HTTPException(status_code=404, detail="No result available yet")
    return latest_result


@app.get("/api/events")
async def events():
    """Server-Sent Events endpoint for real-time updates."""
    queue: asyncio.Queue = asyncio.Queue()
    subscribers.append(queue)
    
    async def event_generator():
        try:
            # Send current result immediately
            if latest_result is not None:
                yield f"data: {json.dumps(latest_result)}\n\n"
            
            while True:
                result = await queue.get()
                yield f"data: {json.dumps(result)}\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            if queue in subscribers:
                subscribers.remove(queue)
    
    from fastapi.responses import StreamingResponse
    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/health")
async def health():
    return {"status": "ok", "has_result": latest_result is not None}


@app.get("/api/scene/{scene_id}")
async def get_scene(scene_id: str):
    """Serve scene file for the visualizer."""
    # Look for scene file in common locations
    possible_paths = [
        Path("datasets") / f"case_{scene_id.lower()}.json",
        Path("datasets") / f"case_{scene_id}.json",
        Path("../datasets") / f"case_{scene_id.lower()}.json",
        Path("../datasets") / f"case_{scene_id}.json",
    ]
    
    for path in possible_paths:
        if path.exists():
            try:
                content = path.read_text(encoding="utf-8")
                return json.loads(content)
            except json.JSONDecodeError:
                pass
    
    raise HTTPException(status_code=404, detail=f"Scene {scene_id} not found")


def run_server(host: str = "127.0.0.1", port: int = 8080):
    """Run the visualizer server."""
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    run_server()

#!/usr/bin/env python3
"""Launch the 3D navigation visualizer server."""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))

from visualizer.server import run_server

if __name__ == "__main__":
    print("Starting 3D Navigation Visualizer on http://127.0.0.1:8080")
    print("Press Ctrl+C to stop")
    run_server()

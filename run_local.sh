#!/usr/bin/env bash
# TwinEarth.ai - one-command local run on macOS/Linux
set -e
[ -d .venv ] || python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt httpx
./.venv/bin/python -m unittest discover -s tests
echo "Starting website at http://127.0.0.1:8000  (Ctrl+C to stop)"
./.venv/bin/python -m uvicorn splat_agent.api:app --reload --port 8000

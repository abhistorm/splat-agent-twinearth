"""Vercel serverless entry point: exposes the FastAPI app as ASGI."""
import os
import sys
from pathlib import Path

os.environ.setdefault("SPLATAGENT_DB", "/tmp/splatagent.db")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from splat_agent.api import app  # noqa: E402,F401

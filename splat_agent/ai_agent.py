"""AI Agent: natural-language brain of the TwinEarth.ai pipeline.

Uses a free keyless LLM endpoint (Pollinations) so the agent can explain
its decisions, answer questions about a build/upload, and suggest the
next step — the conversational layer of the Agentic AI system from the
assignment. Falls back to a rule-based answer if the LLM is unreachable,
so the pipeline never breaks.
"""
from __future__ import annotations

import json
import urllib.request

SYSTEM = (
    "You are TwinEarth.ai, an Agentic AI system that autonomously manages "
    "the 3D Gaussian Splatting pipeline for TwinEarth digital twins: "
    "data preparation, COLMAP/GLOMAP SfM, training configuration, GPU "
    "cost routing, quality prediction, troubleshooting, orthomosaic/DEM "
    "products and real-world 2D/3D twins from satellite+terrain+OSM. "
    "Answer briefly and concretely, in simple English. If context JSON "
    "is given, use its exact numbers."
)


def ask_ai(question: str, context: dict | None = None,
           timeout: int = 30) -> dict:
    user = question[:1000]
    if context:
        user += "\n\nContext: " + json.dumps(context)[:3000]
    payload = json.dumps({
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": user}],
        "model": "openai-fast",
    }).encode()
    for attempt in range(2):
     try:
        request = urllib.request.Request(
            "https://text.pollinations.ai/", data=payload,
            headers={"User-Agent": "TwinEarth.ai/0.4",
                     "Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=min(timeout,18)) as response:
            answer = response.read().decode("utf-8", "replace").strip()
        if answer and "Free limit reached" not in answer:
            return {"answer": answer, "source": "ai"}
     except Exception:
        continue
    return {"answer": _fallback(question, context), "source": "rules"}


def _fallback(question: str, context: dict | None) -> str:
    if context and context.get("lowlight_route"):
        return (f"Rules fallback: multimodel route is {context.get('lowlight_route')} "
                f"at {context.get('confidence_pct')}% confidence in {context.get('light')} light. "
                "No brightening was used and only point-cloud metrics count. "
                "Next: capture the same plant in RGB and real NIR at 2-3 light levels "
                "under halogen and LED, export the COLMAP-ready ZIP, and compare pose "
                "recovery, dense points, Chamfer, RMSE, precision, recall and F-score. "
                "Synthetic accuracies are not experimental proof.")
    if context and context.get("buildings") is not None:
        return (f"This twin of {context.get('name', 'the selected place')} "
                f"covers {context.get('width_m')}x{context.get('depth_m')} m "
                f"with {context.get('buildings')} real buildings and "
                f"elevation {context.get('elevation_min_m')}-"
                f"{context.get('elevation_max_m')} m. Download the ZIP for "
                "the 2D orthomosaic, DEM and 3D PLY model, or open the "
                "interactive 3D viewer.")
    if context and context.get("kept") is not None:
        return (f"The Upload Agent kept {context['kept']} usable frames "
                f"and rejected {context.get('rejected', 0)}. Next: run "
                "COLMAP + official 3DGS on a GPU worker (Colab notebook "
                "in the repo) using the planned config.")
    return ("I manage the full pipeline: upload photos or pick any place "
            "on the world map, and my Planner, SfM, Cost, QA, Geo and "
            "Troubleshooter agents decide the reconstruction config, "
            "GPU quote, predicted quality and products — every decision "
            "is logged on this dashboard.")

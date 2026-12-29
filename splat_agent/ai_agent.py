"""AI Agent: natural-language brain of the TwinEarth.ai pipeline.

Pollinations AI is the LLM provider. The server secret key comes only
from the POLLINATIONS_API_KEY environment variable (POLLINATIONS_KEY is
accepted as an alias) and is sent as a Bearer token to the
OpenAI-compatible Pollinations endpoint. The key is never written to
code, logs, responses or browser pages. Without a server key the legacy
free Pollinations endpoint is tried, then a rule-based answer, so the
pipeline never breaks. Numbers still come from TwinEarth.ai tools.
"""
from __future__ import annotations

import json
import os
import urllib.request

SYSTEM = (
    "You are TwinEarth.ai, an Agentic AI system that autonomously manages "
    "the 3D Gaussian Splatting pipeline for TwinEarth digital twins: "
    "data preparation, COLMAP/GLOMAP SfM, training configuration, GPU "
    "cost routing, quality prediction, troubleshooting, orthomosaic/DEM "
    "products and real-world 2D/3D twins from satellite+terrain+OSM. "
    "Answer briefly and concretely, in simple English. If context JSON "
    "is given, use its exact numbers. Never invent numbers, measurements "
    "or results that are not in the context."
)

POLLINATIONS_CHAT_URL = "https://gen.pollinations.ai/v1/chat/completions"
POLLINATIONS_FREE_URL = "https://text.pollinations.ai/"
DEFAULT_MODEL = "openai/gpt-5.4-nano"


def _api_key() -> str:
    return (os.environ.get("POLLINATIONS_API_KEY")
            or os.environ.get("POLLINATIONS_KEY") or "").strip()


def _model() -> str:
    return (os.environ.get("POLLINATIONS_MODEL") or DEFAULT_MODEL).strip()


def pollinations_status() -> dict:
    """Safe status for the UI: configured or not, never the key itself."""
    return {
        "provider": "Pollinations AI",
        "model": _model(),
        "server_key_configured": bool(_api_key()),
        "endpoint": POLLINATIONS_CHAT_URL,
        "fallback": "legacy free Pollinations endpoint, then TwinEarth.ai rules",
        "key_env": "POLLINATIONS_API_KEY",
        "get_key": "https://enter.pollinations.ai/keys",
    }


def _post_json(url: str, payload: dict, headers: dict, timeout: int) -> str:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"User-Agent": "TwinEarth.ai/1.0",
                 "Content-Type": "application/json", **headers})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", "replace").strip()


def _answer_from_chat_json(raw: str) -> str:
    data = json.loads(raw)
    choices = data.get("choices") or []
    if choices:
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            return "".join(str(part.get("text", ""))
                           for part in content
                           if isinstance(part, dict)).strip()
    return ""


def ask_ai(question: str, context: dict | None = None,
           timeout: int = 30) -> dict:
    user = question[:1000]
    if context:
        user += "\n\nContext: " + json.dumps(context)[:3000]
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": user}]
    wait = max(3, min(int(timeout), 25))

    key = _api_key()
    if key:
        try:
            raw = _post_json(
                POLLINATIONS_CHAT_URL,
                {"model": _model(), "messages": messages,
                 "temperature": 0.3, "max_tokens": 500},
                {"Authorization": "Bearer " + key}, wait)
            answer = _answer_from_chat_json(raw)
            if answer:
                return {"answer": answer, "source": "pollinations",
                        "provider": "Pollinations AI", "model": _model(),
                        "server_key_configured": True}
        except Exception:
            pass  # fall through; never surface the key or provider error body

    try:
        answer = _post_json(
            POLLINATIONS_FREE_URL,
            {"messages": messages, "model": "openai-fast"}, {}, wait)
        if answer and "Free limit reached" not in answer:
            return {"answer": answer, "source": "pollinations-free",
                    "provider": "Pollinations AI (free endpoint)",
                    "model": "openai-fast",
                    "server_key_configured": bool(key)}
    except Exception:
        pass

    return {"answer": _fallback(question, context), "source": "rules",
            "provider": "TwinEarth.ai rules", "model": None,
            "server_key_configured": bool(key)}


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

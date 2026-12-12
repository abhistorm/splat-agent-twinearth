"""Optional LLM advisor.

Rule-based agents handle every known case deterministically.  When a
failure is unknown, the Orchestrator can ask an LLM (any
OpenAI-compatible API) to read the log tail + job state and propose a
remediation, which is then validated against an allow-list of config
keys before anything executes.  Configure with environment variables:

    LLM_API_KEY, LLM_BASE_URL (default https://api.openai.com/v1),
    LLM_MODEL   (default gpt-4o-mini)

Without a key the advisor is disabled and the pipeline stays fully
deterministic -- the safe default for production digital-twin jobs.
"""
from __future__ import annotations

import json
import os
import urllib.request

ALLOWED_KEYS = {"iterations", "position_lr_init", "densify_grad_threshold",
                "resolution", "data_device", "matcher", "max_features"}


def advise(log_tail: str, state_summary: dict) -> dict | None:
    api_key = os.environ.get("LLM_API_KEY")
    if not api_key:
        return None
    base = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
    model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
    prompt = (
        "You are the troubleshooting agent for a 3D Gaussian Splatting "
        "pipeline. Given the job state and log tail, reply with ONLY a JSON "
        "object {\"problem\": str, \"action\": str, \"config_patch\": {...}} "
        f"using only these config keys: {sorted(ALLOWED_KEYS)}.\n"
        f"State: {json.dumps(state_summary)}\nLog tail:\n{log_tail[-4000:]}")
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps({"model": model, "temperature": 0,
                         "messages": [{"role": "user", "content": prompt}]}).encode(),
        headers={"Authorization": f"Bearer {api_key}",
                 "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        content = json.load(resp)["choices"][0]["message"]["content"]
    advice = json.loads(content)
    # Guardrail: never let the model invent config keys or shell commands.
    advice["config_patch"] = {k: v for k, v in
                              advice.get("config_patch", {}).items()
                              if k in ALLOWED_KEYS}
    return advice

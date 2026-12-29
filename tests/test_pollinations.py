"""Pollinations AI integration: key from env only, never exposed."""
import io
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from splat_agent import agent_chat, ai_agent
from splat_agent.agent_ui import AGENT_SECTION


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class TestPollinations(unittest.TestCase):
    def test_server_key_used_as_bearer_and_not_returned(self):
        seen = {}

        def fake_urlopen(request, timeout=None):
            seen["url"] = request.full_url
            seen["auth"] = request.get_header("Authorization")
            body = json.loads(request.data.decode())
            seen["model"] = body["model"]
            payload = {"choices": [{"message": {"content": "Pollinations OK"}}]}
            return _Resp(json.dumps(payload).encode())

        with patch.dict(os.environ, {"POLLINATIONS_API_KEY": "test-secret"},
                        clear=False):
            with patch.object(ai_agent.urllib.request, "urlopen", fake_urlopen):
                result = ai_agent.ask_ai("hello")
        self.assertEqual(result["answer"], "Pollinations OK")
        self.assertEqual(result["source"], "pollinations")
        self.assertEqual(seen["url"],
                         "https://gen.pollinations.ai/v1/chat/completions")
        self.assertEqual(seen["auth"], "Bearer test-secret")
        self.assertNotIn("test-secret", json.dumps(result))
        self.assertNotIn("test-secret",
                         json.dumps(ai_agent.pollinations_status()))

    def test_no_key_falls_back_to_rules_when_free_endpoint_fails(self):
        env = {k: v for k, v in os.environ.items()
               if k not in ("POLLINATIONS_API_KEY", "POLLINATIONS_KEY")}
        with patch.dict(os.environ, env, clear=True):
            with patch.object(ai_agent.urllib.request, "urlopen",
                              side_effect=OSError("offline")):
                result = ai_agent.ask_ai("hello")
        self.assertEqual(result["source"], "rules")
        self.assertFalse(result["server_key_configured"])

    def test_pollinations_backend_only_ui_hidden(self):
        # Provider stays wired on the server, never shown/selected in UI.
        self.assertEqual(agent_chat.LLM_OPTIONS[0]["id"], "backend")
        for hidden in ("LLM route", "Pollinations", "agllm", "agKey",
                       "Bring your own", "gen.pollinations.ai",
                       "POLLINATIONS_API_KEY"):
            self.assertNotIn(hidden, AGENT_SECTION)
        info = agent_chat.chat("which llm api key do you use")
        self.assertIn("runs on the server backend", info["answer"])
        self.assertNotIn("Pollinations", info["answer"])


if __name__ == "__main__":
    unittest.main()

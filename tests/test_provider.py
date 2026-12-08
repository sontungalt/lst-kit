import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from anyharness.provider import (
    OpenAICompatProvider,
    anthropic_payload,
    completion_from_gemini,
    completion_from_openai,
    openai_payload,
)
from anyharness.types import HarnessError, Message


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        self.server.payload = json.loads(self.rfile.read(length))
        self.server.auth = self.headers.get("Authorization")
        body = json.dumps(
            {
                "choices": [{"message": {"content": "FINAL\nhi"}}],
                "usage": {
                    "prompt_tokens": 11,
                    "completion_tokens": 2,
                    "prompt_tokens_details": {"cached_tokens": 7},
                },
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        return


class ProviderTests(unittest.TestCase):
    def test_openai_compatible_localhost(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            port = server.server_address[1]
            provider = OpenAICompatProvider("ollama", f"http://127.0.0.1:{port}/v1")
            result = provider.complete([Message("user", "hi")], model="llama3.2", temperature=0)
            self.assertEqual(result.text, "FINAL\nhi")
            self.assertEqual(result.usage.input_tokens, 11)
            self.assertEqual(result.usage.cached_tokens, 7)
            self.assertIsNone(server.auth)
            self.assertEqual(server.payload["model"], "llama3.2")

            authed = OpenAICompatProvider(
                "ollama",
                f"http://127.0.0.1:{port}/v1",
                api_key="test-key",
            )
            authed.complete([Message("user", "hi")], model="llama3.2")
            self.assertEqual(server.auth, "Bearer test-key")
        finally:
            server.shutdown()
            thread.join(timeout=5)
            server.server_close()

    def test_tool_turns_stay_user_role(self):
        payload = openai_payload(
            [
                Message("system", "rules"),
                Message("user", "go"),
                Message("assistant", "TOOL read_file"),
                Message("tool", "file contents", name="read_file"),
            ],
            model="local",
            temperature=0,
            max_tokens=16,
        )
        roles = [item["role"] for item in payload["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "user"])
        self.assertIn("TOOL RESULT read_file", payload["messages"][-1]["content"])

    def test_missing_key_fails_before_the_network(self):
        provider = OpenAICompatProvider(
            "openai",
            "http://127.0.0.1:9/v1",
            api_key=None,
            api_key_env="OPENAI_API_KEY",
        )
        with self.assertRaises(HarnessError) as caught:
            provider.complete([Message("user", "hi")], model="m")
        self.assertIn("OPENAI_API_KEY", str(caught.exception))

    def test_anthropic_caches_only_a_long_prefix(self):
        long = anthropic_payload(
            [Message("system", "s" * 4500), Message("user", "hi")],
            model="claude",
            temperature=0,
            max_tokens=8,
            cache_prefix=True,
        )
        self.assertEqual(long["system"][0]["cache_control"], {"type": "ephemeral"})
        short = anthropic_payload(
            [Message("system", "short"), Message("user", "hi")],
            model="claude",
            temperature=0,
            max_tokens=8,
            cache_prefix=True,
        )
        self.assertEqual(short["system"], "short")
        off = anthropic_payload(
            [Message("system", "s" * 4500), Message("user", "hi")],
            model="claude",
            temperature=0,
            max_tokens=8,
            cache_prefix=False,
        )
        self.assertEqual(off["system"], "s" * 4500)

    def test_gemini_usage_reads_cached_tokens(self):
        done = completion_from_gemini(
            {
                "candidates": [{"content": {"parts": [{"text": "hi"}]}}],
                "usageMetadata": {
                    "promptTokenCount": 3,
                    "candidatesTokenCount": 1,
                    "cachedContentTokenCount": 2,
                },
            },
            model="gemini-2.0-flash",
            provider="gemini",
        )
        self.assertEqual(done.usage.cached_tokens, 2)
        self.assertEqual(done.text, "hi")

    def test_openai_usage_reads_cached_tokens(self):
        done = completion_from_openai(
            {
                "choices": [{"message": {"content": "ok"}}],
                "usage": {
                    "prompt_tokens": 11,
                    "completion_tokens": 2,
                    "prompt_tokens_details": {"cached_tokens": 7},
                },
            },
            model="llama3.2",
            provider="ollama",
        )
        self.assertEqual(done.usage.cached_tokens, 7)
        self.assertEqual(done.usage.input_tokens, 11)


if __name__ == "__main__":
    unittest.main()

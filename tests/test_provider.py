import json
import os
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from lst_kit.agent import Worker
from lst_kit.approval import ApprovalGate
from lst_kit.cli import main
from lst_kit.config import INIT_TOML
from lst_kit.provider import (
    OpenAICompatProvider,
    anthropic_payload,
    completion_from_gemini,
    completion_from_openai,
    openai_payload,
)
from lst_kit.skills import SkillIndex
from lst_kit.types import HarnessError, Message
from lst_kit.usage import UsageLog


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


def _start(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.calls = 0
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    return server, thread


def _stop(server, thread):
    server.shutdown()
    thread.join(timeout=5)
    server.server_close()


class _RetryHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        self.server.calls += 1
        if self.server.calls == 1:
            body = b"busy"
            self.send_response(503)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        body = json.dumps(
            {
                "choices": [{"message": {"content": "FINAL\nretried"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        return


class _StreamHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        self.server.calls += 1
        self.server.saw_stream = payload.get("stream") is True
        if payload.get("stream"):
            chunks = [
                b'data: {"choices":[{"delta":{"content":"FINAL\\n"}}]}\n\n',
                b'data: {"choices":[{"delta":{"content":"wire"}}]}\n\n',
                b'data: {"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":1}}}\n\n',
                b"data: [DONE]\n\n",
            ]
            body = b"".join(chunks)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        body = b'{"error":"expected stream"}'
        self.send_response(400)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        return


class _NoStreamHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        self.server.calls += 1
        if payload.get("stream"):
            body = b'{"error":"no stream"}'
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        body = json.dumps(
            {
                "choices": [{"message": {"content": "FINAL\nplain"}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        return


class LiveHttpTests(unittest.TestCase):
    def test_cli_sends_native_tools_unless_text_tools_is_set(self):
        server, thread = _start(_Handler)
        self.addCleanup(_stop, server, thread)
        host = f"http://127.0.0.1:{server.server_port}"
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, OLLAMA_HOST=host):
            config = Path(tmp) / "lst-kit.toml"
            config.write_text(INIT_TOML, encoding="utf-8")
            args = ["run", "Say hi", "--workspace", tmp, "--config", str(config)]
            with redirect_stdout(StringIO()):
                self.assertEqual(main(args), 0)
                self.assertTrue(server.payload["tools"])
                self.assertEqual(main([*args, "--text-tools"]), 0)
                self.assertNotIn("tools", server.payload)

    def test_retries_503_once(self):
        server, thread = _start(_RetryHandler)
        try:
            provider = OpenAICompatProvider("local", f"http://127.0.0.1:{server.server_address[1]}/v1")
            result = provider.complete([Message("user", "hi")], model="m", temperature=0)
        finally:
            _stop(server, thread)
        self.assertEqual(server.calls, 2)
        self.assertEqual(result.text, "FINAL\nretried")

    def test_streams_sse_and_keeps_api_usage(self):
        server, thread = _start(_StreamHandler)
        deltas = []
        try:
            provider = OpenAICompatProvider("local", f"http://127.0.0.1:{server.server_address[1]}/v1")
            result = provider.complete(
                [Message("user", "hi")],
                model="m",
                stream=True,
                on_delta=deltas.append,
            )
        finally:
            _stop(server, thread)
        self.assertTrue(server.saw_stream)
        self.assertEqual(deltas, ["FINAL\n", "wire"])
        self.assertEqual(result.text, "FINAL\nwire")
        self.assertEqual(result.usage.input_tokens, 4)
        self.assertEqual(result.usage.output_tokens, 2)
        self.assertEqual(result.usage.cached_tokens, 1)
        self.assertFalse(result.usage.estimated)

    def test_stream_400_falls_back_to_json(self):
        server, thread = _start(_NoStreamHandler)
        try:
            provider = OpenAICompatProvider("local", f"http://127.0.0.1:{server.server_address[1]}/v1")
            result = provider.complete([Message("user", "hi")], model="m", stream=True)
        finally:
            _stop(server, thread)
        self.assertEqual(server.calls, 2)
        self.assertEqual(result.text, "FINAL\nplain")
        self.assertFalse(result.usage.estimated)

    def test_down_ollama_says_what_to_run(self):
        provider = OpenAICompatProvider(
            "ollama", "http://127.0.0.1:1/v1", timeout=1, max_retries=0, sleep=lambda _seconds: None
        )
        with self.assertRaises(HarnessError) as caught:
            provider.complete([Message("user", "hi")], model="llama3.2")
        text = str(caught.exception)
        self.assertIn("nothing is listening", text)
        self.assertIn("ollama serve", text)

    def test_worker_reads_a_real_stream(self):
        server, thread = _start(_StreamHandler)
        deltas = []
        try:
            with tempfile.TemporaryDirectory() as tmp:
                worker = Worker(
                    name="main",
                    provider=OpenAICompatProvider("local", f"http://127.0.0.1:{server.server_address[1]}/v1"),
                    model="m",
                    workspace=Path(tmp),
                    skills=SkillIndex(()),
                    gate=ApprovalGate(lambda risk, detail: False),
                    usage=UsageLog(None),
                    stream=True,
                    on_delta=deltas.append,
                    temperature=0,
                )
                result = worker.run("say wire")
        finally:
            _stop(server, thread)
        self.assertTrue(result.ok)
        self.assertEqual(result.text, "wire")
        self.assertEqual("".join(deltas), "FINAL\nwire")


if __name__ == "__main__":
    unittest.main()

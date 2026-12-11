import json
import os
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from lst_kit.agent import Worker
from lst_kit.approval import ApprovalGate
from lst_kit.cli import main
from lst_kit.config import INIT_TOML, ProviderSpec, build_provider
from lst_kit.provider import (
    OpenAICompatProvider,
    anthropic_payload,
    completion_from_gemini,
    completion_from_openai,
    openai_payload,
)
from lst_kit.skills import SkillIndex
from lst_kit.types import HarnessError, Message, ProviderHTTPError
from lst_kit.usage import UsageLog


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        self.server.path = self.path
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

    def test_rejected_keys_name_the_provider_and_env_without_retrying(self):
        cases = (
            (ProviderSpec("my-cloud", "openai", "m", "https://example.test/v1", "MY_KEY"), "MY_KEY", "Authorization"),
            (ProviderSpec("claude-team", "anthropic", "m"), "ANTHROPIC_API_KEY", "x-api-key"),
            (ProviderSpec("gemini-team", "gemini", "m"), "GEMINI_API_KEY", "x-goog-api-key"),
        )
        for spec, env, header in cases:
            for status in (401, 403):
                with self.subTest(provider=spec.name, status=status):
                    error = HTTPError("https://example.test", status, "Rejected", {}, BytesIO(b"secret"))
                    with patch.dict(os.environ, {env: "secret"}), patch(
                        "lst_kit.provider.urllib.request.urlopen", side_effect=error
                    ) as send, self.assertRaises(ProviderHTTPError) as caught:
                        build_provider(spec, timeout=1).complete([Message("user", "hi")], model=spec.model, stream=True)
                    self.assertEqual(str(caught.exception), f"{env} was rejected by {spec.name}")
                    self.assertEqual(caught.exception.status, status)
                    self.assertFalse(caught.exception.retry)
                    send.assert_called_once()
                    request = send.call_args.args[0]
                    self.assertIn("secret", request.get_header(header.capitalize()))
                    self.assertNotIn("secret", request.full_url)

    def test_cli_reports_a_rejected_key_without_showing_the_http_body(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "lst-kit.toml"
            config.write_text('''\
[run]
provider = "openai"

[providers.openai]
kind = "openai"
base_url = "https://example.test/v1"
model = "gpt-4o-mini"
api_key_env = "OPENAI_API_KEY"
''', encoding="utf-8")
            output, errors = StringIO(), StringIO()
            body = BytesIO(b"Traceback with the secret test key")
            with patch.dict(os.environ, {"OPENAI_API_KEY": "secret"}), patch(
                "lst_kit.provider.urllib.request.urlopen",
                side_effect=HTTPError("https://example.test", 401, "Unauthorized", {}, body),
            ) as send, redirect_stdout(output), redirect_stderr(errors):
                code = main(["run", "Say hi", "--config", str(config), "--workspace", tmp])
        self.assertEqual(code, 1)
        self.assertEqual(output.getvalue().splitlines()[0], "error: OPENAI_API_KEY was rejected by openai")
        self.assertNotIn("secret", output.getvalue())
        self.assertEqual(errors.getvalue(), "")
        send.assert_called_once()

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


class _ResponsesHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, payload))
        if self.path != "/v1/responses":
            self.send_error(404)
            return
        if payload.get("tools") and len(self.server.requests) == 1:
            output = [{"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "opaque"}]
            for number, path in enumerate(("first.txt", "second.txt"), start=1):
                output.append({
                    "type": "function_call", "id": f"fc_{number}", "call_id": f"call_{number}",
                    "name": "read_file", "arguments": json.dumps({"path": path}),
                })
            events = []
        else:
            output = [{"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": "FINAL\nread both files"},
            ]}]
            events = [{"type": "response.output_text.delta", "delta": delta} for delta in ("FINAL\n", "read both files")]
        response = {
            "status": "completed", "output": output,
            "usage": {"input_tokens": 17, "output_tokens": 7, "input_tokens_details": {"cached_tokens": 3}},
        }
        if payload.get("stream"):
            events.append({"type": "response.completed", "response": response})
            body = "".join(f"data: {json.dumps(event)}\n\n" for event in events).encode()
            content_type = "text/event-stream"
        else:
            body = json.dumps(response).encode()
            content_type = "application/json"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        return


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
    def test_unregistered_openai_model_round_trips_native_tools_in_cli(self):
        server, thread = _start(_ResponsesHandler)
        server.requests = []
        try:
            with tempfile.TemporaryDirectory() as tmp:
                workspace = Path(tmp)
                (workspace / "first.txt").write_text("first-result " * 200, encoding="utf-8")
                (workspace / "second.txt").write_text("second-result " * 200, encoding="utf-8")
                config = workspace / "lst-kit.toml"
                config.write_text(f'''\
[run]
provider = "openai"
context_token_budget = 350

[providers.openai]
kind = "openai"
base_url = "http://127.0.0.1:{server.server_address[1]}/v1"
model = "test-model-missing-from-registry"
''', encoding="utf-8")
                stdout, stderr = StringIO(), StringIO()
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    code = main(["run", "Read both files", "--workspace", tmp, "--config", str(config)])
                log = workspace / ".lst-kit" / "usage.jsonl"
                events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        finally:
            _stop(server, thread)
        self.assertEqual(code, 0, stdout.getvalue())
        self.assertIn("read both files", stdout.getvalue())
        self.assertEqual(stderr.getvalue(), "FINAL\nread both files")
        self.assertEqual([path for path, _ in server.requests], ["/v1/responses", "/v1/responses"])
        first, second = [payload for _, payload in server.requests]
        self.assertTrue(first["stream"])
        self.assertFalse(first["store"])
        self.assertNotIn("temperature", first)
        tool = next(tool for tool in first["tools"] if tool["name"] == "read_file")
        self.assertEqual(tool["type"], "function")
        self.assertFalse(tool["strict"])
        items = second["input"]
        self.assertEqual(items[-5]["encrypted_content"], "opaque")
        self.assertEqual([item["call_id"] for item in items[-4:-2]], ["call_1", "call_2"])
        expected = (("call_1", "first-result"), ("call_2", "second-result"))
        for result, (call_id, prefix) in zip(items[-2:], expected, strict=True):
            self.assertEqual(result["type"], "function_call_output")
            self.assertEqual(result["call_id"], call_id)
            self.assertTrue(result["output"].startswith(prefix))
        completions = [event for event in events if event["kind"] == "completion"]
        self.assertEqual([event["cached_tokens"] for event in completions], [3, 3])

    def test_unregistered_openai_model_accepts_text_protocol_history(self):
        server, thread = _start(_ResponsesHandler)
        server.requests = []
        try:
            provider = OpenAICompatProvider("openai", f"http://127.0.0.1:{server.server_address[1]}/v1")
            messages = [Message("user", "read"), Message("tool", "text result", name="read_file")]
            result = provider.complete(messages, model="test-model-missing-from-registry")
        finally:
            _stop(server, thread)
        [(path, payload)] = server.requests
        self.assertEqual(path, "/v1/responses")
        self.assertNotIn("tools", payload)
        self.assertEqual(payload["input"][-1], {"role": "user", "content": "TOOL RESULT read_file\ntext result"})
        self.assertEqual(result.text, "FINAL\nread both files")

    def test_registered_openai_model_still_uses_chat_completions(self):
        server, thread = _start(_Handler)
        try:
            provider = OpenAICompatProvider("openai", f"http://127.0.0.1:{server.server_address[1]}/v1")
            result = provider.complete([Message("user", "hi")], model="gpt-4o-mini")
        finally:
            _stop(server, thread)
        self.assertEqual(server.path, "/v1/chat/completions")
        self.assertEqual(result.text, "FINAL\nhi")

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
        with patch(
            "lst_kit.provider.urllib.request.urlopen", side_effect=URLError(ConnectionRefusedError("Connection refused"))
        ), self.assertRaises(HarnessError) as caught:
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

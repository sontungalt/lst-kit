"""Round 3: meter, cache, budget, retry, tool errors, attention, native tools, argv."""

import json
import socket
import struct
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from contextlib import redirect_stdout
from pathlib import Path

from lst_kit.agent import Worker, system_prompt
from lst_kit.approval import ApprovalGate
from lst_kit.attention import Attention, is_quiet
from lst_kit.cache import PrefixWatch
from lst_kit.cli import main
from lst_kit.meter import Price, cost_of, load_prices
from lst_kit.orchestrator import Orchestrator
from lst_kit.provider import OpenAICompatProvider, anthropic_payload, gemini_payload
from lst_kit.retry import retry_delay
from lst_kit.skills import SkillIndex
from lst_kit.types import HarnessError, Message, Usage
from lst_kit.usage import UsageLog


def _serve(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.bodies = []
    server.calls = 0
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    return server, thread


def _stop(server, thread):
    server.shutdown()
    thread.join(timeout=5)
    server.server_close()


def _read_json(handler):
    length = int(handler.headers.get("Content-Length", "0"))
    payload = json.loads(handler.rfile.read(length) or b"{}")
    handler.server.bodies.append(payload)
    handler.server.calls += 1
    return payload


def _send(handler, code, payload, content_type="application/json"):
    body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    handler.send_response(code)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


class _Quiet(BaseHTTPRequestHandler):
    def do_POST(self):
        _read_json(self)
        _send(self, 200, {"choices": [{"message": {"content": "DONE\n[quiet]"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    def log_message(self, fmt, *args):
        return


class _Always503(BaseHTTPRequestHandler):
    def do_POST(self):
        _read_json(self)
        _send(self, 503, {"error": "busy"})

    def log_message(self, fmt, *args):
        return


class _PartialStream(BaseHTTPRequestHandler):
    def do_POST(self):
        _read_json(self)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", "8000")
        self.end_headers()
        self.wfile.write(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n')
        self.wfile.flush()
        self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        self.connection.close()

    def log_message(self, fmt, *args):
        return


class _ToolsThenText(BaseHTTPRequestHandler):
    def do_POST(self):
        payload = _read_json(self)
        if self.server.calls == 1:
            _send(
                self,
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "c1",
                                        "type": "function",
                                        "function": {"name": "list_dir", "arguments": '{"path": "."}'},
                                    }
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 40}, "cache_creation_input_tokens": 10},
                },
            )
            return
        _send(
            self,
            200,
            {"choices": [{"message": {"content": "FINAL\nlisted"}}], "usage": {"prompt_tokens": 0, "completion_tokens": 0}},
        )
        del payload

    def log_message(self, fmt, *args):
        return


class _TwoBadReads(BaseHTTPRequestHandler):
    def do_POST(self):
        _read_json(self)
        _send(
            self,
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "bad",
                                    "type": "function",
                                    "function": {"name": "read_file", "arguments": '{"path": "../secret.txt"}'},
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    def log_message(self, fmt, *args):
        return


class _BudgetServer(BaseHTTPRequestHandler):
    def do_POST(self):
        _read_json(self)
        if self.server.calls == 1:
            _send(self, 200, {"choices": [{"message": {"content": "FINAL\nfirst"}}], "usage": {"prompt_tokens": 2, "completion_tokens": 0}})
            return
        _send(self, 200, {"choices": [{"message": {"content": "FINAL\nsecond"}}], "usage": {"prompt_tokens": 2, "completion_tokens": 0}})

    def log_message(self, fmt, *args):
        return


def _worker(server, **kwargs):
    return Worker(
        name=kwargs.get("name", "designer"),
        provider=OpenAICompatProvider("local", f"http://127.0.0.1:{server.server_address[1]}/v1", max_retries=0),
        model=kwargs.get("model", "gpt-4o-mini"),
        workspace=kwargs["workspace"],
        skills=SkillIndex(()),
        gate=ApprovalGate(lambda risk, detail: False),
        usage=kwargs["usage"],
        native_tools=kwargs.get("native_tools", True),
        meter=kwargs.get("meter"),
        budget_usd=kwargs.get("budget_usd"),
        job=kwargs.get("job", "job-1"),
        temperature=0,
        stream=False,
    )


class Round3Tests(unittest.TestCase):
    def test_four_token_prices_and_usage_command(self):
        usage = Usage(input_tokens=100, output_tokens=5, cached_tokens=40, cache_write_tokens=10)
        prices = {"gpt-4o-mini": Price(input=1_000_000, output=1_000_000, cache_write=1_000_000, cache_read=1_000_000)}
        cost = cost_of("gpt-4o-mini", usage, prices)
        self.assertEqual(cost.usd, 105)
        self.assertEqual(cost.write_usd, 10)
        self.assertEqual(cost.hit_ratio, 0.4)
        self.assertEqual(cost_of("llama3.2", usage, {"llama3.2": Price()}).usd, 0)

        server, thread = _serve(_ToolsThenText)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                log = root / "usage.jsonl"
                recorded = UsageLog(log, run_id="job-1")
                from lst_kit.meter import Meter

                meter = Meter(prices)
                result = _worker(server, workspace=root, usage=recorded, meter=meter).run("list the folder", today="2026-12-08")
                self.assertEqual(result.text, "listed")
                self.assertEqual(meter.spent("job-1"), 105)
                self.assertIn("agent designer", meter.render("job-1"))
                self.assertIn("role primary", meter.render("job-1"))
                out = StringIO()
                with redirect_stdout(out):
                    code = main(["usage", "--path", str(log), "--prices", str(_write_prices(root))])
                self.assertEqual(code, 0)
                text = out.getvalue()
                self.assertIn("cache hit ratio 0.40", text)
                self.assertIn("cache write usd 10.000000", text)
                self.assertIn("usd 105.000000", text)
        finally:
            _stop(server, thread)

    def test_prefix_stays_stable_and_a_change_is_warned(self):
        self.assertNotIn("Today is", system_prompt(SkillIndex(()), []))
        server, thread = _serve(_ToolsThenText)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                recorded = UsageLog(None, run_id="job-1")
                _worker(server, workspace=Path(tmp), usage=recorded).run("list", today="2026-12-08")
        finally:
            _stop(server, thread)
        systems = []
        users = []
        for body in server.bodies:
            for message in body["messages"]:
                if message["role"] == "system":
                    systems.append(message["content"])
                if message["role"] == "user" and isinstance(message.get("content"), str):
                    users.append(message["content"])
        self.assertGreaterEqual(len(systems), 2)
        self.assertEqual(systems[0], systems[1])
        self.assertNotIn("Today is", systems[0])
        self.assertTrue(any(item.startswith("Today is 2026-12-08.") for item in users))
        watch = PrefixWatch()
        self.assertEqual(watch.observe("a", "sys", []), [])
        self.assertEqual(watch.observe("a", "sys changed", []), ["system"])
        self.assertIn("prefix changed", watch.warnings[0])

    def test_tools_and_system_breakpoints(self):
        tools = [{"name": "list_dir", "description": "List", "parameters": {"type": "object", "properties": {}}}]
        payload = anthropic_payload(
            [Message("system", "s" * 4500), Message("user", "hi")],
            model="claude",
            temperature=0,
            max_tokens=8,
            cache_prefix=True,
            tools=tools,
        )
        self.assertEqual(payload["system"][0]["cache_control"]["type"], "ephemeral")
        self.assertEqual(payload["tools"][-1]["cache_control"]["type"], "ephemeral")
        gemini = gemini_payload(
            [Message("user", "hi")], temperature=0, max_tokens=8, tools=tools
        )
        self.assertEqual(gemini["tools"][0]["functionDeclarations"][0]["name"], "list_dir")

    def test_soft_budget_is_one_note_and_does_not_stop(self):
        server, thread = _serve(_BudgetServer)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                from lst_kit.meter import Meter

                meter = Meter({"gpt-4o-mini": Price(input=1_000_000)})
                result = _worker(
                    server,
                    workspace=Path(tmp),
                    usage=UsageLog(None),
                    meter=meter,
                    budget_usd=1,
                    native_tools=False,
                ).run("go", today="2026-12-08")
                self.assertTrue(result.ok)
                self.assertEqual(result.text, "first")
        finally:
            _stop(server, thread)
        # One FINAL ends the run, so the note is only visible if the model continues.
        # Drive two calls by answering with a tool the first time. Covered below.
        self.assertEqual(server.calls, 1)

    def test_budget_note_on_the_second_call(self):
        server, thread = _serve(_ToolsThenText)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                from lst_kit.meter import Meter

                meter = Meter({"gpt-4o-mini": Price(input=1_000_000, output=0, cache_write=0, cache_read=0)})
                result = _worker(
                    server, workspace=Path(tmp), usage=UsageLog(None), meter=meter, budget_usd=1
                ).run("list", today="2026-12-08")
                self.assertEqual(result.text, "listed")
        finally:
            _stop(server, thread)
        second = json.dumps(server.bodies[1])
        self.assertIn("[Budget]", second)
        self.assertIn("ask whether to continue", second)
        third_would_duplicate = second.count("[Budget]")
        self.assertEqual(third_would_duplicate, 1)

    def test_five_retries_sum_to_about_fifteen_seconds(self):
        delays = []
        server, thread = _serve(_Always503)
        try:
            provider = OpenAICompatProvider(
                "local",
                f"http://127.0.0.1:{server.server_address[1]}/v1",
                max_retries=5,
                sleep=delays.append,
                rng=lambda: 1.0,
                timeout=2,
            )
            with self.assertRaises(HarnessError):
                provider.complete([Message("user", "hi")], model="m")
        finally:
            _stop(server, thread)
        self.assertEqual(server.calls, 6)
        self.assertEqual(delays, [0.5, 1.0, 2.0, 4.0, 8.0])
        self.assertEqual(sum(delays), 15.5)
        self.assertEqual(retry_delay(1, lambda: 0.0), 0.25)

    def test_partial_stream_is_not_retried(self):
        server, thread = _serve(_PartialStream)
        try:
            provider = OpenAICompatProvider(
                "local",
                f"http://127.0.0.1:{server.server_address[1]}/v1",
                max_retries=5,
                sleep=lambda _seconds: None,
                timeout=2,
            )
            with self.assertRaises(HarnessError) as caught:
                provider.complete([Message("user", "hi")], model="m", stream=True)
        finally:
            _stop(server, thread)
        self.assertEqual(server.calls, 1)
        self.assertFalse(caught.exception.retry)
        self.assertIn("not retried", str(caught.exception))

    def test_two_tool_errors_stop_the_step(self):
        server, thread = _serve(_TwoBadReads)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                result = _worker(server, workspace=Path(tmp), usage=UsageLog(None)).run("read", today="2026-12-08")
        finally:
            _stop(server, thread)
        self.assertFalse(result.ok)
        self.assertEqual(result.tool_failures, 2)
        self.assertIn("TOOL ERROR", result.text)
        self.assertEqual(server.calls, 2)

    def test_attention_coalesces_and_quiet_posts_nothing(self):
        box = Attention()
        box.add("result", "one", at=0)
        box.add("failure", "two", at=1)
        box.add("progress", "note", at=2)
        self.assertIsNone(box.due(4))
        batch = box.due(5)
        self.assertEqual([item.body for item in batch], ["one", "two", "note"])
        self.assertTrue(is_quiet("[quiet]\nmore"))
        server, thread = _serve(_Quiet)
        try:
            provider = OpenAICompatProvider(
                "local", f"http://127.0.0.1:{server.server_address[1]}/v1", max_retries=0
            )
            result = Orchestrator(provider, {}, planner_model="m", temperature=0).run("goal")
        finally:
            _stop(server, thread)
        self.assertTrue(result.ok)
        self.assertEqual(result.text, "")
        self.assertFalse(result.transcript)

    def test_urgent_notices_each_wake_immediately_with_a_batch_pending(self):
        box = Attention()
        box.add("result", "ordinary result", at=0)
        box.add("progress", "held progress", at=1)
        box.add("progress", "urgent progress", at=2, urgent=True)
        box.add("approval", "urgent approval", at=2, urgent=True)
        box.add("result", "[quiet]\nignored", at=2, urgent=True)

        self.assertEqual(box.wake_at, 2)
        self.assertIsNone(box.due(1))
        for expected in ("urgent progress", "urgent approval"):
            [notice] = box.due(2)
            self.assertTrue(notice.urgent)
            self.assertEqual(notice.body, expected)
        self.assertEqual(box.wake_at, 5)
        self.assertIsNone(box.due(4))
        self.assertEqual([notice.body for notice in box.due(5)], ["ordinary result", "held progress"])
        self.assertIsNone(box.wake_at)

    def test_terminal_is_an_argv_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            keep = root / "keep.txt"
            keep.write_text("safe", encoding="utf-8")
            gate = ApprovalGate(lambda risk, detail: False)
            worker = Worker(
                name="w",
                provider=OpenAICompatProvider("local", "http://127.0.0.1:9/v1", max_retries=0),
                model="m",
                workspace=root,
                skills=SkillIndex(()),
                gate=gate,
                usage=UsageLog(None),
                native_tools=False,
                temperature=0,
            )
            from lst_kit.agent import Toolbox

            tools = Toolbox(root, SkillIndex(()), gate, UsageLog(None), "w")
            text, raised = tools.execute("run_terminal", {"argv": [sys.executable, "-c", "print('no-shell')"]})
            self.assertFalse(raised)
            self.assertIn("no-shell", text)
            blocked, raised = tools.execute("run_terminal", {"argv": ["rm", "keep.txt"]})
            self.assertIn("BLOCKED", blocked)
            self.assertTrue(keep.exists())
            del worker


def _write_prices(root: Path) -> Path:
    path = root / "prices.toml"
    path.write_text(
        "[models.gpt-4o-mini]\ninput = 1000000\noutput = 1000000\ncache_write = 1000000\ncache_read = 1000000\n",
        encoding="utf-8",
    )
    return path


if __name__ == "__main__":
    unittest.main()

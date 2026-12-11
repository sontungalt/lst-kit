import json
import os
import tempfile
import threading
import unittest
from contextlib import contextmanager, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from lst_kit.cli import main


class CatalogHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        request = self.path, self.headers.get("Authorization")
        self.server.requests.append(request)
        status, data = self.server.routes.get(request, (401, {"error": "Traceback echoing rejected-secret"}))
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        return


@contextmanager
def catalog_server(routes):
    with ThreadingHTTPServer(("127.0.0.1", 0), CatalogHandler) as server:
        server.requests = []
        server.routes = routes
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            yield server, f"http://127.0.0.1:{server.server_address[1]}"
        finally:
            server.shutdown()
            thread.join(timeout=5)


class DoctorTests(unittest.TestCase):
    def run_doctor(self, config, **env):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lst-kit.toml"
            path.write_text(config, encoding="utf-8")
            out = StringIO()
            with redirect_stdout(out), patch.dict(os.environ, {"OLLAMA_HOST": "", **env}):
                code = main(["doctor", "--config", str(path)])
        return code, out.getvalue()

    def test_checks_a_live_key_model_overrides_and_ollama(self):
        routes = {
            ("/cloud/v1/models", "Bearer test-key"): (200, {"data": [{"id": "main"}, {"id": "cheap"}]}),
            ("/api/version", None): (200, {"version": "test"}),
            ("/v1/models", None): (200, {"data": [{"id": "llama3.2:latest"}]}),
        }
        with catalog_server(routes) as (server, base):
            code, out = self.run_doctor(f'''\
[run]
provider = "team"
model = "main"
cheap_model = "cheap"

[providers.team]
kind = "openai"
base_url = "{base}/cloud/v1"
api_key_env = "LST_TEST_TEAM_KEY"

[providers.ollama]
kind = "openai"
base_url = "http://127.0.0.1:1/v1"
model = "llama3.2"
''', LST_TEST_TEAM_KEY="test-key", OLLAMA_HOST=base.removeprefix("http://"))
        self.assertEqual(code, 0, out)
        self.assertEqual([line.split(" - ")[0] for line in out.splitlines()], [
            "PASS team key LST_TEST_TEAM_KEY", "PASS team model main", "PASS team model cheap",
            "PASS ollama reachability", "PASS ollama model llama3.2",
        ])
        self.assertEqual(server.requests, [
            ("/cloud/v1/models", "Bearer test-key"), ("/cloud/v1/models", None),
            ("/api/version", None), ("/v1/models", None),
        ])
        self.assertNotIn("test-key", out)

    def test_reports_failures_and_keeps_checking_other_providers(self):
        routes = {
            ("/empty/v1/models", None): (200, {"data": []}),
            ("/api/version", None): (503, {"error": "starting up"}),
            ("/v1/models", None): (200, {"data": []}),
        }
        with catalog_server(routes) as (server, base):
            code, out = self.run_doctor(f'''\
[run]
provider = "denied"

[providers.denied]
kind = "openai"
base_url = "{base}/denied/v1"
model = "main"
api_key_env = "LST_TEST_DENIED_KEY"

[providers.unset]
kind = "openai"
base_url = "{base}/unset/v1"
model = "alternate"
api_key_env = "LST_TEST_MISSING_KEY"

[providers.empty]
kind = "openai"
base_url = "{base}/empty/v1"
model = "removed"

[providers.ollama]
kind = "openai"
base_url = "{base}/v1"
model = "llama3.2:1b"
''', LST_TEST_DENIED_KEY="rejected-secret", LST_TEST_MISSING_KEY=" ")
        self.assertEqual(code, 1)
        self.assertIn("FAIL denied key LST_TEST_DENIED_KEY - LST_TEST_DENIED_KEY was rejected by denied", out)
        self.assertIn("FAIL denied model main - could not verify", out)
        self.assertIn("FAIL unset key LST_TEST_MISSING_KEY - missing. Set LST_TEST_MISSING_KEY", out)
        self.assertIn("FAIL unset model alternate - could not verify", out)
        self.assertIn("FAIL empty model removed - missing from the model list", out)
        self.assertIn("FAIL ollama reachability - HTTP 503. Start `ollama serve`", out)
        self.assertIn("ollama pull llama3.2:1b", out)
        self.assertNotIn("rejected-secret", out)
        self.assertNotIn("Traceback", out)
        self.assertEqual(server.requests, [("/denied/v1/models", "Bearer rejected-secret"), *routes])

    def test_public_model_list_does_not_validate_a_key(self):
        catalog = (200, {"data": [{"id": "test-model"}]})
        routes = {("/v1/models", "Bearer fake-key"): catalog, ("/v1/models", None): catalog}
        with catalog_server(routes) as (server, base):
            code, out = self.run_doctor(f'''\
[run]
provider = "public"

[providers.public]
kind = "openai"
base_url = "{base}/v1"
model = "test-model"
api_key_env = "LST_TEST_PUBLIC_KEY"
''', LST_TEST_PUBLIC_KEY="fake-key")
        self.assertEqual(code, 1)
        self.assertIn("FAIL public key LST_TEST_PUBLIC_KEY - could not verify", out)
        self.assertIn("PASS public model test-model", out)
        self.assertNotIn("ollama", out)
        self.assertEqual(server.requests, list(routes))

    def test_cloud_metadata_endpoints_and_headers(self):
        config = '''\
[run]
provider = "claude-team"

[providers.claude-team]
kind = "anthropic"
model = "claude-alias"

[providers.gemini-team]
kind = "gemini"
model = "models/chat-model"

[providers.router]
kind = "openai"
base_url = "https://openrouter.ai/api/v1"
model = "team/model"
api_key_env = "LST_TEST_ROUTER_KEY"
'''
        routes = {
            "https://api.anthropic.com/v1/models?limit=1": {"data": [{"id": "claude-123"}]},
            "https://api.anthropic.com/v1/models/claude-alias": {"id": "claude-123"},
            "https://generativelanguage.googleapis.com/v1beta/models?pageSize=1": {"models": [{"name": "models/chat-model"}]},
            "https://generativelanguage.googleapis.com/v1beta/models/chat-model": {
                "name": "models/chat-model", "supportedGenerationMethods": ["generateContent"],
            },
            "https://openrouter.ai/api/v1/models": {"data": [{"id": "team/model"}]},
        }

        def fetch(request, timeout):
            self.assertEqual(request.get_method(), "GET")
            self.assertLessEqual(timeout, 5)
            if request.host == "api.anthropic.com":
                self.assertEqual(request.get_header("X-api-key"), "claude-test")
                self.assertEqual(request.get_header("Anthropic-version"), "2023-06-01")
            elif request.host == "generativelanguage.googleapis.com":
                self.assertEqual(request.get_header("X-goog-api-key"), "gemini-test")
            else:
                self.assertEqual(request.get_header("Authorization"), "Bearer router-test")
            if request.full_url == "https://openrouter.ai/api/v1/key":
                raise HTTPError(request.full_url, 403, "Forbidden", {}, BytesIO(b"secret response"))
            return BytesIO(json.dumps(routes[request.full_url]).encode())

        env = {"ANTHROPIC_API_KEY": "claude-test", "GEMINI_API_KEY": "gemini-test", "LST_TEST_ROUTER_KEY": "router-test"}
        with patch("lst_kit.provider.urllib.request.urlopen", side_effect=fetch) as send:
            code, out = self.run_doctor(config, **env)
        self.assertEqual(code, 1)
        self.assertEqual(send.call_count, 6)
        self.assertIn("PASS claude-team key ANTHROPIC_API_KEY", out)
        self.assertIn("PASS claude-team model claude-alias", out)
        self.assertIn("PASS gemini-team key GEMINI_API_KEY", out)
        self.assertIn("PASS gemini-team model models/chat-model", out)
        self.assertIn("FAIL router key LST_TEST_ROUTER_KEY - LST_TEST_ROUTER_KEY was rejected by router", out)
        self.assertIn("PASS router model team/model", out)
        self.assertNotIn("secret response", out)

    def test_bad_config_reports_a_fix(self):
        code, out = self.run_doctor("[run\nprovider = 'ollama'")
        self.assertEqual(code, 1)
        self.assertIn("FAIL config", out)
        self.assertIn("--config", out)

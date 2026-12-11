import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from lst_kit.agent import Toolbox
from lst_kit.approval import ApprovalGate
from lst_kit.credentials import CredentialFilter
from lst_kit.provider import OpenAICompatProvider
from lst_kit.skills import SkillIndex
from lst_kit.types import Completion, HarnessError, Message, Usage
from lst_kit.usage import UsageLog
from lst_kit.verification import Check, VerificationSpec, Verifier


class CredentialTests(unittest.TestCase):
    def test_credential_matching_a_usage_field_keeps_the_log_readable(self):
        credentials = CredentialFilter(values=("cached", "completion", "private-fixture"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "usage.jsonl"
            usage = UsageLog(path, credentials=credentials)
            usage.record_completion("agent", Completion("ok", Usage(12, 2, 4), "private-fixture", "mock"), "primary")
            self.assertIn("in 12 out 2 cached 4", usage.render())
            row = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(row["kind"], "completion")
            self.assertEqual(row["cached_tokens"], 4)
            self.assertEqual(row["model"], "[redacted]")

    def test_worker_tools_block_credential_reads_and_filter_subprocesses(self):
        key = "synthetic-private-credential"
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {"CUSTOM_CREDENTIAL": key}):
            root = Path(temp)
            (root / ".env.local").write_text("bare credential", encoding="utf-8")
            (root / "print_fixture.py").write_text(
                f"import os\nassert 'CUSTOM_CREDENTIAL' not in os.environ\nprint({key!r})\n",
                encoding="utf-8",
            )
            credentials = CredentialFilter(names=("CUSTOM_CREDENTIAL",))
            tools = Toolbox(root, SkillIndex(()), ApprovalGate(), UsageLog(None), "fixture", credentials=credentials)
            blocked, raised = tools.execute("read_file", {"path": ".env.local"})
            self.assertTrue(raised)
            self.assertNotIn("bare credential", blocked)
            result, raised = tools.execute("run_terminal", {"argv": [sys.executable, "print_fixture.py"]})
            self.assertFalse(raised)
            self.assertEqual(result.strip(), "[redacted]")

    def test_http_auth_stays_in_header_and_error_body_is_filtered(self):
        key = "synthetic-custom-openai-key"

        def fail(request, **kwargs):
            self.assertEqual(request.get_header("Authorization"), f"Bearer {key}")
            self.assertNotIn(key.encode(), request.data)
            raise urllib.error.HTTPError(request.full_url, 400, "fixture", {}, io.BytesIO(key.encode()))

        with patch("lst_kit.provider.urllib.request.urlopen", side_effect=fail) as request:
            provider = OpenAICompatProvider("fixture", "https://example.test/v1", api_key=key)
            with self.assertRaisesRegex(HarnessError, "400.*redacted") as error:
                provider.complete([Message("user", key)], model="fixture")
            self.assertNotIn(key, str(error.exception))
            provider = OpenAICompatProvider("fixture", "http://example.test/v1", api_key=key)
            with self.assertRaisesRegex(HarnessError, "require HTTPS"):
                provider.complete([Message("user", "fixture")], model="fixture")
            provider = OpenAICompatProvider("fixture", f"https://example.test/v1?debug={key}&debug=ok", api_key=key)
            with self.assertRaisesRegex(HarnessError, "keep credentials"):
                provider.complete([Message("user", "fixture")], model="fixture")
        self.assertEqual(request.call_count, 1)

    def test_fragmented_stream_cannot_expose_a_key(self):
        key = "synthetic-key-split-across-deltas"
        released = []

        def stream(response, *, on_delta, **options):
            on_delta(key[:12] + "\x1b[31m")
            self.assertEqual(released, [])
            on_delta(key[12:])
            return Completion(key, Usage(), "fixture", "fixture")

        provider = OpenAICompatProvider("fixture", "https://example.test/v1", api_key=key)
        with (
            patch.object(provider, "_open_chat"),
            patch("lst_kit.provider._read_openai_body", side_effect=stream),
        ):
            result = provider.complete([Message("user", "test")], model="fixture", stream=True, on_delta=released.append)
        self.assertEqual(result.text, "[redacted]")
        self.assertEqual(released, ["[redacted]"])

    def test_redaction_preserves_ordinary_code_and_masks_credential_literals(self):
        credentials = CredentialFilter()
        code = "api_key: str = settings.api_key"
        self.assertEqual(credentials.text(code), code)
        self.assertEqual(credentials.text("OPENAI_API_KEY=nonstandard-fixture-value"), "OPENAI_API_KEY=[redacted]")
        self.assertEqual(
            credentials.text('{"api_key": "nonstandard-fixture-value"}'), '{"api_key": "[redacted]"}',
        )

    def test_checkpoint_filters_goal_and_output_and_excludes_env_files(self):
        key = "synthetic-verification-secret"
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {"CUSTOM_CREDENTIAL": key}):
            root = Path(temp)
            (root / ".env").write_text("do not copy", encoding="utf-8")
            (root / "check.py").write_text(
                "import os\nfrom pathlib import Path\n"
                "assert 'CUSTOM_CREDENTIAL' not in os.environ\n"
                f"assert not Path('.env').exists()\nprint({key!r})\n",
                encoding="utf-8",
            )
            verifier = Verifier(
                root, VerificationSpec((".",), (Check("fixture", ("{python}", "check.py")),)),
                "0123456789ab", f"Check {key}", credentials=CredentialFilter(names=("CUSTOM_CREDENTIAL",)),
            )
            report = verifier.check()
            record = json.loads(verifier.path.read_text(encoding="utf-8"))
        self.assertEqual(report.status, "verified")
        self.assertEqual(report.checks[0].output, "[redacted]")
        self.assertEqual(record["goal"], "Check [redacted]")
        self.assertNotIn(key, json.dumps(record))

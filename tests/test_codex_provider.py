import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from lst_kit.cli import main
from lst_kit.codex_provider import CodexProvider
from lst_kit.types import HarnessError, Message


def _events(reply):
    return "\n".join(json.dumps(event) for event in (
        {"type": "item.completed", "item": {"type": "agent_message", "text": reply}},
        {"type": "turn.completed", "usage": {"input_tokens": 31, "cached_input_tokens": 11, "output_tokens": 5}},
    ))


class CodexProviderTests(unittest.TestCase):
    def test_workflow_uses_chatgpt_for_both_roles_and_verifies(self):
        key = "synthetic-codex-credential"
        replies = iter([
            "HANDOFF analyst\nSTEP arithmetic\nTASK\nCalculate 3 + 4.",
            f"FINAL\nThe sum is 7. {key}",
            "DONE\nVerified arithmetic result is 7.",
        ])
        run_command = subprocess.run
        launches = []

        def run(argv, **options):
            if argv[0] != "codex-fixture":
                return run_command(argv, **options)
            launches.append(argv[1])
            self.assertNotIn("OPENAI_API_KEY", options["env"])
            self.assertNotIn("CODEX_API_KEY", options["env"])
            self.assertNotIn(key, options["input"])
            self.assertNotIn("Calculate", " ".join(argv))
            if argv[1] == "login":
                return subprocess.CompletedProcess(argv, 0, "Logged in using ChatGPT\n", "")
            self.assertIn("--ephemeral", argv)
            self.assertIn("--ignore-user-config", argv)
            self.assertEqual(argv[argv.index("--sandbox") + 1], "read-only")
            self.assertIn("shell_tool", argv)
            self.assertNotEqual(Path(options["cwd"]), root)
            return subprocess.CompletedProcess(argv, 0, _events(next(replies)), "")

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = root / "lst-kit.toml"
            config.write_text(
                '[verification]\ninputs = ["lst-kit.toml"]\n'
                '[[verification.checks]]\nname = "fixture"\nargv = ["{python}", "-c", "assert 3 + 4 == 7"]\n',
                encoding="utf-8",
            )
            with (
                patch.dict(os.environ, {"OPENAI_API_KEY": key, "CODEX_API_KEY": "another-synthetic-value"}),
                patch("lst_kit.codex_provider._find_codex", return_value="codex-fixture"),
                patch("lst_kit.codex_provider.subprocess.run", side_effect=run),
                redirect_stdout(StringIO()) as output,
            ):
                code = main([
                    "workflow", f"Delegate a synthetic sum. {key}", "--worker", "analyst",
                    "--config", str(config), "--workspace", str(root), "--provider", "codex", "--verify", "--trace",
                ])
            events = [
                json.loads(line)
                for line in (root / ".lst-kit" / "usage.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            checkpoint = next((root / ".lst-kit" / "runs").glob("*.json")).read_text(encoding="utf-8")
        self.assertEqual(code, 0, output.getvalue())
        self.assertEqual(launches, ["login", "exec", "exec", "exec"])
        self.assertIn("stop: verified", output.getvalue())
        self.assertNotIn(key, output.getvalue())
        self.assertNotIn(key, checkpoint)
        self.assertEqual([event["agent"] for event in events], ["orchestrator", "analyst", "orchestrator"])
        self.assertTrue(all(event["provider"] == "codex" and event["cached_tokens"] == 11 for event in events))

    def test_api_key_login_and_raw_diagnostics_are_kept_out_of_the_workflow(self):
        private = "synthetic-private-diagnostic"
        login = subprocess.CompletedProcess([], 0, f"Logged in using API key {private}", "")
        ok = subprocess.CompletedProcess([], 0, "Logged in using ChatGPT", "")
        failed = subprocess.CompletedProcess([], 1, "", f"Authentication failed: {private}")
        with patch("lst_kit.codex_provider._find_codex", return_value="codex-fixture"):
            with patch("lst_kit.codex_provider.subprocess.run", return_value=login) as command:
                with self.assertRaisesRegex(HarnessError, "needs a ChatGPT login") as error:
                    CodexProvider().complete([Message("user", "test")], model="default")
                self.assertEqual(command.call_count, 1)
                self.assertNotIn(private, str(error.exception))
            with patch("lst_kit.codex_provider.subprocess.run", side_effect=[ok, failed]):
                with self.assertRaisesRegex(HarnessError, "could not authenticate") as error:
                    CodexProvider().complete([Message("user", "test")], model="default")
                self.assertNotIn(private, str(error.exception))
